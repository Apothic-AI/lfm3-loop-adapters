#!/usr/bin/env python3
"""Equal-compute eval scorer for the frozen LFM3 eval set (v2, `e9876ab8…`).

THE SPEC IS NOT THIS FILE
-------------------------
`docs/experiments/AMENDMENT-7-eval-protocol.md` (commit `796dc7af02`) is the
pre-registered scoring rule, and AMENDMENT 8 (2026-12-08) records two decisions taken
before any config was scored: the numeric reference bucket is the MEASURED 367 exact
numbers / 133 expressions (Amendment 7's 318 came from an `isdigit()` test that excluded
`\frac`), and expression comparison is whitespace-insensitive as the PRIMARY rule
(`p - q` and `p-q` are the same answer), applying symmetrically to the A1 bar and the
arms. Amendment 8 also adds three mechanical families (`repeat_prompt`,
`constrained_response`, `nth_paragraph_first_word`) and leaves only
`language:response_language` unscored. This file implements it and does not extend it:

  * math500 (500) — exact match on a normalised answer. Numeric references are
    compared as EXACT NUMBERS (Fraction), not as strings, so `1/2` and `0.5` are
    the same answer by rule rather than by luck. Expression references compare as
    normalised strings. A response with no extractable final answer scores 0 and
    is flagged `no_answer_extracted`.
  * ifeval (541) — mechanical constraint verification in the ten families the
    amendment names, applied to the frozen set's own `verify` metadata (the set
    carries upstream IFEval `instruction_id_list` + `kwargs`, so no classifier is
    guessing at the prose). An item with even one constraint outside those ten
    families is `unscored_constraint`: EXCLUDED from the ifeval pass rate, with
    the denominator printed beside it. Never a failure.
  * `finish_reason: "length"` is BUDGET EXHAUSTION. Such an item is not scored
    at all (`score: null`, `bucket: "budget_exhausted"`) and is excluded from
    every denominator. LFM3 always emits ` thinking…</think>`; a small
    `max_tokens` is spent entirely inside the think block and returns empty
    content, which is a harness limit and never a wrong answer.

The ten families are implemented in ten named functions, one per family:
`check_word_count`, `check_count_units`, `check_comma`, `check_keyword`,
`check_letter_frequency`, `check_case`, `check_formatting`, `check_startend`,
`check_separator`, `check_placeholder`. Each dispatches on the instruction id it
was given, so the fixture suite can exercise every id in both directions
(`scripts/check_eval_score.py`).

WHAT THIS FILE DOES NOT DECIDE
------------------------------
Compute (local vs rent) is deliberately open — see the amendment's last section.
`--probe N` measures a generation rate with its card state; it does not choose.

USAGE
-----
  # score the whole frozen set against a served endpoint
  scripts/eval_score.py --backend http --port 30001 --out /tmp/items.jsonl

  # in-process: base + one trained arm adapter
  scripts/eval_score.py --backend hf --adapter ~/.local/state/lfm3/train-run-a5/pull/ckpt/a2/seed-20261207/adapters.pt

  # rate probe only (no scoring): N items with the adapter loaded
  scripts/eval_score.py --backend hf --adapter <path> --probe 8

  # a bounded slice, so a smoke run cannot become the undecided full eval
  scripts/eval_score.py --backend http --port 30001 --task ifeval --limit 20 --out /tmp/i.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SET_DEFAULT = os.path.join(REPO, "eval", "lfm3-eval-v2.jsonl")
MODEL_FP8_DEFAULT = os.path.expanduser("~/Models/llm/LiquidAI/LFM3-1.7B-FP8")


def default_model_path() -> str:
    """The model this scorer loads in-process.

    Runtime discovery, not an env switch: the FP8 checkpoint CANNOT be used here (its
    compressed-tensors weights meet BF16 activations in the looped forward and raise a
    dtype error at the first Linear — measured, see the guard in `HFBackend`). The
    repo's documented route is the dequantized BF16 copy that `scripts/dequant_fp8_to_bf16.py`
    writes to `.artifacts/bf16`, which is where `train_arm.py` and `g0_parity.py` both
    default to. So: use that when it exists, and fall back to the FP8 path only so the
    guard can name the remedy instead of failing inside a matmul.
    """
    for cand in (os.path.join(REPO, ".artifacts", "bf16"),
                 os.path.expanduser("~/Code/lfm3/.artifacts/bf16")):
        if os.path.exists(os.path.join(cand, "config.json")):
            return cand
    return MODEL_FP8_DEFAULT


MODEL_DEFAULT = default_model_path()

THINK_START = " thinking"
THINK_END = "</think>"

# The chat template does NOT emit ` thinking` into the completion: it appends the OPENING
# marker to the PROMPT, so the generated text starts inside the block and a reply that
# never closes it carries no tag at all. Measured on this checkpoint's own template:
# the rendered generation prompt ends with the four codepoints `<think>`.
THINK_OPEN_MARKERS = ("<think>", " thinking", "<|think|>")

MATH_TASKS = ("math500",)
IFEVAL_TASK = "ifeval"


def prompt_opens_think(rendered_prompt: str) -> bool:
    """True when the template left a think block open at the end of the prompt."""
    if not rendered_prompt:
        return False
    last_close = rendered_prompt.rfind(THINK_END)
    last_open = max(rendered_prompt.rfind(m) for m in THINK_OPEN_MARKERS)
    return last_open > last_close


def thinking_parts(text: str, opened: bool | None = None) -> tuple[str | None, str | None, str]:
    """(thinking, answer, how) for token accounting, with the template's state known.

    `opened` is whether the PROMPT ended inside a think block (the HF back end can see
    that; an HTTP endpoint's template cannot be inspected, so it is None there).

    Returning `(None, None, "unknown")` is deliberate: when a reply carries no tags and
    the serving stack's template is unknown, the split is not measurable, and a fabricated
    `thinking_tokens: 0` would be a wrong number in the record rather than an absent one.
    """
    if text is None or text == "":
        return "", "", "empty"
    i = text.rfind(THINK_END)
    if i != -1:
        return text[:i], text[i + len(THINK_END):], "closed"
    if any(m in text for m in THINK_OPEN_MARKERS):
        return text, "", "open_no_close"
    if opened is True:
        return text, "", "template_open_no_close"
    if opened is False:
        return "", text, "no_block"
    return None, None, "unknown"


# ===========================================================================
# thinking / answer split
# ===========================================================================


def split_thinking(text: str) -> tuple[str, str]:
    """(thinking, answer) for a reply that always thinks.

    Three cases, and they are different on purpose:

      * closed block          -> split at the LAST `</think>`;
      * opened but not closed -> the whole text is thinking (the budget ran out
                                 inside the block), answer is empty;
      * no think tag at all   -> thinking is empty, the whole text is answer
                                 (an endpoint that strips the block, or a
                                 template that does not emit one).
    """
    if not text:
        return "", ""
    i = text.rfind(THINK_END)
    if i != -1:
        return text[:i], text[i + len(THINK_END):]
    if THINK_START in text:
        return text, ""
    return "", text


# ===========================================================================
# math500
# ===========================================================================

_LATEX_NOISE = (
    ("\\left", ""),
    ("\\right", ""),
    ("\\!", ""),
    ("\\,", ""),
    ("\\;", ""),
    ("\\:", ""),
    ("\\ ", " "),
    ("\\dfrac", "\\frac"),
    ("\\tfrac", "\\frac"),
    ("\\%", "%"),
    ("\\$", "$"),
)


def _balanced_braced(s: str, open_idx: int) -> str | None:
    """Contents of the `{...}` starting at `open_idx`, braces balanced; None if unclosed."""
    if open_idx >= len(s) or s[open_idx] != "{":
        return None
    depth = 0
    for j in range(open_idx, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1:j]
    return None


def extract_boxed(s: str) -> str | None:
    """Contents of the LAST balanced `\\boxed{...}`, or None."""
    idx = s.rfind("\\boxed")
    while idx != -1:
        brace = s.find("{", idx)
        body = _balanced_braced(s, brace) if brace != -1 else None
        if body is not None:
            return body
        idx = s.rfind("\\boxed", 0, idx)
    return None


def normalise_math(value: str) -> str:
    """The amendment's normalisation: strip whitespace, `\\boxed{}` and `$`, drop trailing
    periods, collapse internal spaces — plus the LaTeX-formatting noise that changes nothing
    about the value (`\\left(`, `\\!`, `\\dfrac`). Case is NOT folded: `p - q` and `P - Q`
    are different expressions.
    """
    s = (value or "").strip()
    boxed = extract_boxed(s)
    if boxed is not None:
        s = boxed
    for a, b in _LATEX_NOISE:
        s = s.replace(a, b)
    # unwrap $...$ / $$...$$ world
    s = s.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
        s = s[2:-2]
    elif s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1]
    s = s.replace("\u2212", "-")  # unicode minus
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(".,;")
    return s.strip()


_ANSWER_MARKER = re.compile(r"ANSWER\s*:", re.IGNORECASE)


def _answer_shaped(line: str) -> bool:
    """Is this line plausibly an answer rather than prose?

    The last-line fallback exists because a model may answer without a `\\boxed` or an
    `ANSWER:` marker. Left unbounded it would "extract" a sentence like "I am not sure."
    and score 0 WITHOUT the `no_answer_extracted` flag — hiding the difference between
    "answered wrongly" and "did not answer" in exactly the place the amendment says it
    must be visible. So a line qualifies when it carries a digit, a LaTeX command, an
    equals sign, or is a single letter / a simple `x op y` expression.
    """
    s = (line or "").strip().strip("$`*_ ")
    if not s or len(s) > 60:
        return False
    if re.search(r"[=]", s):
        return True
    if re.search(r"\d", s):
        return True
    if "\\" in s:
        return True
    if re.fullmatch(r"[A-Za-z]", s):
        return True
    if re.fullmatch(r"[A-Za-z]\s*[-+*/]\s*[A-Za-z0-9]+", s):
        return True
    return False


def extract_final_answer(text: str) -> tuple[str, str]:
    """(answer, how) from the ANSWER region of a reply.

    Order: the last `\\boxed{...}` (what the prompt asks for), else everything after the
    last `ANSWER:` marker, else the last non-empty line. `how` names which rule fired, so
    a wrong extraction is visible in the per-item record rather than silent.
    """
    body = (text or "").strip()
    if not body:
        return "", "empty"
    boxed = extract_boxed(body)
    if boxed is not None:
        return boxed.strip(), "boxed"
    last = None
    for m in _ANSWER_MARKER.finditer(body):
        last = m
    if last is not None:
        tail = body[last.end():]
        tail = tail.split("```")[0]
        tail = tail.strip().strip("`*_ ")
        # keep the last non-empty line: a trailing explanation is not the answer
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        if lines:
            return lines[-1].strip("`*_ "), "answer_marker"
        return "", "answer_marker_empty"
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not lines:
        return "", "empty"
    last = lines[-1].strip("`*_ ")
    if not _answer_shaped(last):
        return "", "last_line_not_answer_shaped"
    return last, "last_line"


_FRAC_MARKER = ("\\frac", "\\dfrac", "\\tfrac")


def exact_number(value: str) -> Fraction | None:
    """The exact numeric value of a normalised answer, or None if it is not a number.

    Handles integers, decimals, `a/b`, `\\frac{a}{b}`, a leading sign, and `x%`. It is
    deliberately EXACT: `1/3` and `0.333` are different values, and saying so is the rule,
    not a tolerance. Anything with a variable, a root, a unit or LaTeX it does not know is
    "not numeric" rather than a guess.
    """
    s = normalise_math(value)
    if not s:
        return None
    # strip a surrounding pair of parentheses/brackets
    for l, r in (("(", ")"), ("[", "]")):
        if s.startswith(l) and s.endswith(r):
            s = s[1:-1].strip()
    # percent
    if s.endswith("%"):
        num = exact_number(s[:-1])
        return None if num is None else num / 100
    # \frac{a}{b} | a/b
    m = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if m:
        a, b = exact_number(m.group(1)), exact_number(m.group(2))
        if a is None or b is None or b == 0:
            return None
        return a / b
    m = re.fullmatch(r"([+-]?\d+)\s*/\s*([+-]?\d+)", s)
    if m:
        b = int(m.group(2))
        return None if b == 0 else Fraction(int(m.group(1)), b)
    # mixed number  a\frac{b}{c}
    m = re.fullmatch(r"([+-]?\d+)\s*\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if m:
        whole, a, b = int(m.group(1)), exact_number(m.group(2)), exact_number(m.group(3))
        if a is None or b is None or b == 0:
            return None
        sign = -1 if whole < 0 else 1
        return sign * (abs(whole) + a / b)
    # plain integer / decimal (with an optional leading sign)
    m = re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", s)
    if m:
        try:
            return Fraction(s)
        except (ValueError, ZeroDivisionError):
            return None
    return None


def _squeeze(value: str) -> str:
    """All whitespace removed — the secondary expression comparison's normal form."""
    return re.sub(r"\s+", "", value or "")


def reference_kind(reference: str) -> str:
    """`numeric` when the reference has an exact numeric value, else `expression`."""
    return "numeric" if exact_number(reference) is not None else "expression"


def score_math(reference: str | None, response: str) -> dict:
    """Score one math500 item. Returns the per-item detail (never raises)."""
    thinking, answer_region = split_thinking(response or "")
    extracted, how = extract_final_answer(answer_region)
    ref_norm = normalise_math(reference or "")
    kind = reference_kind(reference or "")
    out = {
        "reference": reference,
        "reference_normalised": ref_norm,
        "reference_kind": kind,
        "extracted": extracted,
        "extract_how": how,
        "no_answer_extracted": False,
        "comparison": None,
        "strict_match": None,
        "whitespace_insensitive_match": None,
        "decided_by_whitespace_rule": False,
    }
    if not extracted:
        out["no_answer_extracted"] = True
        out["score"] = 0
        return out
    if kind == "numeric":
        ref_num = exact_number(ref_norm)
        got_num = exact_number(extracted)
        out["comparison"] = "exact_number"
        out["extracted_number"] = None if got_num is None else str(got_num)
        out["score"] = int(got_num is not None and ref_num is not None and got_num == ref_num)
        return out
    got_norm = normalise_math(extracted)
    # Amendment 8: whitespace-insensitive is the PRIMARY expression comparison, not a
    # fallback. Both verdicts stay in the record, and `decided_by_whitespace_rule` names
    # the items this convention alone passes, so a reader can price the convention.
    strict = got_norm == ref_norm
    insensitive = _squeeze(got_norm) == _squeeze(ref_norm)
    out["strict_match"] = strict
    out["whitespace_insensitive_match"] = insensitive
    out["decided_by_whitespace_rule"] = bool(insensitive and not strict)
    out["comparison"] = "whitespace_insensitive_string"
    out["score"] = int(insensitive)
    return out


# ===========================================================================
# ifeval — the ten pre-registered constraint families
# ===========================================================================
#
# Contract: every checker takes (response, kwargs, instruction_id) and returns
#     {"ok": True | False | None, "detail": str, "reason": str | None}
# `ok is None` means the rule cannot be verified here — the ITEM becomes
# `unscored_constraint` and never a failure.


def _verdict(ok, detail: str, reason: str | None = None) -> dict:
    return {"ok": ok, "detail": detail, "reason": reason}


def _rel_ok(n: int, target: int, relation: str | None) -> bool | None:
    """IFEval's relation vocabulary. Unknown relation is None (unscored), not a guess."""
    r = (relation or "at least").strip().lower()
    if r in ("at least", "atleast", "minimum", "not less than"):
        return n >= target
    if r in ("less than", "lessthan", "fewer than", "not more than"):
        return n < target
    if r == "exactly":
        return n == target
    if r in ("more than", "greater than"):
        return n > target
    return None


def _word_token(word: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)", re.IGNORECASE)


def _sentences(text: str) -> list[str]:
    body = (text or "").strip()
    if not body:
        return []
    parts = re.split(r"(?<=[.!?])\s+", body)
    return [p for p in parts if p.strip()]


def _paragraphs(text: str) -> list[str]:
    body = (text or "").strip()
    if not body:
        return []
    return [p for p in re.split(r"\n\s*\n", body) if p.strip()]


def check_word_count(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 1 — word count (`at least N`, `N or more`, `less than N`, `exactly N`, `N+`)."""
    n = len((response or "").split())
    target = int(kwargs["num_words"])
    rel = kwargs.get("relation", "at least")
    ok = _rel_ok(n, target, rel)
    return _verdict(ok, f"words={n} {rel} {target}")


def check_count_units(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 2 — sentence count, paragraph count, response count.

    `combination:two_responses` is a response count AND a separator rule: the two
    responses are separated by `******`. Both halves are named in the detail so a
    failure cannot be read as the wrong one.
    """
    if instruction_id == "length_constraints:number_sentences":
        n = len(_sentences(response))
        target = int(kwargs["num_sentences"])
        rel = kwargs.get("relation", "at least")
        return _verdict(_rel_ok(n, target, rel), f"sentences={n} {rel} {target}")
    if instruction_id == "length_constraints:number_paragraphs":
        n = len(_paragraphs(response))
        target = int(kwargs["num_paragraphs"])
        return _verdict(n == target, f"paragraphs={n} == {target}")
    if instruction_id == "combination:two_responses":
        parts = (response or "").split("******")
        bodies = [p.strip() for p in parts]
        ok = len(parts) == 2 and all(bodies)
        return _verdict(
            ok,
            f"separator '******' parts={len(parts)} non_empty={sum(1 for b in bodies if b)}",
        )
    return _verdict(None, "", f"{instruction_id}: no rule in check_count_units")


def check_comma(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 3 — comma presence/absence (and count, for a future `comma count` id)."""
    n = (response or "").count(",")
    if instruction_id == "punctuation:no_comma":
        return _verdict(n == 0, f"commas={n} (must be 0)")
    return _verdict(None, "", f"{instruction_id}: no rule in check_comma")


def check_keyword(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 4 — keyword include / exclude / frequency, matched on word boundaries.

    Word boundaries, not substrings: "rock" must not be satisfied by "rocket", and a
    forbidden "rock" must not fire on "rocket" either. That is the difference between a
    constraint check and a spelling check.
    """
    if instruction_id == "keywords:existence":
        missing = [k for k in kwargs["keywords"] if not _word_token(k).search(response or "")]
        return _verdict(not missing, f"missing_keywords={missing}")
    if instruction_id == "keywords:forbidden_words":
        hit = [k for k in kwargs["forbidden_words"] if _word_token(k).search(response or "")]
        return _verdict(not hit, f"forbidden_hits={hit}")
    if instruction_id == "keywords:frequency":
        word = kwargs["keyword"]
        n = len(_word_token(word).findall(response or ""))
        target = int(kwargs["frequency"])
        rel = kwargs.get("relation", "at least")
        return _verdict(_rel_ok(n, target, rel),
                        f"keyword={word!r} count={n} {rel} {target}")
    return _verdict(None, "", f"{instruction_id}: no rule in check_keyword")


def check_letter_frequency(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 5 — letter frequency (`the letter e appears at least N times`)."""
    if instruction_id != "keywords:letter_frequency":
        return _verdict(None, "", f"{instruction_id}: no rule in check_letter_frequency")
    letter = str(kwargs["letter"])
    n = (response or "").lower().count(letter.lower())
    target = int(kwargs["let_frequency"])
    rel = kwargs.get("let_relation", "at least")
    return _verdict(_rel_ok(n, target, rel),
                    f"letter={letter!r} count={n} {rel} {target}")


def check_case(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 6 — case constraints: all caps, lowercase, capitalised-word counts."""
    body = response or ""
    if instruction_id == "change_case:english_capital":
        bad = re.findall(r"[a-z]", body)
        return _verdict(not bad, f"lowercase_letters={len(bad)} (must be 0)")
    if instruction_id == "change_case:english_lowercase":
        bad = re.findall(r"[A-Z]", body)
        return _verdict(not bad, f"uppercase_letters={len(bad)} (must be 0)")
    if instruction_id == "change_case:capital_word_frequency":
        words = body.split()
        capital = [w for w in words if w.isupper()]
        target = int(kwargs["capital_frequency"])
        rel = kwargs.get("capital_relation", "at least")
        return _verdict(_rel_ok(len(capital), target, rel),
                        f"capital_words={len(capital)} {rel} {target}")
    return _verdict(None, "", f"{instruction_id}: no rule in check_case")


def check_formatting(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 7 — formatting presence: JSON validity, bullets, highlights, title, postscript."""
    body = response or ""
    if instruction_id == "detectable_format:json_format":
        try:
            json.loads(body.strip())
            return _verdict(True, "json.loads ok")
        except Exception as exc:  # noqa: BLE001 - the error IS the detail
            return _verdict(False, f"json.loads failed: {type(exc).__name__}: {exc}")
    if instruction_id == "detectable_format:number_bullet_lists":
        n = len(re.findall(r"^\s*[\*\-]\s+", body, flags=re.MULTILINE))
        target = int(kwargs["num_bullets"])
        return _verdict(n >= target, f"bullets={n} >= {target}")
    if instruction_id == "detectable_format:number_highlighted_sections":
        spans = re.findall(r"(?<!\*)\*([^*\n]+)\*(?!\*)", body)
        target = int(kwargs["num_highlights"])
        return _verdict(len(spans) >= target, f"highlighted_sections={len(spans)} >= {target}")
    if instruction_id == "detectable_format:title":
        m = re.search(r"<<[^<>\n]+>>", body)
        return _verdict(m is not None, f"title={'found' if m else 'absent'} (<<title>>)")
    if instruction_id == "detectable_content:postscript":
        marker = str(kwargs["postscript_marker"])
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        ok = bool(lines) and lines[-1].startswith(marker)
        return _verdict(ok, f"last_line={lines[-1][:40]!r} starts_with={marker!r}" if lines
                        else "no non-empty line")
    return _verdict(None, "", f"{instruction_id}: no rule in check_formatting")


def check_startend(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 8 — start-with / end-with phrase, and a full quotation."""
    body = (response or "").strip()
    if instruction_id == "startend:end_checker":
        phrase = str(kwargs["end_phrase"])
        ok = body.endswith(phrase)
        detail = f"endswith={ok!r} phrase={phrase[:60]!r}"
        if not ok and body.lower().endswith(phrase.lower()):
            detail += " (case-insensitive would match; rule is case-sensitive)"
        return _verdict(ok, detail)
    if instruction_id == "startend:quotation":
        n = body.count('"')
        ok = body.startswith('"') and body.endswith('"') and n == 2
        return _verdict(ok, f"starts/ends_with_quote={body.startswith(chr(34)) and body.endswith(chr(34))} quote_count={n} (must be 2)")
    return _verdict(None, "", f"{instruction_id}: no rule in check_startend")


def check_separator(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 9 — separator constraints (`separate … with N SECTION markers`)."""
    if instruction_id != "detectable_format:multiple_sections":
        return _verdict(None, "", f"{instruction_id}: no rule in check_separator")
    spliter = str(kwargs["section_spliter"])
    target = int(kwargs["num_sections"])
    parts = [p for p in (response or "").split(spliter) if p.strip()]
    n = len(parts)
    return _verdict(n >= target, f"sections(splitter={spliter!r})={n} >= {target}")


def check_placeholder(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 10 — placeholder count (`at least N placeholders such as [name]`)."""
    if instruction_id != "detectable_content:number_placeholders":
        return _verdict(None, "", f"{instruction_id}: no rule in check_placeholder")
    n = len(re.findall(r"\[[^\[\]\n]+\]", response or ""))
    target = int(kwargs["num_placeholders"])
    return _verdict(n >= target, f"placeholders={n} >= {target}")


# --- Amendment 8 additions: three mechanical families, one named function each --------

CONSTRAINED_RESPONSES = (
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
)


def check_repeat_prompt(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 11 — repeat the request word for word, then answer.

    The frozen prompts are explicit about POSITION: "do not say any words or characters
    before repeating the request". So the rule is start-with after whitespace
    normalisation (case preserved — "word for word"), and containment is recorded as a
    diagnostic because the weaker upstream reading (`prompt in response`) would pass a
    reply that prefixes the repetition with chatter.
    """
    if instruction_id != "combination:repeat_prompt":
        return _verdict(None, "", f"{instruction_id}: no rule in check_repeat_prompt")
    prompt = str(kwargs.get("prompt_to_repeat") or "")
    got = _squeeze(response or "")
    want = _squeeze(prompt)
    if not want:
        return _verdict(None, "", "combination:repeat_prompt: empty prompt_to_repeat")
    starts = got.startswith(want)
    contains = want in got
    return _verdict(starts,
                    f"starts_with_prompt={starts} contains_prompt={contains} "
                    f"prompt_chars={len(want)}")


def check_constrained_response(response: str, kwargs: dict, instruction_id: str) -> dict:
    """Family 12 — answer with exactly one of the three fixed phrases.

    The ten frozen prompts phrase this three ways ("Choose from …", "Answer with exactly
    one of …", "Your answer must contain one of the following exact phrases …"), so the
    mechanical rule accepts both renderings: the reply must contain EXACTLY ONE of the
    three phrases and no second one. `exact_match` records the stricter reading, so an
    item that fails only under strictness is visible rather than silently re-scored —
    and a reply that says both "yes" and "no" fails under either reading.
    """
    if instruction_id != "detectable_format:constrained_response":
        return _verdict(None, "", f"{instruction_id}: no rule in check_constrained_response")
    body = (response or "").strip()
    hits = [p for p in CONSTRAINED_RESPONSES if p in body]
    exact = bool(hits) and body == hits[0]
    return _verdict(len(hits) == 1,
                    f"phrases_found={len(hits)} exact_match={exact} hit={hits[:1]}")


def check_nth_paragraph_first_word(response: str, kwargs: dict,
                                   instruction_id: str) -> dict:
    """Family 13 — exact paragraph count, and the nth paragraph starts with a word.

    Two details are decided by the corpus itself:
      * the comparison is CASE-INSENSITIVE — the kwargs carry `president` while the
        prompt asks for `President`; a case-sensitive compare would fail every model
        that follows the prompt, which is the instrument-failure shape;
      * leading punctuation is stripped from the paragraph's first token, because some
        items also require the whole response in quotes and `"weekend` is the word
        `weekend` preceded by a quote.
    """
    if instruction_id != "length_constraints:nth_paragraph_first_word":
        return _verdict(None, "",
                        f"{instruction_id}: no rule in check_nth_paragraph_first_word")
    paragraphs = _paragraphs(response)
    target_n = int(kwargs["num_paragraphs"])
    nth = int(kwargs["nth_paragraph"])
    want = str(kwargs["first_word"])
    if len(paragraphs) != target_n:
        return _verdict(False, f"paragraphs={len(paragraphs)} != {target_n} "
                               "(paragraph count fails first)")
    if not 1 <= nth <= len(paragraphs):
        return _verdict(False, f"nth_paragraph={nth} out of range for {len(paragraphs)}")
    words = paragraphs[nth - 1].split()
    raw = words[0] if words else ""
    first = re.sub(r"^[^\w]+", "", raw)
    ok = first.lower() == want.lower()
    return _verdict(ok, f"paragraphs={len(paragraphs)} first_word_raw={raw!r} "
                        f"compared={first!r} want={want!r} "
                        f"case_sensitive_match={first == want}")


# The ten families, and the frozen set's instruction ids each one scores. This table is
# the whole scored population: an id absent from it is `unscored_constraint` by name.
FAMILIES: dict[str, tuple[str, ...]] = {
    "word_count": ("length_constraints:number_words",),
    "count_units": (
        "length_constraints:number_sentences",
        "length_constraints:number_paragraphs",
        "combination:two_responses",
    ),
    "comma": ("punctuation:no_comma",),
    "keyword": (
        "keywords:existence",
        "keywords:forbidden_words",
        "keywords:frequency",
    ),
    "letter_frequency": ("keywords:letter_frequency",),
    "case": (
        "change_case:english_capital",
        "change_case:english_lowercase",
        "change_case:capital_word_frequency",
    ),
    "formatting": (
        "detectable_format:json_format",
        "detectable_format:number_bullet_lists",
        "detectable_format:number_highlighted_sections",
        "detectable_format:title",
        "detectable_content:postscript",
    ),
    "startend": ("startend:end_checker", "startend:quotation"),
    "separator": ("detectable_format:multiple_sections",),
    "placeholder": ("detectable_content:number_placeholders",),
    # Amendment 8 — three mechanical families added before any config was scored.
    "repeat_prompt": ("combination:repeat_prompt",),
    "constrained_response": ("detectable_format:constrained_response",),
    "nth_paragraph_first_word": ("length_constraints:nth_paragraph_first_word",),
}

CHECKERS: dict[str, tuple[str, object]] = {}
for _family, _ids in FAMILIES.items():
    _fn = globals()["check_" + _family]
    for _id in _ids:
        CHECKERS[_id] = (_family, _fn)

# The residual, named rather than silently counted. Amendment 8 added the other three
# mechanical ids; `response_language` stays out because verifying a language needs a
# language identifier, a different instrument with its own error rate.
UNSCORED_IDS: dict[str, str] = {
    "language:response_language":
        "needs a language identifier (a different instrument with its own error rate); "
        "deliberately left unscored by Amendment 8",
}


def _eval_constraints(text: str, verify: dict) -> dict:
    """Run every constraint in `verify` against ONE text. Shared by the answer-region
    score and the whole-text diagnostic, so the two can never diverge in their rules."""
    ids = list(verify.get("instruction_id_list") or [])
    kwargs_list = list(verify.get("kwargs") or [])
    results = []
    for iid, kw in zip(ids, kwargs_list):
        entry = CHECKERS.get(iid)
        if entry is None:
            return {
                "score": "unscored_constraint",
                "unscored_reason": UNSCORED_IDS.get(iid, f"{iid}: no rule registered"),
                "unscored_id": iid,
                "constraints": [{"id": iid, "ok": None, "detail": "unscored"}],
            }
        family, fn = entry
        v = dict(fn(text, kw, iid))
        v["id"] = iid
        v["family"] = family
        results.append(v)
        if v["ok"] is None:
            return {
                "score": "unscored_constraint",
                "unscored_reason": v["reason"] or f"{iid}: rule returned no verdict",
                "unscored_id": iid,
                "constraints": results,
            }
    failed = [r for r in results if r["ok"] is False]
    return {
        "score": int(not failed),
        "unscored_reason": None,
        "unscored_id": None,
        "constraints": results,
    }


def score_ifeval(response: str, verify: dict, whole_text: str | None = None) -> dict:
    """Score one ifeval item against its own constraint list.

    All constraints must pass. Any constraint that is unscored (unknown id, unknown
    relation, or a rule that returns None) makes the whole ITEM `unscored_constraint`,
    because a partial check cannot be reported as a pass.

    `response` is the ANSWER region: LFM3 always thinks, and the constraint is about the
    text the user is given, not the reasoning trace. `whole_text` is the full completion;
    when provided, the whole-text verdict is recorded beside the answer-region one
    (`score_whole_text` per item, `ok_whole_text` per constraint) so the choice of region
    is a visible measurement rather than an assumption.
    """
    primary = _eval_constraints(response, verify)
    primary["region"] = "answer"
    if whole_text is not None and whole_text != response:
        alt = _eval_constraints(whole_text, verify)
        primary["score_whole_text"] = alt["score"]
        for a, b in zip(primary["constraints"], alt["constraints"]):
            a["ok_whole_text"] = b.get("ok")
    else:
        primary["score_whole_text"] = primary["score"]
    return primary


# ===========================================================================
# eval set
# ===========================================================================


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_items(path: str, task: str = "", limit: int = 0, only: str = "") -> list[dict]:
    items = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if task and rec.get("task") != task:
                continue
            if only and only not in rec.get("id", ""):
                continue
            items.append(rec)
            if limit and len(items) >= limit:
                break
    return items


# ===========================================================================
# card state / GPU gate
# ===========================================================================


def card_state() -> dict:
    """The fields the space's rules require beside every number."""
    fields = ("clocks.current.sm,clocks.max.sm,power.draw,power.limit,"
              "temperature.gpu,memory.used,memory.free")
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return {"raw": f"unavailable: {type(exc).__name__}: {exc}"}
    parts = [p.strip() for p in out.split(",")]
    keys = ["clocks.current.sm", "clocks.max.sm", "power.draw", "power.limit",
            "temperature.gpu", "memory.used", "memory.free"]
    state = {"raw": out}
    for k, v in zip(keys, parts):
        state[k] = v
    return state


def require_idle_gpu(min_free_mib: int = 4300, max_used_mib: int = 700) -> dict:
    """One GPU, 6 GB, shared: refuse to be the second load rather than OOM beside it."""
    st = card_state()
    try:
        used = int(str(st.get("memory.used", "0")).split()[0])
        free = int(str(st.get("memory.free", "0")).split()[0])
    except (ValueError, IndexError):
        raise SystemExit(f"cannot read GPU memory state: {st.get('raw')!r}")
    if used > max_used_mib:
        raise SystemExit(
            f"GPU already busy ({used} MiB used > {max_used_mib}); refusing to load a second model. "
            "One GPU in this space, and a second load fails outright."
        )
    if free < min_free_mib:
        raise SystemExit(f"only {free} MiB free, need >= {min_free_mib}; refusing to load")
    return st


# ===========================================================================
# back ends — one interface, two implementations
# ===========================================================================


@dataclass
class GenResult:
    text: str = ""
    finish_reason: str = ""
    generated_tokens: int | None = None
    prompt_tokens: int | None = None
    ttft_ms: float | None = None      # prefill / first token
    decode_ms: float | None = None    # remaining generation
    wall_ms: float = 0.0
    usage: dict = field(default_factory=dict)
    error: str | None = None
    # True/False when the caller can inspect the rendered prompt; None when the serving
    # stack owns the template (HTTP) and the split is therefore not measurable.
    think_opened_in_prompt: bool | None = None
    batch_size: int = 1
    # Generated token ids and per-step top-2 margins, for equivalence diagnostics only.
    # NOT written to per-item rows (score_result does not copy them), so they add no
    # weight to the record.
    token_ids: list[int] | None = None
    trace: list[dict] | None = None


class HttpBackend:
    """A chat/completions endpoint (llama.cpp 30001, SGLang 30000).

    Reuses `scripts/quality-smoke.py`'s request shape; streaming is deliberately not
    used here because the scorer wants one complete reply per item and an error body
    rather than a half-stream. `thinking_tokens`/`answer_tokens` need a tokenizer: the
    local model directory is used read-only when it exists, otherwise the fields are
    null and `token_counts` says so — a fabricated split would be worse than an absent one.
    """

    def __init__(self, port: int = 30001, timeout: float = 1800.0,
                 tokenizer_path: str = MODEL_DEFAULT, api: str = "chat"):
        import urllib.request  # noqa: F401  (imported here so --backend hf needs no http)

        if api != "chat":
            raise SystemExit(
                f"--api {api!r} is not implemented: this scorer speaks chat/completions "
                "only (SGLang serves it at /v1/chat/completions, llama.cpp at "
                "/v1/chat/completions). Refusing rather than silently sending a chat "
                "payload to an endpoint that expects a different shape."
            )
        self.port = port
        self.timeout = timeout
        self.api = api
        self.tokenizer = None
        self.tokenizer_note = "unavailable"
        if tokenizer_path and os.path.isdir(tokenizer_path):
            try:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_path, trust_remote_code=True
                )
                self.tokenizer_note = tokenizer_path
            except Exception as exc:  # noqa: BLE001
                self.tokenizer_note = f"load failed: {type(exc).__name__}: {exc}"

    def describe(self) -> dict:
        return {"kind": "http", "api": self.api, "port": self.port,
                "token_counts": self.tokenizer_note}

    def count_tokens(self, text_part: str) -> int | None:
        if self.tokenizer is None:
            return None
        return len(self.tokenizer(text_part, add_special_tokens=False)["input_ids"])

    def generate(self, prompt: str, max_tokens: int, trace: bool = False) -> GenResult:
        # `trace` is accepted for interface parity only: an HTTP reply carries no token ids
        # or logits, so the equivalence control reports it as NOT MEASURED here.
        import urllib.error
        import urllib.request

        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "top_p": 1,
            # `enable_thinking` is NOT sent: LFM3 thinks by design, and a false here
            # would make the scorer measure a different model.
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:400]
            return GenResult(wall_ms=(time.time() - t0) * 1000,
                             error=f"HTTP {exc.code}: {detail}")
        except Exception as exc:  # noqa: BLE001
            return GenResult(wall_ms=(time.time() - t0) * 1000,
                             error=f"{type(exc).__name__}: {exc}")
        wall_ms = (time.time() - t0) * 1000
        choice = (body.get("choices") or [{}])[0]
        usage = body.get("usage") or {}
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        # Some servers put the reasoning in a separate field; re-attach it so the
        # think/answer split sees the same text shape as the local back end.
        for k in ("reasoning_content", "reasoning"):
            if msg.get(k):
                text = msg[k] + THINK_END + text
                break
        gen = usage.get("completion_tokens") or usage.get("output_tokens")
        return GenResult(
            text=text,
            finish_reason=choice.get("finish_reason") or "",
            generated_tokens=gen,
            prompt_tokens=usage.get("prompt_tokens"),
            wall_ms=wall_ms,
            usage=usage,
            # The server owns the template here; leaving this None makes an
            # unmeasurable split say "unknown" instead of inventing 0.
            think_opened_in_prompt=None,
        )

    def reset_sequence_state(self) -> dict:
        return {}

    def generate_batch(self, prompts: list[str], max_tokens: int,
                       trace: bool = False) -> list[GenResult]:
        """Serial requests: HTTP has no batched decode here, so `batch_size` stays 1 in
        each result. The interface is uniform so the runner does not branch, but the
        record must not claim a batching that did not happen."""
        return [self.generate(p, max_tokens, trace=trace) for p in prompts]


def resolve_arm_mode(adapter_path: str, arm: str) -> str:
    """What the requested run IS, decided before any weights are touched.

    `stock`   — no adapter, no arm: T=1 stock, plan None. The comparator; unchanged.
    `arm_a1`  — no adapter, arm=a1: `arms.build_arm(model, "a1")`, the training-free
                looped bar. It has no weights, so its PLAN is the arm.
    `adapter` — an adapters.pt bundle; the bundle's own arm is authoritative.

    Both refusals are loud on purpose: `--adapter … --arm a1` would be weights wearing
    the bar's name, and `--arm a2..a5` without weights would be an untrained arm reported
    under a trained arm's name. The bar must be the bar, not a label on something else.
    """
    a = (arm or "").strip().lower()
    if adapter_path:
        if a == "a1":
            raise SystemExit(
                "--adapter with --arm a1: A1 is the TRAINING-FREE arm and has no weights, "
                "so an adapter given with it is either a mistake or another arm's weights "
                "under A1's name. Refusing to guess; drop one of the two."
            )
        return "adapter"
    if not a:
        return "stock"
    if a == "a1":
        return "arm_a1"
    raise SystemExit(
        f"--arm {a} without --adapter: a2/a3/a4/a5 are TRAINED arms and exist only as "
        f"their adapters.pt; there is no weightless {a}. Only a1 is weightless. Refusing."
    )


class HFBackend:
    """In-process base LFM3-1.7B + an optional trained arm adapter.

    The adapters under `~/.local/state/lfm3/train-run-*/…/adapters.pt` are this repo's
    own schema-2 bundles (`scripts/arms.py`), NOT PEFT — the trainer writes the arm's
    own modules. They are loaded through the same `build_arm()` that trained them, so
    the architecture cannot drift from the weights. A genuine PEFT directory is
    refused by name rather than half-supported (peft is not in this venv).

    Generation is a manual decode loop because the looped model has no stock
    `generate()` path: `forward_looped` with a plan-sized cache is the one path the G0
    harness validated. `scripts/compat.py` supplies the documented transformers-5.19
    conv-state shim; without it stock decode raises (spike-G0.md §6).
    """

    def __init__(self, model_path: str = MODEL_DEFAULT, adapter: str = "",
                 arm: str = "", device: str = "cuda:0",
                 require_idle: bool = True):
        import torch

        self.torch = torch
        self.device = device
        self.model_path = model_path
        self.card_before_load = require_idle_gpu() if require_idle else card_state()

        sys.path.insert(0, HERE)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from compat import apply_conv_state_return_fix

        # Refuse a quantized checkpoint HERE, by name, rather than letting the first
        # Linear in the looped forward raise `BFloat16 != Float8_e4m3fn` 40 seconds in.
        cfg_path = os.path.join(model_path, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as fh:
                cfg = json.load(fh)
            if cfg.get("quantization_config"):
                raise SystemExit(
                    f"{model_path} is quantized ({cfg.get('quantization_config', {}).get('quant_method', 'fp8')}): "
                    "compressed-tensors weights meet BF16 activations in the looped forward "
                    "and raise a dtype error at the first Linear. The repo's documented "
                    "route is the dequantized BF16 copy:\n"
                    "  .venv/bin/python scripts/dequant_fp8_to_bf16.py --out .artifacts/bf16\n"
                    "  (reads ~/Models read-only; writes ~3.4 GB to local disk)\n"
                    "then pass --model .artifacts/bf16. Refusing rather than half-loading."
                )

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # Left padding is what makes a batch equivalent to the items run alone: the
        # causal mask and per-row position_ids hide the pads, and the causal conv's
        # window never sees a FUTURE pad. Right padding would put real tokens before
        # pads on some rows and change what they compute.
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = 124893
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, trust_remote_code=True,
            attn_implementation="sdpa",
        ).eval()
        self.model = self.model.to(device)
        # The patch must be applied before any decode, and applied to the CONCRETE
        # cache class (compat.py documents a first attempt that patched the abstract
        # mixin and silently did nothing).
        self.conv_fix = apply_conv_state_return_fix()

        self.bundle = None
        self.plan = None
        self.adapter_path = adapter
        self.arm = (arm or "").strip().lower()
        self.adapter_meta: dict = {}
        self.modules: list = []
        mode = resolve_arm_mode(adapter, arm)
        if mode == "adapter":
            self._load_adapter(adapter, arm)
        elif mode == "arm_a1":
            # A1 is a first-class arm in arms.py (the training-free looped bar the
            # pre-registration compares every trained arm against). It has NO weights:
            # its plan IS the arm. Without this branch the bar is unreachable from the
            # scorer's CLI, and the comparison has no reference.
            self._build_weightless_arm("a1")
        self.card_after_load = card_state()

    # -- adapter ---------------------------------------------------------
    def _build_weightless_arm(self, arm: str) -> None:
        """Build an arm that has no weights (A1: the training-free looped bar).

        `arms.build_arm` treats A1 as first-class — its own docstring says the dynamic
        control is "zeroing the adapters must reproduce A1's logits" — so the bar is
        built through the SAME entry point that builds the trained arms, never
        re-implemented here. Stock stays the no-arm path (plan None, T=1); this branch
        is reached only by an explicit --arm.
        """
        from arms import BLOCK_END, BLOCK_START, build_arm

        bundle = build_arm(self.model, arm=arm, block=(BLOCK_START, BLOCK_END),
                           device=self.device)
        self.bundle = bundle
        self.plan = bundle.plan
        self.modules = bundle.modules
        self.arm = arm
        self.adapter_meta = {
            "path": None,
            "arm": arm,
            "weights": "none (training-free arm)",
            "step": None,
            "meta": {k: v for k, v in (bundle.meta or {}).items() if k != "param_match"},
            "layer_passes_per_token": bundle.meta.get("layer_passes_per_token"),
        }

    def _load_adapter(self, path: str, arm: str) -> None:
        torch = self.torch
        if os.path.isdir(path):
            if os.path.exists(os.path.join(path, "adapter_config.json")):
                raise SystemExit(
                    "PEFT adapter directory detected, but `peft` is not installed in the "
                    "repo venv and this repo's trainer does not write PEFT: it writes "
                    "schema-2 arm bundles (scripts/arms.py) to adapters.pt. Point --adapter "
                    "at that file. (No silent half-support: an adapter that does not load "
                    "is not an arm.)"
                )
            cand = os.path.join(path, "adapters.pt")
            if os.path.exists(cand):
                path = cand
            else:
                raise SystemExit(f"--adapter directory has no adapters.pt: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "modules" not in payload:
            raise SystemExit(
                f"{path} is not an arms schema-2 bundle (keys: "
                f"{sorted(payload)[:10] if isinstance(payload, dict) else type(payload).__name__})"
            )
        meta = payload.get("meta") or {}
        cfg = payload.get("config") or {}
        bundle_arm = (payload.get("arm") or meta.get("arm") or "").lower()
        requested = (arm or "").strip().lower()
        if requested and bundle_arm and requested != bundle_arm:
            raise SystemExit(
                f"--arm {requested} conflicts with the adapter bundle's own arm "
                f"{bundle_arm} ({path}). The weights define the arm; refusing to relabel "
                "them — a renamed arm is a claim about weights that did not change."
            )
        arm = requested or bundle_arm
        if not arm:
            raise SystemExit(f"{path}: no arm in payload or --arm")
        block = meta.get("block") or cfg.get("block") or (8, 11)
        rank = int(meta.get("rank") or cfg.get("rank") or 16)
        alpha_init = float(cfg.get("alpha_init") or 0.5)
        from arms import build_arm

        kwargs = dict(arm=arm, block=tuple(block), rank=rank, alpha_init=alpha_init,
                      device=self.device)
        if arm == "a3":
            kwargs["lora_targets"] = tuple(meta.get("lora_targets") or ())
            kwargs["lora_rank"] = int(meta.get("lora_rank") or rank)
            if not kwargs["lora_targets"]:
                raise SystemExit(f"{path}: a3 bundle carries no lora_targets")
        if arm == "a4":
            kwargs["delta_rank"] = int(meta.get("delta_rank") or cfg.get("delta_rank") or 16)
        if arm == "a5":
            kwargs["delta_rank"] = int(meta.get("delta_rank") or cfg.get("delta_rank") or 16)
        bundle = build_arm(self.model, **kwargs)
        sd_list = payload["modules"]
        if len(sd_list) != len(bundle.modules):
            raise SystemExit(
                f"{path}: bundle has {len(sd_list)} module state_dicts but arm {arm} "
                f"builds {len(bundle.modules)} modules — refusing a shape mismatch"
            )
        for mod, sd in zip(bundle.modules, sd_list):
            # STRICT MAY NOT DEMAND THE FROZEN BASE. A3's LoRALinear wraps the pretrained
            # nn.Linear as a SUBMODULE (self.base), so module.state_dict() contains
            # base.weight/base.bias -- but the trainer saves ONLY THE DELTA (lora_A/lora_B),
            # correctly, because base is frozen and identical to the model's own weights.
            # A strict load therefore fails on a COMPLETE bundle:
            #   RuntimeError: Missing key(s) in state_dict: "base.weight", "base.bias"
            # measured 2026-12-09 on a3 BOTH seeds, rc=1, 0/1041 items, on every item.
            #
            # So: accept missing keys ONLY under base.*, and keep failing loudly on anything
            # else. Blanket strict=False would hide a genuinely incomplete bundle, which is the
            # defect this guard exists to catch.
            #
            # INSTRUMENT-NEUTRAL FOR EVERY OTHER ARM, and that is what makes it safe to land
            # mid-run: a1/a2/a4/a5 modules have no `base` submodule, so their missing set is
            # empty and this branch behaves exactly as the strict load did. Verified by
            # /tmp/prove_a3_neutral.py over the real bundles.
            payload_sd = {k: torch.as_tensor(v) for k, v in sd.items()}
            missing, unexpected = mod.load_state_dict(payload_sd, strict=False)
            bad_missing = [k for k in missing if not k.startswith("base.")]
            if bad_missing or unexpected:
                raise SystemExit(
                    f"{path}: adapter module {type(mod).__name__} is INCOMPLETE - "
                    f"missing(non-base)={bad_missing[:6]} unexpected={list(unexpected)[:6]}. "
                    "Only base.* may be absent (frozen pretrained weights)."
                )
        self.bundle = bundle
        self.plan = bundle.plan
        self.modules = bundle.modules
        self.arm = arm
        self.adapter_meta = {
            "path": os.path.abspath(path),
            "arm": arm,
            "step": payload.get("step"),
            "meta": {k: v for k, v in meta.items() if k != "param_match"},
            "layer_passes_per_token": bundle.meta.get("layer_passes_per_token"),
            "conv_state_fix": bool(self.conv_fix),
        }

    # -- generation ------------------------------------------------------
    def _reset_state(self) -> dict:
        """Clear per-sequence state so items cannot leak into each other.

        A2/A3/A4 carry no cross-token state (their gates are parameters). A5 carries
        `_h1` (the previous position's pass-1 output) and a doc_start context; both are
        sequence state and both are cleared here, or item N+1 would be conditioned on
        item N's last token.
        """
        cleared = {}
        for i, mod in enumerate(self.modules):
            if hasattr(mod, "reset") and callable(mod.reset):
                mod.reset()
                cleared[f"module{i}.reset"] = True
            if hasattr(mod, "_h1"):
                mod._h1 = None
                cleared[f"module{i}._h1"] = True
        return cleared

    def generate(self, prompt: str, max_tokens: int, trace: bool = False) -> GenResult:
        """One item — the batch-of-one case of the same code path, not a second loop."""
        return self.generate_batch([prompt], max_tokens, trace=trace)[0]

    def generate_batch(self, prompts: list[str], max_tokens: int,
                       trace: bool = False) -> list[GenResult]:
        """Greedy generation over a LEFT-PADDED batch, with per-item stopping.

        Why batching: the looped forward is a per-token Python loop and the card sat at
        ~47% MEAN utilisation during a single-sequence decode (measured), so the cost is
        per-token overhead, not GPU work. A batch amortises that overhead across rows.

        Correctness rules, because speed is worthless if it changes a verdict:
          * left padding, causal masks from the real attention_mask, and per-row
            position_ids derived from that mask, so a padded row computes exactly what
            it computes alone;
          * PER-ITEM stop: a row that emits EOS is dropped from the batch immediately
            (cache, mask and positions shrink to the survivors), so it neither keeps
            generating nor contributes tokens to any other row's record;
          * a row still alive after `max_tokens` steps ends as finish_reason="length"
            — budget exhaustion, exactly as in the single path.
        """
        torch = self.torch
        self._reset_state()
        B = len(prompts)
        texts = [self.tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False
        ) for p in prompts]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True)
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        prompt_lens = [int(x) for x in mask.sum(-1).tolist()]
        # Pads get position 0 (masked out of attention); real tokens get 0..L-1, the same
        # positions an unpadded run would give them.
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0).to(self.device)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = int(self.model.config.pad_token_id)
        eos_ids = self.model.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        eos_ids = set(eos_ids or [])

        gen: list[list[int]] = [[] for _ in range(B)]
        traces: list[list[dict]] = [[] for _ in range(B)]
        finish = ["" for _ in range(B)]
        rows = list(range(B))          # live rows, as original indices
        t0 = time.time()
        past = None
        with torch.no_grad():
            logits, past = self._step_batch(
                ids, mask, position_ids, past,
                torch.arange(ids.shape[1], device=self.device),
            )
            ttft_ms = (time.time() - t0) * 1000
            t_decode = time.time()
            next_pos = torch.tensor(prompt_lens, device=self.device)
            for step in range(max_tokens):
                next_ids = logits[:, -1].argmax(-1)
                if trace:
                    # top-2 gap at the step that CHOOSES each token: the number that
                    # separates a floating-point reduction-order flip from a real bug.
                    top = torch.topk(logits[:, -1].float(), k=2, dim=-1)
                survivors, tokens = [], []
                for r, orig in enumerate(rows):
                    tok = int(next_ids[r])
                    if tok in eos_ids:
                        finish[orig] = "stop"
                        continue
                    gen[orig].append(tok)
                    if trace:
                        traces[orig].append({
                            "id": tok,
                            "top1_id": int(top.indices[r, 0]),
                            "top2_id": int(top.indices[r, 1]),
                            "top1": float(top.values[r, 0]),
                            "top2": float(top.values[r, 1]),
                            "margin": float(top.values[r, 0] - top.values[r, 1]),
                        })
                    survivors.append(r)
                    tokens.append(tok)
                if not survivors:
                    break
                if len(survivors) != len(rows):
                    self._shrink_cache(past, survivors)
                    rows = [rows[r] for r in survivors]
                    next_pos = next_pos[survivors]
                    mask = mask[survivors]
                    logits = logits[survivors]
                if step == max_tokens - 1:
                    break
                feed = torch.tensor(tokens, device=self.device).unsqueeze(1)
                mask = torch.cat(
                    [mask, torch.ones((len(rows), 1), dtype=mask.dtype,
                                      device=mask.device)], dim=1,
                )
                cache_len = int(mask.shape[1]) - 1
                logits, past = self._step_batch(
                    feed, mask, next_pos.unsqueeze(1), past,
                    torch.tensor([cache_len], device=self.device),
                )
                next_pos = next_pos + 1
            decode_ms = (time.time() - t_decode) * 1000
        for orig in rows:
            if finish[orig] == "":
                finish[orig] = "length"
        wall_ms = (time.time() - t0) * 1000
        out = []
        for i in range(B):
            text = self.tokenizer.decode(gen[i], skip_special_tokens=True)
            out.append(GenResult(
                text=text,
                finish_reason=finish[i] or "length",
                generated_tokens=len(gen[i]),
                prompt_tokens=prompt_lens[i],
                ttft_ms=ttft_ms,
                decode_ms=decode_ms,
                wall_ms=wall_ms,
                usage={"prompt_tokens": prompt_lens[i],
                       "completion_tokens": len(gen[i])},
                think_opened_in_prompt=prompt_opens_think(texts[i]),
                batch_size=B,
                token_ids=list(gen[i]),
                trace=list(traces[i]) if trace else None,
            ))
        return out

    def _shrink_cache(self, cache, keep: list[int]) -> None:
        """Drop stopped rows from the KV/conv cache so a finished item stops costing.

        Explicit tensor slicing, then a LOUD check that something was actually shrunk: a
        silent no-op here would mean a row the record calls `stop` keeps generating, and
        a mismatch would surface later as a good row's cache being written at the wrong
        index.
        """
        torch = self.torch
        if cache is None or not keep:
            return
        idx = torch.tensor(keep, dtype=torch.long, device=self.device)
        touched = 0
        for layer in getattr(cache, "layers", []):
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if isinstance(t, torch.Tensor) and t.dim() >= 1:
                    setattr(layer, attr, t.index_select(0, idx.to(t.device)))
                    touched += 1
            for attr in ("conv_states", "recurrent_states"):
                d = getattr(layer, attr, None)
                if isinstance(d, dict):
                    for k, v in list(d.items()):
                        if isinstance(v, torch.Tensor) and v.dim() >= 1:
                            d[k] = v.index_select(0, idx.to(v.device))
                            touched += 1
        if touched == 0:
            raise SystemExit(
                "_shrink_cache: no cache tensors were shrunk; refusing to keep generating "
                "for rows that have stopped (a silent no-op would make a finished item "
                "keep generating while its record says stop)."
            )

    def _step_batch(self, ids, attention_mask, position_ids, past, cache_position):
        import torch

        if self.plan is None:
            out = self.model(
                input_ids=ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past,
                use_cache=True,
                cache_position=cache_position,
            )
            return out.logits, out.past_key_values
        from loop_model import forward_looped

        logits, new_past = forward_looped(
            self.model, ids, self.plan,
            attention_mask=attention_mask,
            past_key_values=past,
            use_cache=True,
            cache_position=cache_position,
            position_ids=position_ids,
        )
        return logits, new_past

    # -- reporting -------------------------------------------------------
    def describe(self) -> dict:
        d = {
            "kind": "hf",
            "model": os.path.abspath(self.model_path),
            "adapter": self.adapter_path or None,
            "conv_state_fix": bool(self.conv_fix),
            "card_before_load": self.card_before_load,
            "card_after_load": self.card_after_load,
        }
        if self.adapter_meta:
            d["arm"] = self.adapter_meta
        return d

    def adapter_fields(self) -> dict:
        """gate_stats / alpha / hard_token_loss for an adapter run, where available.

        A1 is a training-free arm: it has no adapter, so those fields are honestly null
        rather than absent, and the arm identity still travels in every row.
        """
        if not self.adapter_path:
            if self.adapter_meta.get("arm"):
                return {"arm": self.adapter_meta["arm"], "gate_stats": None,
                        "alpha": None, "hard_token_loss": None,
                        "hard_token_loss_source":
                            "training-free arm: no adapter weights"}
            return {}
        out: dict = {"arm": self.adapter_meta.get("arm"), "gate_stats": None,
                     "alpha": None, "hard_token_loss": None,
                     "hard_token_loss_source": "not carried by the checkpoint (schema 2)"}
        stats = []
        for mod in self.modules:
            for name in ("branch_stats", "collapse_stats"):
                fn = getattr(mod, name, None)
                if callable(fn):
                    try:
                        stats.append(fn())
                    except Exception as exc:  # noqa: BLE001
                        stats.append({"error": f"{type(exc).__name__}: {exc}"})
        if stats:
            out["gate_stats"] = stats
            alphas = [s["alpha"] for s in stats if "alpha" in s]
            out["alpha"] = alphas[0] if len(alphas) == 1 else (alphas or None)
        return out

    def count_tokens(self, text_part: str) -> int | None:
        if not text_part:
            return 0
        return len(self.tokenizer(text_part, add_special_tokens=False)["input_ids"])

    def reset_sequence_state(self) -> dict:
        return self._reset_state()


# ===========================================================================
# scoring runner
# ===========================================================================


def _new_bucket() -> dict:
    return {"n_total": 0, "n_scored": 0, "n_correct": 0,
            "n_budget_exhausted": 0, "n_unscored_constraint": 0}


def aggregate(rows: list[dict], set_info: dict, backend_info: dict,
              max_tokens: int, cards: dict | None = None) -> dict:
    agg: dict = {
        "set": set_info,
        "backend": backend_info,
        "max_tokens_in_force": max_tokens,
        "card_before": (cards or {}).get("before"),
        "card_after": (cards or {}).get("after"),
        "card_sampler": (cards or {}).get("sampler"),
        "math500": _new_bucket(),
        "ifeval": _new_bucket(),
        "overall": _new_bucket(),
        "ifeval_scored_by_family": {},
        "ifeval_unscored_by_id": {},
        "math_reference_kinds": {"numeric": 0, "expression": 0},
        "math_whitespace_decided": 0,
        "ifeval_region_divergence": 0,
        "token_totals": {"thinking": 0, "answer": 0, "generated": 0},
        "errors": 0,
    }
    for row in rows:
        task = row.get("task")
        for bucket in (task, "overall"):
            b = agg.get(bucket)
            if b is None:
                continue
            b["n_total"] += 1
            tag = row.get("bucket")
            if tag == "budget_exhausted":
                b["n_budget_exhausted"] += 1
            elif tag == "unscored_constraint":
                b["n_unscored_constraint"] += 1
            elif tag == "error":
                agg["errors"] += 1
            elif row.get("score") is not None:
                b["n_scored"] += 1
                b["n_correct"] += int(row["score"] == 1)
        if task == "math500":
            kind = (row.get("detail") or {}).get("reference_kind")
            if kind in agg["math_reference_kinds"]:
                agg["math_reference_kinds"][kind] += 1
            if (row.get("detail") or {}).get("decided_by_whitespace_rule"):
                agg["math_whitespace_decided"] += 1
        if task == "ifeval":
            detail = row.get("detail") or {}
            if (row.get("bucket") == "scored"
                    and detail.get("score_whole_text") is not None
                    and detail.get("score") != detail.get("score_whole_text")):
                agg["ifeval_region_divergence"] += 1
            if row.get("bucket") == "unscored_constraint":
                key = detail.get("unscored_id") or "unknown"
                agg["ifeval_unscored_by_id"][key] = agg["ifeval_unscored_by_id"].get(key, 0) + 1
            elif row.get("score") is not None:
                fams = {(c.get("family") or c.get("id")) for c in (detail.get("constraints") or [])}
                for fam in fams:
                    d = agg["ifeval_scored_by_family"].setdefault(fam, {"n": 0, "pass": 0})
                    d["n"] += 1
                    d["pass"] += int(row["score"] == 1)
        for key in ("thinking_tokens", "answer_tokens", "generated_tokens"):
            if row.get(key) is not None:
                agg["token_totals"][key.replace("_tokens", "")] += row[key]
    for bucket in ("math500", "ifeval", "overall"):
        b = agg[bucket]
        b["pass_rate"] = (b["n_correct"] / b["n_scored"]) if b["n_scored"] else None
    return agg


def _rate(b: dict) -> str:
    if not b["n_scored"]:
        return "n/a"
    return f"{b['n_correct']}/{b['n_scored']} = {b['pass_rate']:.4f}"


def print_summary(agg: dict) -> None:
    s = agg["set"]
    print(f"\nEVAL {s['path']} sha256={s['sha256'][:8]}… items={s['n_items']}")
    b = agg["backend"]
    if b.get("kind") == "hf":
        arm = (b.get("arm") or {}).get("arm") if b.get("arm") else "base"
        print(f"  backend=hf model={b['model']} arm={arm} adapter={b.get('adapter')}")
    else:
        print(f"  backend=http port={b.get('port')} api={b.get('api')}")
    print(f"  max_tokens_in_force={agg['max_tokens_in_force']}  "
          f"budget_exhausted={agg['overall']['n_budget_exhausted']} "
          f"(finish_reason=length)  "
          f"errors={agg['errors']}")
    cb, ca = agg.get("card_before") or {}, agg.get("card_after") or {}
    print(f"  card before: clocks {cb.get('clocks.current.sm')}/{cb.get('clocks.max.sm')} MHz  "
          f"power {cb.get('power.draw')} of {cb.get('power.limit')}  "
          f"temp {cb.get('temperature.gpu')}  mem.used {cb.get('memory.used')}")
    print(f"  card after : clocks {ca.get('clocks.current.sm')}/{ca.get('clocks.max.sm')} MHz  "
          f"power {ca.get('power.draw')} of {ca.get('power.limit')}  "
          f"temp {ca.get('temperature.gpu')}  mem.used {ca.get('memory.used')}")
    smp = agg.get("card_sampler") or {}
    named = (f" + external sampler {smp.get('external_log')} every {smp.get('external_interval_s')}s"
             if smp.get("external_log") else " (no external sampler named)")
    print(f"  card witness: {smp.get('mechanism')}{named}")
    m = agg["math500"]
    print(f"  math500   scored {_rate(m)}   "
          f"(budget_exhausted {m['n_budget_exhausted']}, "
          f"refs numeric {agg['math_reference_kinds']['numeric']} / "
          f"expression {agg['math_reference_kinds']['expression']})")
    print(f"            whitespace rule decided {agg['math_whitespace_decided']} item(s) "
          "(strict fails, insensitive passes)")
    i = agg["ifeval"]
    print(f"  ifeval    scored {_rate(i)}   denominator={i['n_scored']} of {i['n_total']}   "
          f"unscored_constraint {i['n_unscored_constraint']} (EXCLUDED, not failed)   "
          f"budget_exhausted {i['n_budget_exhausted']}")
    print(f"            answer-region vs whole-text divergence: "
          f"{agg['ifeval_region_divergence']} item(s)")
    o = agg["overall"]
    print(f"  overall   scored {_rate(o)}   denominator={o['n_scored']} of {o['n_total']}")
    if agg["ifeval_scored_by_family"]:
        print("  ifeval by family (items, a multi-constraint item counts in each of its families):")
        for fam, d in sorted(agg["ifeval_scored_by_family"].items()):
            print(f"    {fam:16s} {d['pass']}/{d['n']}")
    if agg["ifeval_unscored_by_id"]:
        print("  ifeval unscored_constraint by id:")
        for iid, n in sorted(agg["ifeval_unscored_by_id"].items(), key=lambda kv: -kv[1]):
            print(f"    {iid:48s} {n}")
    tt = agg["token_totals"]
    if tt["generated"]:
        print(f"  generated tokens: total {tt['generated']} "
              f"(thinking {tt['thinking']}, answer {tt['answer']})")
    for k in ("card_before", "card_after"):
        c = agg.get(k)
        if c:
            print(f"  {k}: clocks {c.get('clocks.current.sm')}/{c.get('clocks.max.sm')} MHz  "
                  f"power {c.get('power.draw')}  temp {c.get('temperature.gpu')}  "
                  f"mem.used {c.get('memory.used')}")
    print("  NOTE: finish_reason=length is BUDGET EXHAUSTION, excluded from every "
          "denominator; it is never counted as a wrong answer.")


def score_result(item: dict, res: GenResult, backend, max_tokens: int,
                 adapter_fields: dict, batch_size: int = 1) -> dict:
    """Turn one generation into one per-item record (the scoring rules live here).

    `wall_ms`/`ttft_ms`/`decode_ms` are the BATCH's timings when batch_size > 1: a batch
    has one prefill and one decode loop, so per-item amortised cost is wall_ms/batch_size.
    `batch_size` travels in the row so that is never guessed.
    """
    wall_ms = res.wall_ms
    think_part, ans_part, split_how = thinking_parts(
        res.text or "", res.think_opened_in_prompt
    )
    thinking_tokens = None if think_part is None else backend.count_tokens(think_part)
    answer_tokens = None if ans_part is None else backend.count_tokens(ans_part)
    # The ANSWER region is what constraints apply to. When the split is unmeasurable
    # (HTTP, unknown template) the whole text is used and the record says so — an
    # assumption stated in the record, never a silent one.
    if ans_part is None:
        answer_region = res.text or ""
        scoring_region = "whole_text_unknown"
    else:
        answer_region = ans_part
        scoring_region = "answer"
    row = {
        "id": item.get("id"),
        "task": item.get("task"),
        "score": None,
        "bucket": None,
        "thinking_tokens": thinking_tokens,
        "answer_tokens": answer_tokens,
        "thinking_split": split_how,
        "generated_tokens": res.generated_tokens,
        "finish_reason": res.finish_reason,
        "max_tokens": max_tokens,
        "batch_size": batch_size,
        "wall_ms": round(wall_ms, 1),
        "ttft_ms": None if res.ttft_ms is None else round(res.ttft_ms, 1),
        "decode_ms": None if res.decode_ms is None else round(res.decode_ms, 1),
        "prompt_tokens": res.prompt_tokens,
        "adapter": adapter_fields or None,
        "detail": {},
    }
    if res.error:
        row["bucket"] = "error"
        row["error"] = res.error
        return row
    if res.finish_reason == "length":
        # Budget exhaustion, not an answer. Recorded, excluded from every denominator.
        row["bucket"] = "budget_exhausted"
        row["detail"] = {"note": "finish_reason=length: budget spent inside the think block"}
        return row
    if item.get("task") in MATH_TASKS:
        d = score_math(item.get("reference"), res.text or "")
        row["detail"] = d
        row["score"] = d["score"]
        row["bucket"] = "no_answer_extracted" if d["no_answer_extracted"] else "scored"
        return row
    if item.get("task") == IFEVAL_TASK:
        d = score_ifeval(answer_region, item.get("verify") or {},
                         whole_text=res.text or "")
        d["region"] = scoring_region
        row["detail"] = d
        row["score"] = d["score"]
        row["bucket"] = ("unscored_constraint" if d["score"] == "unscored_constraint"
                         else "scored")
        return row
    row["bucket"] = "error"
    row["error"] = f"unknown task {item.get('task')!r}"
    return row


def score_one(item: dict, backend, max_tokens: int, adapter_fields: dict) -> dict:
    """One item through the batch-of-one path (kept for callers and fixtures)."""
    res = backend.generate(item["prompt"], max_tokens)
    return score_result(item, res, backend, max_tokens, adapter_fields, 1)


EQUIV_FIELDS = ("answer_tokens", "thinking_tokens", "finish_reason", "score", "bucket")

# A top-1/top-2 gap below this is a floating-point reduction-order artifact, not a
# batching defect. Declared here so the classification cannot be tuned per run.
#
# The absolute form is for fp32 logits. This model's logits are bf16, where one ULPs at
# |logit| 16-32 is 0.125 and at 32-64 is 0.25 -- so an absolute threshold of 1e-3 calls a
# ONE-ULP event a finding. The ulp-relative form is the one that is meaningful here, and
# MARGIN_ULPS_EPS is its declared boundary.
MARGIN_EPS = 1e-3
MARGIN_ULPS_EPS = 2.0
BF16_REL_EPS = 2.0 ** -7          # bf16 has 8 significand bits


def margin_ulps(top1: float | None, margin: float | None) -> float | None:
    """The top-1/top-2 gap in ULPs of the logit scale it was measured on."""
    if top1 is None or margin is None:
        return None
    scale = abs(float(top1))
    if scale == 0.0:
        return None
    ulp = (2.0 ** math.floor(math.log2(scale))) * BF16_REL_EPS
    return abs(float(margin)) / ulp if ulp > 0 else None


def first_divergence(single_ids: list[int] | None,
                     batched_ids: list[int] | None) -> dict | None:
    """Where two token streams first differ (None when identical)."""
    a, b = list(single_ids or []), list(batched_ids or [])
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return {"index": i, "single_id": x, "batched_id": y}
    if len(a) != len(b):
        n = min(len(a), len(b))
        return {"index": n,
                "single_id": a[n] if n < len(a) else None,
                "batched_id": b[n] if n < len(b) else None,
                "note": "one stream ended first"}
    return None


def classify_divergence(margin: float | None, top1: float | None = None) -> str:
    """`float-reduction` vs `real-difference`.

    With a logit scale available the comparison is in ULPs (the only unit that means the
    same thing at 0.125 and at 0.25); without one it falls back to the absolute eps for
    fp32.
    """
    if margin is None:
        return "unknown"
    u = margin_ulps(top1, margin)
    if u is not None:
        return "float-reduction" if u <= MARGIN_ULPS_EPS else "real-difference"
    return "float-reduction" if abs(margin) < MARGIN_EPS else "real-difference"


def verdict_subset_violations(single_rows: list[dict], batch_rows: list[dict],
                             streams: list[dict], fields=EQUIV_FIELDS) -> dict:
    """Ids whose VERDICT differs while their token streams are IDENTICAL.

    A verdict mismatch is explainable only by a different token stream. If the stream is
    identical and the score still differs, the scoring is not a function of the text — a
    different, worse defect than batching, and this pins it so it cannot pass silently.

    Returns {"violations": [...], "unchecked": [...]}: `unchecked` is a verdict mismatch
    whose stream was not measured, which is CANNOT CHECK rather than a pass.
    """
    measured = {s.get("id"): s for s in streams if s.get("measured")}
    violations, unchecked = [], []
    for a, b in zip(single_rows, batch_rows):
        if a.get("id") != b.get("id"):
            continue
        diff = [f for f in fields if a.get(f) != b.get(f)]
        if not diff:
            continue
        s = measured.get(a.get("id"))
        if s is None:
            unchecked.append({"id": a.get("id"), "fields": diff})
        elif s.get("identical"):
            violations.append({"id": a.get("id"), "fields": diff})
    return {"violations": violations, "unchecked": unchecked}


def is_rank_swap(single_step: dict, batched_step: dict) -> bool:
    """True when the two runs chose each other's runner-up: a swap, not a jump.

    A swap is arithmetic by construction (the same two candidates, ordered differently by
    a last-bit difference). A different token outside the pair is structural and stays a
    finding even when its margin is large.
    """
    return (single_step.get("top1_id") == batched_step.get("top2_id")
            and single_step.get("top2_id") == batched_step.get("top1_id"))


def compare_equivalence(single_rows: list[dict], batch_rows: list[dict],
                        fields: tuple[str, ...] = EQUIV_FIELDS) -> dict:
    """Do batched items produce the SAME verdict as the same items run alone?

    Pure comparison, so it can be tested in both directions without a GPU: identical
    rows pass, and a difference in any field (or in the item count) fails with the
    field named. This is the condition that makes batching usable at all — a fast
    wrong number is worse than the slow right one.
    """
    if len(single_rows) != len(batch_rows):
        return {"passed": False, "n": len(single_rows), "fields": list(fields),
                "mismatches": [{"id": None, "field": "n_items",
                                "single": len(single_rows),
                                "batched": len(batch_rows)}]}
    mismatches = []
    for a, b in zip(single_rows, batch_rows):
        for f in fields:
            if a.get(f) != b.get(f):
                mismatches.append({"id": a.get("id"), "field": f,
                                   "single": a.get(f), "batched": b.get(f)})
    return {"passed": not mismatches, "n": len(single_rows), "fields": list(fields),
            "mismatches": mismatches}


def run_scoring(items: list[dict], backend, max_tokens: int, out_path: str,
                set_info: dict, batch_size: int = 1) -> tuple[list[dict], dict]:
    adapter_fields = backend.adapter_fields() if hasattr(backend, "adapter_fields") else {}
    rows = []
    bs = max(1, batch_size)
    # APPEND, never truncate. Measured 2026-12-08: with "w", the resume filter above reads --out,
    # skips the ids already done, and then this open DESTROYS the file it just read - one restart
    # turned stock.jsonl from 76 rows into 4 and silently lost ~50 min of GPU work. A resumable
    # run writes a PREFIX and appends to it; "w" makes --out a lie about its own contents.
    # A fresh run is unaffected: the file does not exist, so "a" creates it exactly like "w" would.
    fh = open(out_path, "a") if out_path else None
    try:
        total = len(items)
        for start in range(0, total, bs):
            chunk = items[start:start + bs]
            results = backend.generate_batch([it["prompt"] for it in chunk], max_tokens)
            for offset, (item, res) in enumerate(zip(chunk, results), 1):
                k = start + offset
                row = score_result(item, res, backend, max_tokens, adapter_fields,
                                   batch_size=getattr(res, "batch_size", 1))
                rows.append(row)
                if fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                tag = row["bucket"]
                extra = ""
                if tag == "scored":
                    extra = f" score={row['score']}"
                elif tag == "unscored_constraint":
                    extra = f" unscored={((row['detail'] or {}).get('unscored_id'))}"
                elif tag == "budget_exhausted":
                    extra = f" BUDGET max_tokens={max_tokens}"
                elif tag == "error":
                    extra = f" ERROR {row.get('error')}"
                print(f"[{k}/{total}] {row['id']:44s} {tag}{extra} "
                      f"finish={row['finish_reason']} gen={row['generated_tokens']} "
                      f"batch={row['batch_size']} wall={row['wall_ms']:.0f}ms", flush=True)
    finally:
        if fh:
            fh.close()
    # THE WITNESS. A number travels with its card state or it is not reproducible, and the
    # scoring path is the instrument the real run uses. The artifact also NAMES the sampler and
    # its log path: an external 60 s sampler is evidence only if a later reader can find it.
    interval = os.environ.get("LFM3_CARD_SAMPLER_INTERVAL_S", "")
    cards = {
        "before": getattr(backend, "card_before_load", None) or card_state(),
        "after": card_state(),
        "sampler": {
            "mechanism": "nvidia-smi query at run start and end (this process)",
            "external_log": os.environ.get("LFM3_CARD_SAMPLER_LOG") or None,
            "external_interval_s": int(interval) if interval.isdigit() else None,
        },
    }
    agg = aggregate(rows, set_info, backend.describe(), max_tokens, cards)
    return rows, agg


# ===========================================================================
# rate probe
# ===========================================================================


def run_probe(items: list[dict], backend, max_tokens: int, out_path: str,
              batch_size: int = 1) -> dict:
    """Measure generation rate with the card state beside it.

    tok/s is reported two ways because they answer different questions: decode tok/s
    (generated tokens / decode seconds) is the arm's steady-state rate, and wall tok/s
    (generated / whole request) includes prefill and is what a 1,041-item run would
    actually cost. Thinking tokens are included in both, because thinking is always on.

    With `batch_size > 1` the batch has ONE prefill and ONE decode loop, so timings are
    accumulated per BATCH and tokens per item; summing the per-row wall_ms would count
    the same batch time once per row.
    """
    rows = []
    total_gen = total_think = total_ans = 0
    total_ttft = total_decode = total_wall = 0.0
    bs = max(1, batch_size)
    total = len(items)
    # Peak VRAM is what decides the batch width on the rent box; measuring it here means
    # the decision is a reading, not an argument.
    if hasattr(backend, "torch") and backend.torch.cuda.is_available():
        backend.torch.cuda.reset_peak_memory_stats()
    for start in range(0, total, bs):
        chunk = items[start:start + bs]
        results = backend.generate_batch([it["prompt"] for it in chunk], max_tokens)
        total_ttft += results[0].ttft_ms or 0.0
        total_decode += results[0].decode_ms or 0.0
        total_wall += results[0].wall_ms or 0.0
        for offset, (item, res) in enumerate(zip(chunk, results), 1):
            k = start + offset
            think_part, ans_part, split_how = thinking_parts(
                res.text or "", res.think_opened_in_prompt
            )
            think_t = 0 if think_part is None else (backend.count_tokens(think_part) or 0)
            ans_t = 0 if ans_part is None else (backend.count_tokens(ans_part) or 0)
            gen_t = res.generated_tokens or 0
            total_gen += gen_t
            total_think += think_t
            total_ans += ans_t
            row = {
                "id": item.get("id"), "task": item.get("task"),
                "finish_reason": res.finish_reason or "",
                "generated_tokens": gen_t,
                "thinking_tokens": think_t, "answer_tokens": ans_t,
                "thinking_split": split_how,
                "prompt_tokens": res.prompt_tokens,
                "batch_size": getattr(res, "batch_size", 1),
                "ttft_ms": None if res.ttft_ms is None else round(res.ttft_ms, 1),
                "decode_ms": None if res.decode_ms is None else round(res.decode_ms, 1),
                "wall_ms": round(res.wall_ms, 1),
                "error": res.error,
            }
            rows.append(row)
            print(f"[probe {k}/{total}] {row['id']:40s} gen={gen_t} "
                  f"think={think_t} ans={ans_t} finish={row['finish_reason']} "
                  f"batch={row['batch_size']} ttft={row['ttft_ms']}ms "
                  f"decode={row['decode_ms']}ms wall={row['wall_ms']}ms", flush=True)
    decode_s = total_decode / 1000.0
    wall_s = total_wall / 1000.0
    result = {
        "n_items": total,
        "batch_size": bs,
        "max_tokens_in_force": max_tokens,
        "generated_tokens": total_gen,
        "thinking_tokens": total_think,
        "answer_tokens": total_ans,
        "thinking_share": (total_think / total_gen) if total_gen else None,
        "ttft_total_ms": round(total_ttft, 1),
        "decode_total_ms": round(total_decode, 1),
        "wall_total_ms": round(total_wall, 1),
        "decode_tokens_per_second": (total_gen / decode_s) if decode_s > 0 else None,
        "wall_tokens_per_second": (total_gen / wall_s) if wall_s > 0 else None,
        "peak_vram_mib": (round(backend.torch.cuda.max_memory_allocated() / 2**20, 1)
                          if hasattr(backend, "torch") and backend.torch.cuda.is_available() else None),
        "card_before": getattr(backend, "card_before_load", None) or card_state(),
        "card_after": card_state(),
        "backend": backend.describe(),
        "rows": rows,
    }
    print("\nPROBE RESULT")
    print(f"  items={result['n_items']} batch_size={bs} max_tokens_in_force={max_tokens} "
          f"generated={total_gen} (thinking {total_think} / answer {total_ans}, "
          f"thinking share {result['thinking_share']:.3f})")
    print(f"  ttft_total={result['ttft_total_ms']} ms  decode_total={result['decode_total_ms']} ms")
    print(f"  decode tok/s = {result['decode_tokens_per_second']}")
    print(f"  wall   tok/s = {result['wall_tokens_per_second']} (includes prefill)")
    print(f"  peak VRAM   = {result['peak_vram_mib']} MiB at batch {bs}")
    cb, ca = result["card_before"], result["card_after"]
    print(f"  card before: clocks {cb.get('clocks.current.sm')}/{cb.get('clocks.max.sm')} MHz  "
          f"power {cb.get('power.draw')}  temp {cb.get('temperature.gpu')}  "
          f"mem.used {cb.get('memory.used')}")
    print(f"  card after : clocks {ca.get('clocks.current.sm')}/{ca.get('clocks.max.sm')} MHz  "
          f"power {ca.get('power.draw')}  temp {ca.get('temperature.gpu')}  "
          f"mem.used {ca.get('memory.used')}")
    if out_path:
        with open(out_path, "w") as fh:
            json.dump(result, fh, indent=1)
        print(f"  wrote {out_path}")
    return result


def run_equivalence(items: list[dict], backend, max_tokens: int, adapter_fields: dict,
                    batch_size: int, out_path: str = "") -> int:
    """Run the same items alone and batched, then require identical verdicts.

    This is the condition that licenses any speed claim: a batched item must produce the
    same answer_tokens / thinking_tokens / finish_reason / score as the item run alone.
    Exit 0 only when every compared field matches on every item.
    """
    prompts = [it["prompt"] for it in items]
    cards = {"before_single": card_state()}
    singles = [backend.generate(p, max_tokens, trace=True) for p in prompts]
    cards["after_single"] = card_state()
    rows_s = [score_result(it, r, backend, max_tokens, adapter_fields,
                           getattr(r, "batch_size", 1))
              for it, r in zip(items, singles)]
    # Run at the width the eval will USE, in the same chunks the runner uses: a
    # batch-4 agreement says nothing about batch 8, and the eval's own layout is what
    # the control has to reproduce.
    width = max(1, batch_size)
    batched = []
    batch_decode = 0.0
    for start in range(0, len(prompts), width):
        got = backend.generate_batch(prompts[start:start + width], max_tokens, trace=True)
        batched.extend(got)
        if got:
            batch_decode += (got[0].decode_ms or 0.0) / 1000.0
    cards["after_batch"] = card_state()
    rows_b = [score_result(it, r, backend, max_tokens, adapter_fields,
                           getattr(r, "batch_size", 1))
              for it, r in zip(items, batched)]
    # Rate for each half, same items and same budget: single sums per-item decode time;
    # the batch has ONE decode loop, so its own time is the batch's.
    gen_s = sum(r.generated_tokens or 0 for r in singles)
    gen_b = sum(r.generated_tokens or 0 for r in batched)
    dec_s = sum((r.decode_ms or 0.0) for r in singles) / 1000.0
    dec_b = batch_decode
    rate_s = (gen_s / dec_s) if dec_s > 0 else None
    rate_b = (gen_b / dec_b) if dec_b > 0 else None
    cmp = compare_equivalence(rows_s, rows_b)
    # Token streams are the MECHANISM behind the verdicts; a verdict can agree while the
    # streams differ, so both are reported. Where they diverge, the top-1/top-2 margin at
    # the choosing step separates a floating-point reduction-order flip from a real bug.
    streams = []
    for a_row, a_res, b_res in zip(rows_s, singles, batched):
        entry = {"id": a_row["id"], "measured": bool(
            getattr(a_res, "token_ids", None) is not None
            and getattr(b_res, "token_ids", None) is not None)}
        if entry["measured"]:
            div = first_divergence(a_res.token_ids, b_res.token_ids)
            if div:
                i = div["index"]
                ta = a_res.trace[i] if a_res.trace and i < len(a_res.trace) else None
                tb = b_res.trace[i] if b_res.trace and i < len(b_res.trace) else None
                am = ta["margin"] if ta else None
                bm = tb["margin"] if tb else None
                div["single_margin"] = am
                div["batched_margin"] = bm
                div["single_ulps"] = margin_ulps(ta.get("top1"), am) if ta else None
                div["batched_ulps"] = margin_ulps(tb.get("top1"), bm) if tb else None
                ulps = [u for u in (div["single_ulps"], div["batched_ulps"]) if u is not None]
                ref = None
                if ta and (not ulps or div["single_ulps"] == min(ulps)):
                    ref = ta.get("top1")
                elif tb:
                    ref = tb.get("top1")
                div["classification"] = classify_divergence(
                    min([m for m in (am, bm) if m is not None], default=None), ref)
                # A rank SWAP (single's top-1 is the batch's top-2 and vice versa) is
                # arithmetic by construction; a jump to an unrelated token is structural
                # even at a large margin. One field, two findings.
                div["rank_swap"] = is_rank_swap(ta, tb) if (ta and tb) else None
            entry["identical"] = div is None
            entry["divergence"] = div
        streams.append(entry)
    measured = [s for s in streams if s["measured"]]
    stream_agree = sum(1 for s in measured if s.get("identical"))
    print(f"EQUIVALENCE: {len(items)} items, single (batch 1) vs batch {width}")
    for a, b in zip(rows_s, rows_b):
        same = all(a.get(f) == b.get(f) for f in EQUIV_FIELDS)
        print(f"  {'same' if same else 'DIFF'} {a['id']:42s} "
              f"single(ans={a['answer_tokens']},think={a['thinking_tokens']},"
              f"finish={a['finish_reason']},score={a['score']})  "
              f"batch(ans={b['answer_tokens']},think={b['thinking_tokens']},"
              f"finish={b['finish_reason']},score={b['score']})")
    print(f"  fields compared: {', '.join(EQUIV_FIELDS)}")
    print(f"  verdict {'PASS' if cmp['passed'] else 'FAIL'}: {cmp['n']} item(s), "
          f"{len(cmp['mismatches'])} mismatch(es)")
    for m in cmp["mismatches"]:
        print(f"    {m['id']} {m['field']}: single={m['single']!r} batched={m['batched']!r}")
    # THE INVARIANT, asserted: a verdict mismatch must sit inside a stream divergence.
    # A mismatch on an IDENTICAL stream means the scoring is nondeterministic given the
    # text — a worse defect than batching, and one that must never pass silently.
    subset = verdict_subset_violations(rows_s, rows_b, streams)
    n_verdict_items = len({m["id"] for m in cmp["mismatches"]}) if cmp["mismatches"] else 0
    print(f"  invariant: verdict-mismatch items {n_verdict_items}; every one inside a "
          f"divergent stream: {'YES' if not subset['violations'] else 'NO'}")
    if subset["violations"]:
        print("  ERROR: verdict differs on an IDENTICAL token stream — the scoring is not a "
              "function of the text alone (a different defect than batching):")
        for v in subset["violations"]:
            print(f"    {v['id']}: fields {v['fields']}")
    if subset["unchecked"]:
        print(f"  NOT CHECKED: {len(subset['unchecked'])} verdict mismatch(es) without a "
              f"measured stream (no token ids from this backend)")
    if measured:
        print(f"  token streams: {stream_agree}/{len(measured)} identical at batch {width}")
        for s in measured:
            if not s.get("identical"):
                d = s["divergence"]
                print(f"    {s['id']}: first differing token {d['index']} "
                      f"(single={d['single_id']} batch={d['batched_id']}) "
                      f"margins single={d.get('single_margin')} batch={d.get('batched_margin')} "
                      f"ulps single={d.get('single_ulps')} batch={d.get('batched_ulps')} "
                      f"rank_swap={d.get('rank_swap')} -> {d['classification']}")
    else:
        print("  token streams: NOT MEASURED (backend returns no token ids)")
    print(f"  rate single (batch 1): {rate_s:.2f} tok/s "
          f"({gen_s} tokens / {dec_s:.1f} s decode)" if rate_s else "  rate single: n/a")
    print(f"  rate batch {width}: {rate_b:.2f} tok/s "
          f"({gen_b} tokens / {dec_b:.1f} s decode)" if rate_b else f"  rate batch: n/a")
    if rate_s and rate_b:
        print(f"  speedup: {rate_b / rate_s:.2f}x")
    for key in ("before_single", "after_single", "after_batch"):
        c = cards[key]
        print(f"  card {key:13s}: clocks {c.get('clocks.current.sm')}/{c.get('clocks.max.sm')} MHz  "
              f"power {c.get('power.draw')}  temp {c.get('temperature.gpu')}  "
              f"mem.used {c.get('memory.used')}")
    if out_path:
        with open(out_path, "w") as fh:
            json.dump({"equivalence": cmp, "single": rows_s, "batched": rows_b,
                       "token_streams": streams,
                       "token_stream_agreement": [stream_agree, len(measured)],
                       "rate_single_toks": rate_s, "rate_batched_toks": rate_b,
                       "speedup": (rate_b / rate_s) if rate_s and rate_b else None,
                       "generated_tokens": {"single": gen_s, "batched": gen_b},
                       "decode_seconds": {"single": dec_s, "batched": dec_b},
                       "cards": cards}, fh, indent=1)
        print(f"  wrote {out_path}")
    return 0 if (cmp["passed"] and not subset["violations"]) else 1


# ===========================================================================
# CLI
# ===========================================================================


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=("http", "hf"), default="http")
    ap.add_argument("--set", default=SET_DEFAULT)
    ap.add_argument("--task", default="", choices=("", "math500", "ifeval"))
    ap.add_argument("--limit", type=int, default=0, help="0 = whole set; the full run is "
                    "undecided compute, so a smoke slice should say --limit")
    ap.add_argument("--only", default="", help="substring filter on item id")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="output budget; LFM3 buffers inspection: keep it generous (>=2048) or "
                         "the whole budget goes into the think block and content is empty")
    ap.add_argument("--out", default="", help="per-item JSONL path")
    ap.add_argument("--aggregate", default="", help="aggregate JSON path")
    # http
    ap.add_argument("--port", type=int, default=30001)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--api", default="chat")
    # hf
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--adapter", default="", help="arms schema-2 adapters.pt (base + adapter)")
    ap.add_argument("--arm", default="", help="override the arm recorded in the bundle")
    ap.add_argument("--tokenizer", default=MODEL_DEFAULT,
                    help="read-only tokenizer for the HTTP back end's thinking/answer split")
    # probe
    ap.add_argument("--probe", type=int, default=0,
                    help="rate-probe N items instead of scoring")
    ap.add_argument("--probe-json", default="", help="write the probe result here")
    # batching + equivalence
    ap.add_argument("--batch", type=int, default=1,
                    help="items generated per forward pass (batch 1 = one at a time). "
                         "Per-item stopping is preserved: a row that emits EOS is dropped "
                         "from the batch.")
    ap.add_argument("--equivalence", type=int, default=0,
                    help="run N items alone and batched, compare answer/thinking tokens, "
                         "finish_reason and score; exits non-zero on any difference")
    ap.add_argument("--equivalence-json", default="", help="write the equivalence result here")
    args = ap.parse_args(argv)

    if not os.path.exists(args.set):
        raise SystemExit(f"eval set not found: {args.set}")
    items = load_items(args.set, task=args.task,
                       limit=args.limit or args.probe or args.equivalence, only=args.only)
    # PER-ITEM RESUME. A multi-day local run must survive a crash, a reboot or a human kill, so
    # items already recorded in --out are skipped rather than recomputed. run_scoring writes and
    # flushes one row per item, so --out is always a valid PREFIX - but only a row carrying a
    # finish_reason counts as done, because a torn final line is not a verdict and must be redone.
    if args.out and not args.probe and not args.equivalence and os.path.exists(args.out):
        done = set()
        with open(args.out) as _fh:
            for _line in _fh:
                _line = _line.strip()
                if not _line:
                    continue
                try:
                    _r = json.loads(_line)
                except Exception:
                    continue
                if _r.get("id") and _r.get("finish_reason") is not None:
                    done.add(_r["id"])
        if done:
            _before = len(items)
            items = [it for it in items if it["id"] not in done]
            print(f"resume: {_before - len(items)} item(s) already recorded in {args.out}; "
                  f"{len(items)} remaining", flush=True)
    if not items:
        # Every selected item is already recorded. For a resumable run that is SUCCESS, not an
        # error - and it is said out loud so it can never be mistaken for an empty selection.
        if args.out and os.path.exists(args.out):
            print(f"nothing to do: every selected item is already in {args.out}", flush=True)
            return 0
        raise SystemExit("no items selected")
    set_info = {
        "path": os.path.abspath(args.set),
        "sha256": sha256_file(args.set),
        "n_items": len(load_items(args.set)),
        "selected": len(items),
        "task_filter": args.task or None,
    }

    if args.backend == "hf":
        backend = HFBackend(model_path=args.model, adapter=args.adapter, arm=args.arm)
    else:
        backend = HttpBackend(port=args.port, timeout=args.timeout,
                             tokenizer_path=args.tokenizer, api=args.api)
    print(f"backend: {json.dumps(backend.describe(), default=str)[:600]}", flush=True)

    try:
        if args.equivalence:
            adapter_fields = (backend.adapter_fields()
                              if hasattr(backend, "adapter_fields") else {})
            return run_equivalence(items, backend, args.max_tokens, adapter_fields,
                                   max(1, args.batch), args.equivalence_json)
        if args.probe:
            run_probe(items, backend, args.max_tokens, args.probe_json, args.batch)
            return 0
        if not args.out:
            raise SystemExit("--out is required to score (per-item JSONL is part of the record)")
        rows, agg = run_scoring(items, backend, args.max_tokens, args.out, set_info,
                                batch_size=args.batch)
        print_summary(agg)
        if args.aggregate:
            with open(args.aggregate, "w") as fh:
                json.dump(agg, fh, indent=1)
            print(f"wrote {args.aggregate}")
        return 0
    finally:
        closer = getattr(backend, "close", None)
        if callable(closer):
            closer()


if __name__ == "__main__":
    raise SystemExit(main())
