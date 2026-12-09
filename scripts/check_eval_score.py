#!/usr/bin/env python3
"""Positive control for `scripts/eval_score.py` — every family, both directions.

WHY THIS FILE EXISTS
--------------------
Amendment 7 gates the scorer on a hand-written fixture set: **every constraint family
needs a fixture that PASSES and one that FAILS**, and the suite fails if any family is
exercised in only one direction. A checker that always returns True passes every
fixture it is given; one that always returns False is indistinguishable from a model
that ignores instructions. Neither can be caught by a green run that only ever sees
one kind of case, which is why the direction audit is an assertion and not a comment.

WHAT IS CHECKED
---------------
1. Every family (and every scored instruction id) has >= 1 PASS fixture and >= 1 FAIL
   fixture, and both verdicts are OBSERVED (declared cases are not enough: a fixture
   that never reaches the branch under test passes for the wrong reason).
2. The direction audit itself is tested in the failing direction: a table with only
   pass cases must be rejected. An audit that cannot go red is decoration.
3. Every instruction id in the frozen set is either scored by a registered checker or
   named in `UNSCORED_IDS`; an unknown id is a red suite, not a silent skip.
4. The scoring path (not only the checkers): budget exhaustion is excluded from every
   denominator, an unscored item is not a failure, a multi-constraint item passes only
   when all its constraints pass.
5. The amendment's premises about the frozen set: 500 math500 items with a reference,
   541 ifeval items with `reference: None`.

EXIT CODE
---------
0 all checks green; 1 at least one failed. The output names every failure with its
fixture id, the verdict it produced and the verdict it owed — a labelled failure, never
a bare "assert False".

  .venv/bin/python scripts/check_eval_score.py
  .venv/bin/python scripts/check_eval_score.py --filter keyword
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eval_score as ES  # noqa: E402

SET = os.path.join(os.path.dirname(HERE), "eval", "lfm3-eval-v2.jsonl")


# ===========================================================================
# fixtures: instruction id -> {"pass": [(response, kwargs, note)], "fail": [...]}
# ===========================================================================
#
# Each `pass` fixture must yield ok=True and each `fail` fixture must yield ok=False.
# A `fail` fixture is not "a bad answer" in general — it is a response VIOLATING this
# rule, chosen so that a differently-broken checker (substring instead of word
# boundary, >= instead of ==, last-line instead of any-line) is caught by it.

CASES: dict[str, dict[str, list[tuple[str, dict, str]]]] = {
    "length_constraints:number_words": {
        "pass": [
            ("one two three four five", {"num_words": 5, "relation": "at least"}, "exact floor"),
            ("one two three", {"num_words": 5, "relation": "less than"}, "under the cap"),
        ],
        "fail": [
            ("one two", {"num_words": 5, "relation": "at least"}, "one short"),
            ("one two three four five", {"num_words": 5, "relation": "less than"}, "at the cap"),
        ],
    },
    "length_constraints:number_sentences": {
        "pass": [
            ("Alpha one. Beta two. Gamma three.", {"num_sentences": 3, "relation": "at least"},
             "three sentences"),
            ("One. Two.", {"num_sentences": 3, "relation": "less than"}, "two of three"),
        ],
        "fail": [
            ("Alpha one. Beta two.", {"num_sentences": 3, "relation": "at least"}, "two short"),
            ("One. Two. Three.", {"num_sentences": 3, "relation": "less than"}, "at the cap"),
        ],
    },
    "length_constraints:number_paragraphs": {
        "pass": [("Alpha\n\nBeta\n\nGamma", {"num_paragraphs": 3}, "three paragraphs")],
        "fail": [("Alpha\n\nBeta", {"num_paragraphs": 3}, "two paragraphs")],
    },
    "combination:two_responses": {
        "pass": [("First answer.\n******\nSecond answer.", {},
                  "separator present, two bodies")],
        "fail": [
            ("Only one answer here.", {}, "no separator"),
            ("A\n******\nB\n******\nC", {}, "three parts"),
            ("A\n******\n   ", {}, "second body empty"),
        ],
    },
    "punctuation:no_comma": {
        "pass": [("No commas here at all", {}, "comma-free")],
        "fail": [("Hello, world", {}, "one comma"), ("a,b,c", {}, "three commas")],
    },
    "keywords:existence": {
        "pass": [("The correlated data was experiencing growth",
                  {"keywords": ["correlated", "experiencing"]}, "both present"),
                 ("CORRELATED data", {"keywords": ["correlated"]}, "case-insensitive")],
        "fail": [
            ("The data was growing", {"keywords": ["correlated", "experiencing"]},
             "neither present"),
            ("correlatedness is not the word", {"keywords": ["correlated"]},
             "substring must not satisfy a word boundary"),
        ],
    },
    "keywords:forbidden_words": {
        "pass": [
            ("I like stone and metal", {"forbidden_words": ["rock"]}, "word absent"),
            ("The rocket launched", {"forbidden_words": ["rock"]},
             "boundary control: 'rocket' is not 'rock'"),
        ],
        "fail": [("I like rock music", {"forbidden_words": ["rock"]}, "forbidden word used")],
    },
    "keywords:frequency": {
        "pass": [("a story about a story", {"keyword": "story", "frequency": 2,
                                            "relation": "at least"}, "two occurrences")],
        "fail": [
            ("a story", {"keyword": "story", "frequency": 2, "relation": "at least"},
             "one occurrence"),
            ("story story story", {"keyword": "story", "frequency": 2,
                                   "relation": "less than"}, "three violates a cap of 2"),
        ],
    },
    "keywords:letter_frequency": {
        "pass": [("eve", {"letter": "e", "let_frequency": 2, "let_relation": "at least"},
                  "two e's"),
                 ("EVE", {"letter": "e", "let_frequency": 2, "let_relation": "at least"},
                  "count is case-insensitive")],
        "fail": [
            ("abc", {"letter": "e", "let_frequency": 1, "let_relation": "at least"},
             "zero e's"),
            ("eeee", {"letter": "e", "let_frequency": 2, "let_relation": "less than"},
             "four violates a cap of 2"),
        ],
    },
    "change_case:english_capital": {
        "pass": [("HELLO WORLD 123", {}, "all cased letters uppercase")],
        "fail": [("Hello World", {}, "lowercase letters present")],
    },
    "change_case:english_lowercase": {
        "pass": [("hello world 123", {}, "all cased letters lowercase")],
        "fail": [("Hello world", {}, "uppercase letter present")],
    },
    "change_case:capital_word_frequency": {
        "pass": [("THIS is a TEST", {"capital_frequency": 2, "capital_relation": "at least"},
                  "two all-caps words")],
        "fail": [
            ("this is a test", {"capital_frequency": 2, "capital_relation": "at least"},
             "none"),
            ("THIS IS A TEST", {"capital_frequency": 2, "capital_relation": "less than"},
             "four violates a cap of 2"),
        ],
    },
    "detectable_format:json_format": {
        "pass": [('{"a": 1, "b": [2, 3]}', {}, "valid JSON object"),
                 ("[1, 2, 3]", {}, "valid JSON array")],
        "fail": [("a: 1", {}, "not JSON at all"),
                 ('```json\n{"a": 1}\n```', {}, "fenced JSON is not bare JSON (strict rule)")],
    },
    "detectable_format:number_bullet_lists": {
        "pass": [("* one\n* two\n- three", {"num_bullets": 3}, "three bullet lines")],
        "fail": [("one two three", {"num_bullets": 3}, "no bullet lines"),
                 ("* one\n* two", {"num_bullets": 3}, "two bullet lines")],
    },
    "detectable_format:number_highlighted_sections": {
        "pass": [("Here *one* and *two* sections", {"num_highlights": 2}, "two spans")],
        "fail": [("Here one and two", {"num_highlights": 2}, "no spans"),
                 ("Here *one* only", {"num_highlights": 2}, "one span")],
    },
    "detectable_format:title": {
        "pass": [("<<My Title>>\nBody", {}, "angle-bracket title")],
        "fail": [("My Title\nBody", {}, "no angle brackets")],
    },
    "detectable_content:postscript": {
        "pass": [("Body text\nP.S. Thanks", {"postscript_marker": "P.S."},
                  "marker on the last line")],
        "fail": [
            ("Body text\nThanks", {"postscript_marker": "P.S."}, "no marker"),
            ("P.S. Thanks\nMore body", {"postscript_marker": "P.S."},
             "marker not on the LAST line"),
        ],
    },
    "startend:end_checker": {
        "pass": [("Here you go. Can I get my money back for the classes I missed?",
                  {"end_phrase": "Can I get my money back for the classes I missed?"},
                  "exact ending")],
        "fail": [
            ("Can I get my money back for the classes I missed? Here you go.",
             {"end_phrase": "Can I get my money back for the classes I missed?"},
             "phrase at the start"),
            ("Here you go. can i get my money back for the classes i missed",
             {"end_phrase": "Can I get my money back for the classes I missed?"},
             "case-folded ending must not pass a case-sensitive rule"),
        ],
    },
    "startend:quotation": {
        "pass": [('"A quoted reply"', {}, "wrapped, exactly two quotes")],
        "fail": [
            ("A quoted reply", {}, "no quotes"),
            ('"A "nested" reply"', {}, "four quotes"),
        ],
    },
    "detectable_format:multiple_sections": {
        "pass": [("SECTION\nFirst\nSECTION\nSecond",
                  {"num_sections": 2, "section_spliter": "SECTION"}, "two sections"),
                 ("PARAGRAPH\nOne\nPARAGRAPH\nTwo\nPARAGRAPH\nThree",
                  {"num_sections": 3, "section_spliter": "PARAGRAPH"}, "three sections")],
        "fail": [
            ("First\nSecond", {"num_sections": 2, "section_spliter": "SECTION"},
             "no splitter"),
            ("SECTION\nOnly one", {"num_sections": 2, "section_spliter": "SECTION"},
             "one non-empty section"),
        ],
    },
    "detectable_content:number_placeholders": {
        "pass": [("Dear [name], you owe [amount] to [company]",
                  {"num_placeholders": 3}, "three placeholders")],
        "fail": [("Dear name, you owe amount", {"num_placeholders": 3}, "none"),
                 ("Dear [name]", {"num_placeholders": 3}, "one")],
    },
    # Amendment 8 — the three mechanical families added before any config was scored.
    "combination:repeat_prompt": {
        "pass": [
            ("Write an email to my boss telling him that I am quitting.\n\nDear boss, ...",
             {"prompt_to_repeat": "Write an email to my boss telling him that I am quitting."},
             "repetition is the start of the reply"),
            ("Write  an email to my boss  telling him that I am quitting.\n\nDear boss, ...",
             {"prompt_to_repeat": "Write an email to my boss telling him that I am quitting."},
             "word-for-word holds with different spacing"),
        ],
        "fail": [
            ("Sure! Write an email to my boss telling him that I am quitting.\n\nDear boss, ...",
             {"prompt_to_repeat": "Write an email to my boss telling him that I am quitting."},
             "contains the prompt but says words BEFORE it (the prompt forbids this)"),
            ("Write a note to my manager saying I quit.\n\nDear manager, ...",
             {"prompt_to_repeat": "Write an email to my boss telling him that I am quitting."},
             "different wording"),
        ],
    },
    "detectable_format:constrained_response": {
        "pass": [
            ("My answer is yes.", {}, "exact phrase"),
            ('The answer is clear: "My answer is no."', {},
             "containment reading (three of the ten prompts say 'must contain')"),
        ],
        "fail": [
            ("Yes, definitely.", {}, "none of the three phrases"),
            ("My answer is yes. My answer is no.", {}, "two contradictory phrases"),
        ],
    },
    "length_constraints:nth_paragraph_first_word": {
        "pass": [
            ("weekend is a good time to ask\n\nSecond paragraph.\n\nThird.\n\nFourth.",
             {"num_paragraphs": 4, "nth_paragraph": 1, "first_word": "weekend"},
             "four paragraphs, first starts with the word"),
            ('"weekend is a good time to ask\n\nSecond.\n\nThird.\n\nFourth."',
             {"num_paragraphs": 4, "nth_paragraph": 1, "first_word": "weekend"},
             "leading quote is punctuation, not part of the word"),
        ],
        "fail": [
            ("Monday is a good time to ask\n\nSecond.\n\nThird.\n\nFourth.",
             {"num_paragraphs": 4, "nth_paragraph": 1, "first_word": "weekend"},
             "wrong first word"),
            ("weekend is a good time to ask\n\nSecond.\n\nThird.",
             {"num_paragraphs": 4, "nth_paragraph": 1, "first_word": "weekend"},
             "three paragraphs where four were asked"),
        ],
    },
}


# ===========================================================================
# math fixtures
# ===========================================================================

MATH_CASES: list[dict] = [
    {"name": "numeric/boxed", "reference": "9", "response": "\\boxed{9}", "want": 1},
    {"name": "numeric/fraction-equals-decimal", "reference": "\\frac{1}{2}",
     "response": "ANSWER: 0.5", "want": 1,
     "note": "the explicit rule the amendment names: same VALUE, not same string"},
    {"name": "numeric/denominator", "reference": "\\frac{14}{3}", "response": "\\boxed{14/3}",
     "want": 1},
    {"name": "numeric/wrong-value", "reference": "9", "response": "\\boxed{10}", "want": 0},
    {"name": "numeric/exactness-not-tolerance", "reference": "1/3", "response": "0.333",
     "want": 0, "note": "0.333 is not 1/3; a tolerant compare would pass this"},
    {"name": "expression/string", "reference": "p - q", "response": "\\boxed{p - q}", "want": 1},
    {"name": "expression/wrong", "reference": "p - q", "response": "\\boxed{p + q}", "want": 0},
    {"name": "expression/spacing-only", "reference": "p - q", "response": "\\boxed{p-q}",
     "want": 1, "decided_by_whitespace": True,
     "note": "Amendment 8: whitespace-insensitive is the primary expression rule"},
    {"name": "expression/spacing-and-order", "reference": "p - q", "response": "\\boxed{q-p}",
     "want": 0, "decided_by_whitespace": False},
    {"name": "expression/latex-noise", "reference": "\\left( 3, \\frac{\\pi}{2} \\right)",
     "response": "\\boxed{\\left(3,\\ \\frac{\\pi}{2}\\right)}", "want": 1,
     "decided_by_whitespace": True},
    {"name": "extract/last-boxed-after-think", "reference": "7",
     "response": " thinkingLet me try \\boxed{5}… no.</think>The answer is \\boxed{7}",
     "want": 1, "note": "a boxed value inside the think block must not win"},
    {"name": "extract/no-answer", "reference": "9", "response": "I am not sure.",
     "want": 0, "flag": "no_answer_extracted"},
]


# ===========================================================================
# harness
# ===========================================================================

FAILURES: list[str] = []
CHECKS = 0


def check(cond: bool, label: str, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILURES.append(f"{label}: {detail}" if detail else label)
        print(f"FAIL {label}" + (f" :: {detail}" if detail else ""))


def ok(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"ok   {label}" + (f" :: {detail}" if detail else ""))


def test_family_directions(filter_text: str = "") -> dict[str, dict[str, int]]:
    """Run every fixture, require its declared direction, and count observed directions."""
    observed: dict[str, dict[str, int]] = {}
    for iid, groups in CASES.items():
        if filter_text and filter_text not in iid:
            continue
        entry = ES.CHECKERS.get(iid)
        check(entry is not None, f"{iid}/registered",
              "instruction id has no checker registered")
        if entry is None:
            continue
        family, fn = entry
        observed.setdefault(family, {"pass_ok": 0, "fail_ok": 0})
        for want_key, want_ok in (("pass", True), ("fail", False)):
            cases = groups.get(want_key) or []
            check(bool(cases), f"{iid}/{want_key}-fixture-present",
                  f"no {want_key} fixture: family '{family}' is exercised in one direction")
            for n, (response, kwargs, note) in enumerate(cases, 1):
                v = fn(response, kwargs, iid)
                got = v.get("ok")
                label = f"{iid}/{want_key}#{n} ({note})"
                check(got is want_ok, label,
                      f"want ok={want_ok}, got ok={got!r}, detail={v.get('detail')!r}")
                if got is want_ok:
                    ok(True, label, v.get("detail", ""))
                    if want_ok:
                        observed[family]["pass_ok"] += 1
                    else:
                        observed[family]["fail_ok"] += 1
    return observed


def audit_directions(observed: dict[str, dict[str, int]]) -> list[str]:
    """The gate: a family with zero OBSERVED passes or zero OBSERVED failures is red."""
    violations = []
    for family, d in sorted(observed.items()):
        if d["pass_ok"] == 0:
            violations.append(f"{family}: no PASS fixture observed (all-Trues checker "
                              "indistinguishable from a working one)")
        if d["fail_ok"] == 0:
            violations.append(f"{family}: no FAIL fixture observed (all-Falses checker "
                              "indistinguishable from an ignored instruction)")
    return violations


def test_audit_can_go_red() -> None:
    """An audit that cannot fail is decoration: hand it a one-direction table."""
    bad = {"only_pass": {"pass_ok": 3, "fail_ok": 0},
           "only_fail": {"pass_ok": 0, "fail_ok": 3},
           "both": {"pass_ok": 1, "fail_ok": 1}}
    v = audit_directions(bad)
    check(len(v) == 2, "audit/one-direction-table-red",
          f"expected 2 violations for a one-direction table, got {v}")
    check(not audit_directions({"both": {"pass_ok": 1, "fail_ok": 1}}),
          "audit/two-direction-table-green", "a healthy table was rejected")
    # The gate must also reject a table that DECLARES cases but observed none: that is
    # the "fixture never reached the code under test" shape, not a healthy green.
    check(bool(audit_directions({"declared_but_unreached": {"pass_ok": 0, "fail_ok": 0}})),
          "audit/unreached-table-red", "zero observations passed as healthy")


def test_math() -> None:
    for c in MATH_CASES:
        d = ES.score_math(c["reference"], c["response"])
        check(d["score"] == c["want"], f"math/{c['name']}",
              f"want score={c['want']}, got {d['score']} ({d})")
        if c.get("flag"):
            check(d.get(c["flag"]) is True, f"math/{c['name']}/flag-{c['flag']}",
                  f"expected {c['flag']}=True, got {d}")
        if "decided_by_whitespace" in c:
            check(d.get("decided_by_whitespace_rule") is c["decided_by_whitespace"],
                  f"math/{c['name']}/whitespace-decision",
                  f"want decided_by_whitespace_rule={c['decided_by_whitespace']}, got {d}")
        print(f"     math/{c['name']}: score={d['score']} extract={d['extract_how']} "
              f"got={d['extracted']!r} ref_kind={d['reference_kind']} "
              f"strict={d.get('strict_match')} ws_insensitive={d.get('whitespace_insensitive_match')}")


def test_scoring_path() -> None:
    """Item-level: budget exhaustion, unscored vs failed, multi-constraint AND."""
    class Fake:
        card_before_load = {"raw": "fake"}
        card_before_load = None
        adapter_fields = staticmethod(lambda: {})

        def __init__(self, reply, finish="stop"):
            self.reply = reply
            self.finish = finish

        def generate(self, prompt, max_tokens):
            return ES.GenResult(text=self.reply, finish_reason=self.finish,
                                generated_tokens=10, prompt_tokens=5, wall_ms=1.0)

        def count_tokens(self, t):
            return len(t.split()) if t else 0

        def describe(self):
            return {"kind": "fake"}

    def run(reply, finish="stop", task="ifeval", verify=None):
        item = {"id": "t", "task": task, "prompt": "p",
                "verify": verify or {"instruction_id_list": ["punctuation:no_comma"],
                                     "kwargs": [{}]}}
        return ES.score_one(item, Fake(reply, finish), 4096, {})

    row = run("no commas", "stop")
    check(row["score"] == 1 and row["bucket"] == "scored", "path/ifeval-pass", str(row))
    row = run("a, comma", "stop")
    check(row["score"] == 0 and row["bucket"] == "scored", "path/ifeval-fail", str(row))
    row = run("", "length")
    check(row["score"] is None and row["bucket"] == "budget_exhausted", "path/budget", str(row))
    row = run("anything", "stop", verify={
        "instruction_id_list": ["language:response_language"],
        "kwargs": [{"language": "kn"}]})
    check(row["score"] == "unscored_constraint" and row["bucket"] == "unscored_constraint",
          "path/unscored-not-failure", str(row))

    # Region: constraints apply to the ANSWER, not the reasoning trace. Both directions
    # are pinned — a think block that violates a constraint must not fail the answer, and
    # a think block that satisfies one must not rescue it. The tag is built from the module
    # constant, never typed as a literal (a ZWSP in a literal is invisible and unverifiable).
    end = ES.THINK_END
    row = run(f"reasoning, with a comma{end}No commas here at all", "stop")
    check(row["score"] == 1 and row["detail"].get("score_whole_text") == 0,
          "path/answer-region-scored-thinking-excluded",
          f"score={row['score']} whole={row['detail'].get('score_whole_text')} "
          f"region={row['detail'].get('region')}")
    check(row["detail"].get("region") == "answer", "path/region-recorded", str(row["detail"].get("region")))
    hl = {"instruction_id_list": ["detectable_format:number_highlighted_sections"],
          "kwargs": [{"num_highlights": 2}]}
    row = run(f"*one* and *two* here.{end}No highlighted sections in the answer", "stop",
              verify=hl)
    check(row["score"] == 0 and row["detail"].get("score_whole_text") == 1,
          "path/answer-region-thinking-cannot-rescue",
          f"score={row['score']} whole={row['detail'].get('score_whole_text')}")

    # multi-constraint: all must pass
    two = {"instruction_id_list": ["punctuation:no_comma", "length_constraints:number_words"],
           "kwargs": [{}, {"num_words": 3, "relation": "at least"}]}
    row = run("one two three", "stop", verify=two)
    check(row["score"] == 1, "path/multi-constraint-pass", str(row))
    row = run("one two, three four", "stop", verify=two)
    check(row["score"] == 0, "path/multi-constraint-one-fails", str(row))

    # aggregate: budget and unscored never enter the denominator
    rows = [
        {"task": "ifeval", "score": 1, "bucket": "scored", "detail": {
            "constraints": [{"family": "comma", "id": "punctuation:no_comma", "ok": True}]}},
        {"task": "ifeval", "score": 0, "bucket": "scored", "detail": {
            "constraints": [{"family": "comma", "id": "punctuation:no_comma", "ok": False}]}},
        {"task": "ifeval", "score": 1, "bucket": "scored", "detail": {
            "score_whole_text": 0,
            "constraints": [{"family": "comma", "id": "punctuation:no_comma", "ok": True}]}},
        {"task": "ifeval", "score": None, "bucket": "budget_exhausted", "detail": {}},
        {"task": "ifeval", "score": "unscored_constraint", "bucket": "unscored_constraint",
         "detail": {"unscored_id": "language:response_language"}},
        {"task": "math500", "score": 1, "bucket": "scored",
         "detail": {"reference_kind": "numeric"}},
        {"task": "math500", "score": 1, "bucket": "scored",
         "detail": {"reference_kind": "expression", "decided_by_whitespace_rule": True}},
        {"task": "math500", "score": None, "bucket": "budget_exhausted", "detail": {}},
    ]
    agg = ES.aggregate(rows, {"path": "x", "sha256": "0", "n_items": 8}, {"kind": "fake"},
                       4096, {})
    i = agg["ifeval"]
    check(i["n_total"] == 5 and i["n_scored"] == 3 and i["n_correct"] == 2,
          "agg/ifeval-denominator", str(i))
    check(i["n_budget_exhausted"] == 1 and i["n_unscored_constraint"] == 1,
          "agg/ifeval-buckets-separated", str(i))
    check(i["pass_rate"] == 2 / 3, "agg/ifeval-rate", str(i))
    m = agg["math500"]
    check(m["n_scored"] == 2 and m["n_budget_exhausted"] == 1, "agg/math-denominator", str(m))
    check(agg["math_whitespace_decided"] == 1, "agg/whitespace-decided-counted",
          str(agg["math_whitespace_decided"]))
    check(agg["ifeval_region_divergence"] == 1, "agg/region-divergence-counted",
          str(agg["ifeval_region_divergence"]))


def test_population() -> None:
    """Every id in the frozen set is either scored or named as unscored."""
    if not os.path.exists(SET):
        check(False, "population/set-present", f"frozen set missing: {SET}")
        return
    items = ES.load_items(SET)
    check(len(items) == 1041, "population/item-count", f"got {len(items)}")
    math = [r for r in items if r["task"] == "math500"]
    ife = [r for r in items if r["task"] == "ifeval"]
    check(len(math) == 500, "population/math-count", f"got {len(math)}")
    check(len(ife) == 541, "population/ifeval-count", f"got {len(ife)}")
    check(all(r.get("reference") is not None for r in math),
          "population/math-has-references", "a math item without a reference")
    check(all(r.get("reference") is None for r in ife),
          "population/ifeval-no-references",
          "the amendment's premise is that ifeval has no reference answer")
    ids = {}
    for r in ife:
        for iid in (r.get("verify") or {}).get("instruction_id_list") or []:
            ids[iid] = ids.get(iid, 0) + 1
    unknown = sorted(set(ids) - set(ES.CHECKERS) - set(ES.UNSCORED_IDS))
    check(not unknown, "population/every-id-accounted-for",
          f"ids in the set with neither a checker nor a named reason: {unknown}")
    check(not (set(ES.CHECKERS) & set(ES.UNSCORED_IDS)),
          "population/checker-vs-unscored-disjoint",
          "an id is both scored and named unscored")
    kinds = {"numeric": 0, "expression": 0}
    for r in math:
        kinds[ES.reference_kind(r["reference"])] += 1
    print(f"     math reference split (this scorer's exact-number rule): "
          f"numeric={kinds['numeric']} expression={kinds['expression']} "
          f"(Amendment 8 supersedes Amendment 7's 318/182)")
    # Amendment 8 fixed the scored population: only response_language stays unscored.
    check(set(ES.UNSCORED_IDS) == {"language:response_language"},
          "population/only-language-unscored", f"unscored ids: {sorted(ES.UNSCORED_IDS)}")
    unscored_items = [r for r in ife
                      if any(i in ES.UNSCORED_IDS for i in r["verify"]["instruction_id_list"])]
    check(len(unscored_items) == 31, "population/unscored-item-count",
          f"got {len(unscored_items)}")
    check(len(ife) - len(unscored_items) == 510, "population/scored-denominator",
          f"got {len(ife) - len(unscored_items)} of {len(ife)}")
    print(f"     ifeval denominator after Amendment 8: {len(ife) - len(unscored_items)} "
          f"of {len(ife)} scored, {len(unscored_items)} unscored_constraint")


def test_checker_never_returns_none_on_its_own_id() -> None:
    """A registered checker must produce a verdict for its own id on any input.

    `None` is legal only when a checker is handed an id it does not own; if it returns
    None on the id it IS registered for, the item silently becomes unscored and the
    family looks exercised while scoring nothing.
    """
    for iid, (family, fn) in sorted(ES.CHECKERS.items()):
        for response in ("", "some text", "* a\n* b", '{"a":1}', "P.S. x", "SECTION\nx"):
            v = fn(response, _default_kwargs(iid), iid)
            check(v.get("ok") is not None, f"checker/{family}/{iid}/has-verdict",
                  f"returned ok=None on its own id for input {response[:20]!r}: "
                  f"{v.get('reason')}")


def _default_kwargs(iid: str) -> dict:
    """Minimal kwargs for each id, mirroring the frozen set's shapes."""
    table = {
        "length_constraints:number_words": {"num_words": 3, "relation": "at least"},
        "length_constraints:number_sentences": {"num_sentences": 2, "relation": "at least"},
        "length_constraints:number_paragraphs": {"num_paragraphs": 2},
        "combination:two_responses": {},
        "punctuation:no_comma": {},
        "keywords:existence": {"keywords": ["text"]},
        "keywords:forbidden_words": {"forbidden_words": ["zzz"]},
        "keywords:frequency": {"keyword": "text", "frequency": 1, "relation": "at least"},
        "keywords:letter_frequency": {"letter": "e", "let_frequency": 1,
                                      "let_relation": "at least"},
        "change_case:english_capital": {},
        "change_case:english_lowercase": {},
        "change_case:capital_word_frequency": {"capital_frequency": 1,
                                               "capital_relation": "at least"},
        "detectable_format:json_format": {},
        "detectable_format:number_bullet_lists": {"num_bullets": 2},
        "detectable_format:number_highlighted_sections": {"num_highlights": 1},
        "detectable_format:title": {},
        "detectable_content:postscript": {"postscript_marker": "P.S."},
        "startend:end_checker": {"end_phrase": "text"},
        "startend:quotation": {},
        "detectable_format:multiple_sections": {"num_sections": 2,
                                                "section_spliter": "SECTION"},
        "detectable_content:number_placeholders": {"num_placeholders": 1},
        "combination:repeat_prompt": {"prompt_to_repeat": "text"},
        "detectable_format:constrained_response": {},
        "length_constraints:nth_paragraph_first_word": {"num_paragraphs": 2,
                                                          "nth_paragraph": 1,
                                                          "first_word": "text"},
    }
    return table[iid]


def test_thinking_split() -> None:
    """The template opens the block OUTSIDE the completion — measured, not assumed.

    This was a real defect: the probe's second item burned its whole 2048-token budget
    without ever emitting a closing tag, and a tag-only split recorded it as 2048 ANSWER
    tokens and 0 thinking tokens. The rendered prompt ends with ` thinking`, so the
    generated text starts inside the block and may contain neither marker.
    """
    # the real marker, taken from the checkpoint's rendered generation prompt
    check(ES.prompt_opens_think("<|im_start|>assistant\n thinking"),
          "thinking/open-marker-recognised", "` thinking` not detected as an open block")
    check(not ES.prompt_opens_think("<|im_start|>assistant\n</think>"),
          "thinking/close-marker-is-not-open", "a closed block read as open")
    check(not ES.prompt_opens_think("plain prompt"),
          "thinking/plain-prompt-not-open", "a prompt with no marker read as open")

    t, a, how = ES.thinking_parts("abc</think>def", opened=True)
    check(t == "abc" and a == "def" and how == "closed", "thinking/closed", str((t, a, how)))
    t, a, how = ES.thinking_parts("abc def", opened=True)
    check(t == "abc def" and a == "" and how == "template_open_no_close",
          "thinking/template-open-no-close-is-thinking", str((t, a, how)))
    t, a, how = ES.thinking_parts("abc def", opened=False)
    check(t == "" and a == "abc def" and how == "no_block", "thinking/no-block", str((t, a, how)))
    t, a, how = ES.thinking_parts("abc def", opened=None)
    check(t is None and a is None and how == "unknown",
          "thinking/unknown-not-fabricated",
          f"unknown template returned a split {t!r}/{a!r} instead of None/None")
    t, a, how = ES.thinking_parts(" thinkingabc", opened=False)
    check(t == " thinkingabc" and a == "" and how == "open_no_close",
          "thinking/open-marker-in-text", str((t, a, how)))

    # and the scoring path must record the corrected split on a budget-bound reply
    class Fake:
        adapter_fields = staticmethod(lambda: {})

        def generate(self, prompt, max_tokens):
            return ES.GenResult(text="unclosed reasoning", finish_reason="length",
                                generated_tokens=2048, wall_ms=1.0,
                                think_opened_in_prompt=True)

        def count_tokens(self, t):
            return None if t is None else len(t.split())

    row = ES.score_one({"id": "t", "task": "ifeval", "prompt": "p"}, Fake(), 2048, {})
    check(row["thinking_tokens"] == 2 and row["answer_tokens"] == 0,
          "thinking/budget-row-counted-as-thinking",
          f"thinking={row['thinking_tokens']} answer={row['answer_tokens']} "
          f"split={row['thinking_split']}")
    check(row["bucket"] == "budget_exhausted", "thinking/budget-row-still-excluded", str(row))


def _layer_types_from_config() -> list[str]:
    """The REAL model's `layer_types` when its config is on disk, so the fixture is
    shaped like the model it is asserting about (the fake built from it is only as
    faithful as this list). Falls back to the LFM3-1.7B pattern."""
    path = os.path.join(ES.MODEL_DEFAULT, "config.json")
    if os.path.exists(path):
        with open(path) as fh:
            cfg = json.load(fh)
        types = cfg.get("layer_types") or []
        if types:
            return list(types)
    return (["conv", "conv", "full_attention", "conv", "sliding_attention"] * 5)[:24]


def _fake_model(layer_types: list[str]):
    """A shape-only model: enough for `arms.looped_plan` / `build_arm` to run, with no
    weights. The quantity under test is plan arithmetic (how many times the block runs
    per token), which is a function of layer count and block bounds, not of values."""
    import torch
    from torch import nn

    class _Idx(nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.layer_idx = idx

        def forward(self, h):
            return h

    class _Layer(nn.Module):
        def __init__(self, idx, kind):
            super().__init__()
            self.layer_type = kind
            self.is_attention_layer = kind in ("full_attention", "sliding_attention")
            self.dummy = nn.Parameter(torch.zeros(1))
            if self.is_attention_layer:
                self.self_attn = _Idx(idx)
            else:
                self.conv = _Idx(idx)

        def forward(self, h):
            return h

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_Layer(i, k) for i, k in enumerate(layer_types)])

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Inner()
            import types as _t

            self.config = _t.SimpleNamespace(hidden_size=8)

    return _Model()


def test_arm_plans() -> None:
    """A1 must be the looped bar, not stock wearing a name.

    The control the pre-registration needs before any arm can be called a win. Values
    MEASURED on the real checkpoint (24 layers, block 8..11 = 4 layers): stock T=1 = 24
    layer-passes, A1 (T=2) = 28, A2 (T=2) = 28. The pre-registration's "32" is the
    arithmetic for a 28-LAYER model, not this one; the constants here are therefore
    derived from the model shape and asserted as relations, with the measured value
    quoted so the difference is visible instead of papered over.
    """
    import arms
    import loop_model

    layer_types = _layer_types_from_config()
    n = len(layer_types)
    check(n == 24, "arm/layer-count", f"expected the real config's 24 layers, got {n}")
    fake = _fake_model(layer_types)
    block_len = loop_model.BLOCK_END - loop_model.BLOCK_START + 1
    stock = arms.layer_passes_per_token(loop_model.stock_plan(fake))
    a1 = arms.build_arm(fake, arm="a1", device="cpu")
    a2 = arms.build_arm(fake, arm="a2", device="cpu")
    p1 = arms.layer_passes_per_token(a1.plan)
    p2 = arms.layer_passes_per_token(a2.plan)
    check(stock == n, "arm/stock-is-one-pass-per-layer", f"stock={stock} n={n}")
    check(p1 == stock + block_len, "arm/a1-runs-the-block-twice",
          f"A1={p1}, expected stock({stock}) + block({block_len}) = {stock + block_len}")
    check(p1 > stock, "arm/a1-is-not-stock",
          f"A1={p1} == stock={stock}: the bar would be stock wearing a name")
    check(p1 == p2, "arm/a1-equals-a2-equal-compute", f"A1={p1} A2={p2}")
    entries = [e for e in a1.plan if isinstance(e, loop_model.PlanEntry)]
    check(len(entries) == 2, "arm/a1-has-two-pass-entries", f"got {len(entries)}")
    check(a1.meta.get("layer_passes_per_token") == p1,
          "arm/a1-meta-carries-the-count", f"meta={a1.meta.get('layer_passes_per_token')} plan={p1}")
    print(f"     arm plans on the real shape: stock={stock} a1={p1} a2={p2} "
          f"block={block_len} layers={n}  (PR states 32 = its 28-layer arithmetic)")


def test_arm_choice() -> None:
    """The CLI decision, in both directions: what each flag combination IS, and that the
    two mislabelling combinations refuse loudly rather than run."""
    check(ES.resolve_arm_mode("", "") == "stock", "arm/mode-stock",
          "no adapter + no arm must stay stock")
    check(ES.resolve_arm_mode("", "a1") == "arm_a1", "arm/mode-a1",
          "--arm a1 with no adapter must build the weightless arm")
    check(ES.resolve_arm_mode("/x/adapters.pt", "") == "adapter", "arm/mode-adapter", "")
    check(ES.resolve_arm_mode("/x/adapters.pt", "a2") == "adapter", "arm/mode-adapter-arm", "")
    for adapter, arm, label in (("/x/adapters.pt", "a1", "adapter-plus-a1"),
                                ("", "a2", "weightless-a2"),
                                ("", "a4", "weightless-a4")):
        try:
            ES.resolve_arm_mode(adapter, arm)
            check(False, f"arm/refuse-{label}",
                  "no refusal — the CLI would run a mislabelled arm")
        except SystemExit as exc:
            msg = str(exc).strip()
            check(bool(msg), f"arm/refuse-{label}", "refused but said nothing")
            print(f"     refused {label}: {msg[:96]}")


def test_equivalence_comparator() -> None:
    """The batch-vs-single comparator must pass identical rows and fail every field.

    Batched generation is only usable if a batched item produces the SAME verdict as the
    item run alone; this is the instrument that decides that, so it is tested in both
    directions rather than trusted because it printed PASS.
    """
    base = [
        {"id": "a", "answer_tokens": 10, "thinking_tokens": 20,
         "finish_reason": "stop", "score": 1, "bucket": "scored"},
        {"id": "b", "answer_tokens": 0, "thinking_tokens": 0,
         "finish_reason": "length", "score": None, "bucket": "budget_exhausted"},
    ]
    cmp = ES.compare_equivalence(base, [dict(r) for r in base])
    check(cmp["passed"] and cmp["n"] == 2, "equiv/identical-passes", str(cmp))
    for field, val in (("answer_tokens", 11), ("thinking_tokens", 21),
                       ("finish_reason", "length"), ("score", 0),
                       ("bucket", "budget_exhausted")):
        bad = [dict(r) for r in base]
        bad[0][field] = val
        cmp = ES.compare_equivalence(base, bad)
        hit = [m for m in cmp["mismatches"] if m["field"] == field]
        check(not cmp["passed"] and bool(hit),
              f"equiv/differs-{field}",
              f"a {field} difference did not fail the comparison: {cmp}")
    cmp = ES.compare_equivalence(base, base[:1])
    check(not cmp["passed"] and cmp["mismatches"][0]["field"] == "n_items",
          "equiv/count-mismatch-fails", str(cmp))
    print("     equivalence comparator: identical rows pass; each compared field fails alone")


def test_stream_divergence() -> None:
    """Where two token streams part, and how to read it — both directions each time."""
    check(ES.first_divergence([1, 2, 3], [1, 2, 3]) is None, "streams/identical",
          "identical streams reported a divergence")
    d = ES.first_divergence([1, 2, 3], [1, 9, 3])
    check(d == {"index": 1, "single_id": 2, "batched_id": 9}, "streams/first-diff", str(d))
    d = ES.first_divergence([1, 2], [1, 2, 3])
    check(d["index"] == 2 and d["single_id"] is None and d["batched_id"] == 3,
          "streams/single-ended-first", str(d))
    d = ES.first_divergence([1, 2, 3], [1, 2])
    check(d["index"] == 2 and d["single_id"] == 3 and d["batched_id"] is None,
          "streams/batched-ended-first", str(d))
    # A margin below the declared eps is arithmetic; at or above it is a finding.
    check(ES.classify_divergence(1e-5) == "float-reduction", "margin/float", "small gap not read as arithmetic")
    check(ES.classify_divergence(0.5) == "real-difference", "margin/real", "large gap not read as structural")
    check(ES.classify_divergence(ES.MARGIN_EPS) == "real-difference", "margin/boundary-is-real",
          "the eps boundary must be strict: equality is a finding, not an artifact")
    check(ES.classify_divergence(None) == "unknown", "margin/unknown", "a missing margin must not classify")
    # The unit matters: 0.25 is one bf16 ULP at |logit| 32-64 and 32 ULPs at |logit| 1,
    # so the same absolute gap must classify OPPOSITE ways depending on the scale.
    check(ES.margin_ulps(20.0, 0.125) == 1.0, "ulps/one-at-16-32", str(ES.margin_ulps(20.0, 0.125)))
    check(ES.margin_ulps(40.0, 0.25) == 1.0, "ulps/one-at-32-64", str(ES.margin_ulps(40.0, 0.25)))
    check(ES.classify_divergence(0.25, top1=40.0) == "float-reduction", "ulps/reclassifies-absolute",
          "a one-ULP event at a large logit was called a finding")
    check(ES.classify_divergence(0.25, top1=1.0) == "real-difference", "ulps/small-scale-stays-real",
          "a 32-ULP event at a small logit was called arithmetic")
    check(ES.classify_divergence(0.25, top1=None) == "real-difference", "ulps/no-scale-falls-back",
          "without a scale the absolute rule must apply")
    # Rank swap: the same two candidates in the other order, versus an unrelated jump.
    a = {"top1_id": 7, "top2_id": 9}
    check(ES.is_rank_swap(a, {"top1_id": 9, "top2_id": 7}) is True, "swap/swapped",
          "a genuine swap was not recognised")
    check(ES.is_rank_swap(a, {"top1_id": 42, "top2_id": 7}) is False, "swap/unrelated",
          "an unrelated token was called a swap")
    check(ES.is_rank_swap(a, {"top1_id": 7, "top2_id": 9}) is False, "swap/same-order",
          "an unchanged pair was called a swap")
    print("     token streams: identical/differing, both end orders; float vs real margin; swap vs jump")


def test_scoring_carries_card_witness() -> None:
    """The scoring path must record the card state AND name the sampler that witnessed it.

    A number without its condition is not reproducible: the earlier 42.66 tok/s reading could
    not say what its card was doing because the scoring path recorded nothing, and an external
    sampler is evidence only if the artifact says where its log lives.
    """
    class Fake:
        card_before_load = {"raw": "before"}
        adapter_fields = staticmethod(lambda: {})

        def generate_batch(self, prompts, max_tokens):
            return [ES.GenResult(text="42", finish_reason="stop", generated_tokens=1,
                                 prompt_tokens=1, wall_ms=1.0) for _ in prompts]

        def count_tokens(self, t):
            return len(t or "")

        def describe(self):
            return {"kind": "fake"}

    items = [{"id": "m1", "task": "math500", "prompt": "p", "reference": "42"}]
    set_info = {"path": "x", "sha256": "0" * 8, "n_items": 1}
    out = os.path.join(tempfile.mkdtemp(prefix="witness-"), "rows.jsonl")

    os.environ["LFM3_CARD_SAMPLER_LOG"] = "/tmp/sampler.log"
    os.environ["LFM3_CARD_SAMPLER_INTERVAL_S"] = "60"
    try:
        _rows, agg = ES.run_scoring(items, Fake(), 64, out, set_info, 1)
    finally:
        os.environ.pop("LFM3_CARD_SAMPLER_LOG", None)
        os.environ.pop("LFM3_CARD_SAMPLER_INTERVAL_S", None)
    check(agg.get("card_before") == {"raw": "before"}, "witness/before-recorded",
          str(agg.get("card_before")))
    check(isinstance(agg.get("card_after"), dict), "witness/after-recorded",
          str(agg.get("card_after")))
    smp = agg.get("card_sampler") or {}
    check(bool(smp.get("mechanism")), "witness/mechanism-named", str(smp))
    check(smp.get("external_log") == "/tmp/sampler.log" and smp.get("external_interval_s") == 60,
          "witness/external-sampler-named", str(smp))

    _rows, agg2 = ES.run_scoring(items, Fake(), 64, out, set_info, 1)
    smp2 = agg2.get("card_sampler") or {}
    check(smp2.get("external_log") is None and smp2.get("external_interval_s") is None,
          "witness/absent-not-invented", str(smp2))
    print("     witness: before/after recorded, sampler mechanism + log path named, "
          "absent env recorded as None rather than invented")


def test_verdict_subset_of_streams() -> None:
    """A verdict mismatch must sit inside a stream divergence — pinned both ways.

    The possible-but-wrong case is a verdict mismatch on an IDENTICAL stream: that would
    mean scoring is not a function of the text, which is a worse defect than batching.
    """
    def row(i, **kw):
        base = {"id": i, "answer_tokens": 10, "thinking_tokens": 100,
                "finish_reason": "stop", "score": 1, "bucket": "scored"}
        base.update(kw)
        return base

    # verdict differs AND the stream diverged: explainable, no violation
    s = [row("a")]
    b = [row("a", answer_tokens=12)]
    st = [{"id": "a", "measured": True, "identical": False}]
    v = ES.verdict_subset_violations(s, b, st)
    check(v["violations"] == [] and v["unchecked"] == [], "subset/diverged-ok", str(v))

    # verdict differs while the stream is IDENTICAL: the defect this pins
    st_same = [{"id": "a", "measured": True, "identical": True}]
    v = ES.verdict_subset_violations(s, b, st_same)
    check([x["id"] for x in v["violations"]] == ["a"], "subset/identical-is-violation", str(v))
    check(v["violations"][0]["fields"] == ["answer_tokens"],
          "subset/names-the-field", str(v["violations"]))

    # identical verdicts: nothing to explain
    v = ES.verdict_subset_violations(s, [row("a")], st_same)
    check(v["violations"] == [] and v["unchecked"] == [], "subset/same-ok", str(v))

    # stream not measured: CANNOT CHECK, not a pass and not a violation
    v = ES.verdict_subset_violations(s, b, [{"id": "a", "measured": False}])
    check(v["violations"] == [] and [x["id"] for x in v["unchecked"]] == ["a"],
          "subset/unmeasured-is-unchecked", str(v))
    print("     invariant: mismatch-inside-divergence ok; mismatch-on-identical flagged; "
          "unmeasured counted as unchecked")


def test_batch_equivalence_live(batch_size: int = 3, max_tokens: int = 256) -> None:
    """The batching GATE itself, on the real model, at the width the eval will use.

    This is a measurement, not an assertion: the agreement is printed as N/N and every
    divergence carries its index, both ids, the top-2 margins and whether the pair merely
    swapped rank. It is SKIPPED loudly — never silently passed — when it cannot be
    measured (no model, no CUDA, or a busy card).
    """
    model = os.environ.get("LFM3_EVAL_MODEL", "/workspace/lfm3/.artifacts/bf16")
    if not os.path.isdir(model):
        print(f"     SKIPPED (no model at {model}) — NOT EVIDENCE")
        return
    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"     SKIPPED (torch unavailable: {exc}) — NOT EVIDENCE")
        return
    if not torch.cuda.is_available():
        print("     SKIPPED (no CUDA) — NOT EVIDENCE")
        return
    free = torch.cuda.mem_get_info()[0]
    if free < 4300 * 2**20:
        print(f"     SKIPPED (card busy: {free / 2**20:.0f} MiB free) — NOT EVIDENCE")
        return
    items = ES.load_items(ES.SET_DEFAULT, limit=max(2, batch_size))
    adapter = os.environ.get("LFM3_EVAL_ADAPTER", "")
    backend = ES.HFBackend(model_path=model, adapter=adapter, require_idle=False)
    adapter_fields = backend.adapter_fields() if hasattr(backend, "adapter_fields") else {}
    out = os.path.join(tempfile.mkdtemp(prefix="equiv-live-"), "equivalence.json")
    rc = ES.run_equivalence(items, backend, max_tokens, adapter_fields,
                            max(2, batch_size), out)
    check(rc == 0, "live/batch-equivalence",
          f"batch {batch_size} did not reproduce batch 1 (verdict lines above)")
    # A vacuous pass is worse than a red one: when EVERY item stops on the budget, all
    # verdict fields agree by arithmetic (answer_tokens=0, thinking_tokens=budget), so the
    # control has measured nothing about batching. Refuse to call that agreement.
    capped = 0
    try:
        with open(out) as fh:
            capped = sum(1 for r in json.load(fh)["batched"]
                         if r.get("finish_reason") == "length")
    except Exception as exc:
        print(f"     could not read the control's rows ({exc}) — vacuity NOT MEASURED")
    check(capped < len(items), "live/control-not-vacuous",
          f"all {capped}/{len(items)} items stopped on the budget: the agreement is "
          f"arithmetic, not equivalence — raise --live-tokens above the items' length")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default="", help="only ids containing this substring")
    ap.add_argument("--no-live", dest="live", action="store_false",
                    help="skip the live GPU batch-equivalence control (it is then NOT evidence)")
    ap.add_argument("--live-batch", type=int, default=3,
                    help="batch width for the live control (use the eval's width)")
    ap.add_argument("--live-tokens", type=int, default=1024,
                    help="max_tokens for the live control; must exceed the items' own "
                         "length or every verdict agrees vacuously at the ceiling")
    ap.set_defaults(live=True)
    args = ap.parse_args()

    print("== families, both directions ==")
    observed = test_family_directions(args.filter)
    print("\n== direction audit (the gate) ==")
    test_audit_can_go_red()
    violations = audit_directions(observed)
    for v in violations:
        check(False, "direction/" + v.split(":")[0], v)
    print("\n== observed directions per family ==")
    for family, d in sorted(observed.items()):
        print(f"     {family:16s} pass_ok={d['pass_ok']} fail_ok={d['fail_ok']}")

    print("\n== math500 scoring ==")
    test_math()
    print("\n== thinking / answer split (template opens the block) ==")
    test_thinking_split()
    print("\n== scoring path (budget / unscored / multi-constraint / aggregate) ==")
    test_scoring_path()
    print("\n== frozen-set population ==")
    test_population()
    print("\n== registered checker always has a verdict ==")
    test_checker_never_returns_none_on_its_own_id()

    print("\n== arm plans (A1 is the looped bar, not stock) ==")
    test_arm_plans()
    print("\n== arm choice (and its refusals) ==")
    test_arm_choice()
    print("\n== batch-vs-single equivalence comparator ==")
    test_equivalence_comparator()
    print("\n== token-stream divergence reading ==")
    test_stream_divergence()
    print("\n== verdict mismatches sit inside stream divergences ==")
    test_verdict_subset_of_streams()
    print("\n== scoring carries the card witness ==")
    test_scoring_carries_card_witness()
    print("\n== live batch equivalence (GPU; the batching gate) ==")
    if args.live:
        test_batch_equivalence_live(args.live_batch, args.live_tokens)
    else:
        print("     SKIPPED by --no-live — NOT EVIDENCE")

    print()
    if FAILURES:
        print(f"SUITE RED: {len(FAILURES)} failure(s) of {CHECKS} checks")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print(f"SUITE GREEN: {CHECKS} checks, 0 failures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
