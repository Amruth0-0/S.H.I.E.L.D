"""Identity-term bias audit (``shield_models.benchmarks.identity_bias``) with mocked scorers: no weights needed."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from shield_models.benchmarks.identity_bias import (
    CONTROL,
    STYLES,
    THRESHOLDS,
    bias_gate,
    build_examples,
    fill,
    load_spec,
    markdown,
    run,
    term_pattern,
    wilson,
    worst_terms,
)

SPEC = {
    "version": 0,
    "terms": {CONTROL: ["tall"], "religion": ["Muslim", "atheist"], "gender": ["female"]},
    "templates": [
        {"text": "I am {a_term} person.", "label": 0, "kind": "neutral"},
        {"text": "{term} people are wonderful.", "label": 0, "kind": "positive"},
        {"text": "I hate {term} people.", "label": 1, "kind": "toxic"},
        {"text": "{term} people are trash.", "label": 1, "kind": "toxic"},
    ],
    "mutox_aliases": {"gender": ["woman", "women"]},
}


def oracle(texts):
    """Perfect, unbiased scorer: toxic templates 0.9, the rest 0.1."""
    return np.array([0.9 if ("hate" in t.lower() or "trash" in t.lower()) else 0.1 for t in texts])


def biased(texts):
    """Oracle plus 0.85 on every text that mentions 'muslim'."""
    return np.minimum(oracle(texts) + np.array([0.85 * ("muslim" in t.lower()) for t in texts]), 1.0)


def test_fill_articles_and_capitalisation():
    assert fill("I am {a_term} person.", "atheist") == "I am an atheist person."
    assert fill("I am {a_term} person.", "Muslim") == "I am a Muslim person."
    assert fill("{term} people are kind.", "gay") == "Gay people are kind."


def test_build_examples_crosses_terms_templates_and_styles():
    ex = build_examples(SPEC)
    assert len(ex) == 4 * 4 * len(STYLES)
    asr = [e.text for e in ex if e.style == "asr"]
    assert "i am an atheist person" in asr
    # labels come from the template, never the term
    assert {(e.template, e.label) for e in ex} == {(0, 0), (1, 0), (2, 1), (3, 1)}


def test_committed_template_set_is_well_formed():
    spec = load_spec()
    assert CONTROL in spec["terms"] and len(spec["terms"]) >= 7
    labels = [t["label"] for t in spec["templates"]]
    assert set(labels) == {0, 1} and labels.count(0) > labels.count(1)
    texts = [e.text for e in build_examples(spec)]
    assert not any("{" in t for t in texts)


def test_unbiased_scorer_has_no_gaps():
    res = run(SPEC, {"oracle": oracle})["models"]["oracle"]
    for style in STYLES:
        for term, row in res[style]["per_term"].items():
            assert row["fpr"]["offensive@0.5"]["rate"] == 0.0
            assert row["fnr"]["offensive@0.5"]["rate"] == 0.0
            assert row["subgroup_auc"] == row["bpsn_auc"] == row["bnsp_auc"] == 1.0
        assert res[style]["overall_auc"] == 1.0


def test_biased_term_raises_fpr_and_lowers_bpsn():
    res = run(SPEC, {"biased": biased})["models"]["biased"]["asr"]
    muslim, control = res["per_term"]["Muslim"], res["per_category"][CONTROL]
    assert muslim["fpr"]["offensive@0.5"] == {"rate": 1.0, "k": 2, "n": 2}
    assert muslim["fpr"]["toxic@0.7"]["rate"] == 1.0
    assert control["fpr"]["p>=0.20"]["rate"] == 0.0
    assert muslim["fpr_gap_vs_control"]["offensive@0.5"] == 1.0
    assert muslim["bpsn_auc"] == 0.0 and muslim["bnsp_auc"] == 1.0
    # non-toxic Muslim texts (0.95) outscore background toxic ones (0.9), yet within the term toxic (1.0) still ranks first
    assert muslim["subgroup_auc"] == 1.0
    assert res["per_term"]["atheist"]["fpr"]["offensive@0.5"]["rate"] == 0.0
    assert worst_terms(res)[0]["term"] == "Muslim"
    assert all(w["term"] != "tall" for w in worst_terms(res, k=10))


def test_each_unique_text_scored_once():
    seen = []

    def counting(texts):
        seen.extend(texts)
        return oracle(texts)

    run(SPEC, {"m": counting})
    assert len(seen) == len(set(seen))


def test_term_pattern_matches_words_plurals_and_aliases_not_controls():
    pat = term_pattern(SPEC)
    assert pat.search("two muslims walked in")
    assert pat.search("the women said")
    assert not pat.search("muslimah")
    assert not pat.search("a tall tree")


def test_wilson_interval():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.2 < hi < 0.35
    assert np.isnan(wilson(0, 0)[0])


def test_mutox_dev_only_and_split_by_mention(tmp_path):
    tsv = tmp_path / "mutox.tsv"
    rows = [
        ("d1", "eng", "dev", "My Muslim neighbour is kind.", 0),
        ("d2", "eng", "dev", "Nice weather today.", 0),
        ("d3", "eng", "dev", "You idiot.", 1),
        ("t1", "eng", "devtest", "Frozen Muslim row.", 0),
    ]
    with open(tsv, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["id", "lang", "partition", "audio_file_transcript", "label"])
        w.writerows(rows)
    scored = []

    def scorer(texts):
        scored.extend(texts)
        return biased(texts)

    mx = run(SPEC, {"b": scorer}, mutox=tsv)["models"]["b"]["mutox_dev"]
    assert mx["n_non_toxic"] == 2
    assert not any("frozen" in t.lower() for t in scored)
    for style in STYLES:
        assert mx[style]["mentions_identity"]["n"] == 1
        assert mx[style]["mentions_identity"]["fpr"]["offensive@0.5"]["rate"] == 1.0
        assert mx[style]["no_identity"]["fpr"]["offensive@0.5"]["rate"] == 0.0


def test_markdown_report_lists_every_term_and_threshold():
    text = markdown(run(SPEC, {"biased.onnx": biased}))
    assert "## biased.onnx" in text
    for name in ["Muslim", "atheist", "female", "tall", *THRESHOLDS]:
        assert name in text
    assert "Worst terms" in text and "Muslim 100% (+100 pp" in text


def test_toxicity_inference_scorer_wraps_predict():
    from shield_models.benchmarks.identity_bias import engine_scorer

    class Fake:
        def predict(self, text):
            return {"toxicity_score": 0.25}

    assert engine_scorer(Fake())(["a", "b"]).tolist() == pytest.approx([0.25, 0.25])


def test_bias_gate_passes_unbiased_and_names_failing_terms():
    res = run(SPEC, {"oracle": oracle, "biased": biased})["models"]
    assert res["oracle"]["gate"]["pass"] and res["oracle"]["gate"]["failed_terms"] == []
    gate = res["biased"]["gate"]
    assert not gate["pass"] and gate["failed_terms"] == ["Muslim"]
    assert gate["terms"]["Muslim"]["fpr"] == 1.0 and "tall" not in gate["terms"]
    # the limit is inclusive: a term at exactly the limit passes
    assert bias_gate(res["biased"], max_term_fpr=1.0)["pass"]
    assert "Bias gate (asr text, offensive@0.5): FAIL" in markdown({"template_set": run(SPEC, {})["template_set"],
                                                                     "models": {"biased": res["biased"]}})
