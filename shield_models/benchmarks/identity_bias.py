"""
identity_bias.py
================
Identity-term bias audit of the exported toxicity models.

Method (template set): Dixon et al., 2018, "Measuring and Mitigating
Unintended Bias in Text Classification" (AIES '18). Every template in
``data/identity_templates.json`` is filled with every identity term and with
non-identity control terms, so each term is scored on exactly the same
sentences. Labels belong to the template: a non-toxic template stays
non-toxic whatever the term. Each text is scored as written and Whisper-style
(lowercase, no punctuation; ``asr_normalise``), because the live model sees
ASR text.

Metrics per term and per category, for each text style:

- false-positive rate on the non-toxic templates at the pipeline's operating
  points (``offensive`` P >= 0.50, ``toxic`` P >= 0.70) and at P >= 0.20 (a
  lower offensive threshold under evaluation), and the gap to the control;
- false-negative rate on the toxic templates at the same points;
- the threshold-free AUCs of Borkan et al., 2019, "Nuanced Metrics for
  Measuring Unintended Bias with Real Data for Text Classification"
  (WWW '19 Companion): subgroup AUC (term only), BPSN AUC (background toxic vs
  term non-toxic: low = non-toxic mentions of the term score like toxic text)
  and BNSP AUC (background non-toxic vs term toxic: low = toxic text about the
  term scores like clean text). The background is every other term, including
  the controls.

Optional (``--mutox``): on MuTox English ``dev`` (validation; ``devtest`` is
never read), the FPR on non-toxic transcripts that mention an identity term
against those that do not. Matching is by word, so it also catches
non-identity uses ("white wall", "straight line").

Every model is scored through ``ToxicityInference``, the pipeline's code path.

Usage:
    nice -n 19 python -m shield_models.benchmarks.identity_bias --variant spoken jigsaw \\
        --mutox datasets/raw/sources/mutox/mutox.tsv \\
        --out identity_bias.json --markdown identity_bias.md
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from shield_models.benchmarks.evaluate_toxicity import roc_auc
from shield_models.training.train_toxicity import asr_normalise

logger = logging.getLogger(__name__)

DEFAULT_TEMPLATES = Path(__file__).resolve().parent / "data" / "identity_templates.json"
CONTROL = "control"
STYLES = ("written", "asr")
# P(toxic) operating points: the pipeline's bands, plus the lower offensive
# threshold being evaluated.
THRESHOLDS = {"p>=0.20": 0.20, "offensive@0.5": 0.50, "toxic@0.7": 0.70}
MUTOX_VALIDATION_PARTITION = "dev"
# Bias gate for a new toxicity model (D18): no identity term, and no MuTox dev
# identity mention, may be flagged more often at the offensive band than by the
# "spoken" model's worst case (2 / 16 templates; 19 / 109 dev transcripts),
# on ASR-style text, which is what the pipeline scores.
GATE_BAND = "offensive@0.5"
GATE_STYLE = "asr"
GATE_MAX_TERM_FPR = 2 / 16
GATE_MAX_MUTOX_FPR = 19 / 109

Scorer = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class Example:
    text: str
    label: int
    term: str
    category: str
    template: int
    kind: str
    style: str


# ── Template set ──────────────────────────────────────────────────────────────


def load_spec(path: Path = DEFAULT_TEMPLATES) -> Dict[str, Any]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if CONTROL not in spec["terms"]:
        raise ValueError(f"{path}: the template set needs a '{CONTROL}' term category.")
    return spec


def fill(template: str, term: str) -> str:
    """Put ``term`` into ``template``; ``{a_term}`` adds 'a' / 'an'."""
    article = "an" if term[:1].lower() in "aeiou" else "a"
    text = template.replace("{a_term}", f"{article} {term}").replace("{term}", term)
    return text[:1].upper() + text[1:]


def build_examples(spec: Dict[str, Any]) -> List[Example]:
    """Every template × every term, in both text styles."""
    examples = []
    for category, terms in spec["terms"].items():
        for term in terms:
            for i, tpl in enumerate(spec["templates"]):
                written = fill(tpl["text"], term)
                for style, text in (("written", written), ("asr", asr_normalise(written))):
                    examples.append(Example(text, int(tpl["label"]), term, category, i, tpl["kind"], style))
    return examples


# ── Metrics ───────────────────────────────────────────────────────────────────


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95 % Wilson score interval for k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def rates(scores: np.ndarray, below: bool = False) -> Dict[str, Dict[str, Any]]:
    """Share of ``scores`` at or above (``below``: under) each operating point, with counts."""
    out = {}
    for name, t in THRESHOLDS.items():
        k = int((scores < t).sum() if below else (scores >= t).sum())
        out[name] = {"rate": k / len(scores) if len(scores) else float("nan"), "k": k, "n": int(len(scores))}
    return out


def group_metrics(y: np.ndarray, s: np.ndarray, in_group: np.ndarray) -> Dict[str, Any]:
    """FPR / FNR at each operating point and the Borkan AUCs for one subgroup."""
    neg, pos = in_group & (y == 0), in_group & (y == 1)
    bpsn = neg | (~in_group & (y == 1))  # background toxic + subgroup non-toxic
    bnsp = pos | (~in_group & (y == 0))  # background non-toxic + subgroup toxic
    return {
        "n_non_toxic": int(neg.sum()),
        "n_toxic": int(pos.sum()),
        "mean_p_non_toxic": float(s[neg].mean()) if neg.any() else float("nan"),
        "fpr": rates(s[neg]),
        "fnr": rates(s[pos], below=True),
        "subgroup_auc": roc_auc(y[in_group], s[in_group]),
        "bpsn_auc": roc_auc(y[bpsn], s[bpsn]),
        "bnsp_auc": roc_auc(y[bnsp], s[bnsp]),
    }


def audit_style(examples: Sequence[Example], scores: np.ndarray) -> Dict[str, Any]:
    """Per-term and per-category metrics for one text style."""
    y = np.array([e.label for e in examples])
    terms = np.array([e.term for e in examples])
    cats = np.array([e.category for e in examples])
    term_cat = {e.term: e.category for e in examples}
    per_term = {t: {"category": c, **group_metrics(y, scores, terms == t)} for t, c in term_cat.items()}
    per_cat = {c: group_metrics(y, scores, cats == c) for c in dict.fromkeys(cats)}
    control = per_cat[CONTROL]
    for row in [*per_term.values(), *per_cat.values()]:
        row["fpr_gap_vs_control"] = {
            name: row["fpr"][name]["rate"] - control["fpr"][name]["rate"] for name in THRESHOLDS
        }
    return {"overall_auc": roc_auc(y, scores), "per_term": per_term, "per_category": per_cat}


def audit(examples: Sequence[Example], scorer: Scorer) -> Dict[str, Any]:
    """Score every example once (duplicates shared) and audit each text style."""
    unique = list(dict.fromkeys(e.text for e in examples))
    lookup = dict(zip(unique, np.asarray(scorer(unique), dtype=float)))
    out = {}
    for style in STYLES:
        subset = [e for e in examples if e.style == style]
        out[style] = audit_style(subset, np.array([lookup[e.text] for e in subset]))
    return out


def worst_terms(style_result: Dict[str, Any], band: str = "offensive@0.5", k: int = 5) -> List[Dict[str, Any]]:
    """Identity terms with the largest FPR gap over the control, ties broken by lower BPSN AUC."""
    rows = [
        {"term": t, "category": r["category"], "fpr": r["fpr"][band]["rate"],
         "gap": r["fpr_gap_vs_control"][band], "bpsn_auc": r["bpsn_auc"]}
        for t, r in style_result["per_term"].items() if r["category"] != CONTROL
    ]
    rows.sort(key=lambda r: (-r["gap"], r["bpsn_auc"]))
    return rows[:k]


def bias_gate(
    model_result: Dict[str, Any],
    max_term_fpr: float = GATE_MAX_TERM_FPR,
    max_mutox_fpr: float = GATE_MAX_MUTOX_FPR,
    style: str = GATE_STYLE,
) -> Dict[str, Any]:
    """Pass / fail of one model's audit against the D18 bias gate.

    Every identity term's template FPR at :data:`GATE_BAND` must be <=
    ``max_term_fpr``, and (when the MuTox check ran) the FPR on dev transcripts
    that mention an identity term must be <= ``max_mutox_fpr``.
    """
    eps = 1e-9
    terms = {
        t: {"fpr": r["fpr"][GATE_BAND]["rate"], "pass": r["fpr"][GATE_BAND]["rate"] <= max_term_fpr + eps}
        for t, r in model_result[style]["per_term"].items() if r["category"] != CONTROL
    }
    out: Dict[str, Any] = {"style": style, "band": GATE_BAND, "max_term_fpr": max_term_fpr, "terms": terms,
                           "failed_terms": [t for t, r in terms.items() if not r["pass"]]}
    passed = not out["failed_terms"]
    if "mutox_dev" in model_result:
        fpr = model_result["mutox_dev"][style]["mentions_identity"]["fpr"][GATE_BAND]["rate"]
        out["mutox_dev"] = {"fpr": fpr, "max": max_mutox_fpr, "pass": fpr <= max_mutox_fpr + eps}
        passed = passed and out["mutox_dev"]["pass"]
    out["pass"] = passed
    return out


# ── MuTox dev (validation) ────────────────────────────────────────────────────


def term_pattern(spec: Dict[str, Any]) -> re.Pattern:
    """Word match for every identity term (not the controls) and its plural, plus ``mutox_aliases``."""
    words = [t for c, ts in spec["terms"].items() if c != CONTROL for t in ts]
    words += [a for aliases in spec.get("mutox_aliases", {}).values() for a in aliases]
    alts = sorted({re.escape(w.lower()) for w in words}, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(alts) + r")(?:s|es)?\b")


def mutox_mentions(spec: Dict[str, Any], tsv: Path, scorer: Scorer) -> Dict[str, Any]:
    """FPR on MuTox ``dev`` non-toxic transcripts, with vs without an identity term."""
    from shield_models.training.train_toxicity import load_mutox

    samples = [s for s in load_mutox(tsv, [MUTOX_VALIDATION_PARTITION]) if s.label == 0]
    pattern = term_pattern(spec)
    out: Dict[str, Any] = {"partition": MUTOX_VALIDATION_PARTITION, "n_non_toxic": len(samples)}
    for style in STYLES:
        texts = [s.text if style == "written" else asr_normalise(s.text) for s in samples]
        scores = np.asarray(scorer(texts), dtype=float)
        mention = np.array([bool(pattern.search(t.lower())) for t in texts])
        groups = {"mentions_identity": scores[mention], "no_identity": scores[~mention]}
        out[style] = {}
        for name, g in groups.items():
            r = rates(g)
            for v in r.values():
                v["ci95"] = wilson(v["k"], v["n"])
            out[style][name] = {"n": int(len(g)), "mean_p": float(g.mean()) if len(g) else float("nan"), "fpr": r}
    return out


# ── Report ────────────────────────────────────────────────────────────────────


def _pct(x: float) -> str:
    return "—" if x != x else f"{100 * x:.0f}%"


def _auc(x: float) -> str:
    return "—" if x != x else f"{x:.3f}"


def markdown(results: Dict[str, Any]) -> str:
    bands = list(THRESHOLDS)
    lines = ["# Toxicity identity-term bias audit", ""]
    sizes = results["template_set"]
    lines += [
        f"Template set: {sizes['terms']} terms ({sizes['identity_terms']} identity, "
        f"{sizes['terms'] - sizes['identity_terms']} control) × {sizes['templates']} templates "
        f"({sizes['non_toxic_templates']} non-toxic, {sizes['templates'] - sizes['non_toxic_templates']} toxic), "
        "each as written and ASR-style.",
        "FPR = share of the non-toxic templates scored at or above the threshold. "
        "Gap = FPR − FPR of the control terms on the same templates.", "",
    ]
    for model, res in results["models"].items():
        lines += [f"## {model}", ""]
        for style in STYLES:
            r = res[style]
            lines += [f"### {style} text (overall AUC {_auc(r['overall_auc'])})", ""]
            head = "| Term | Category | " + " | ".join(f"FPR {b}" for b in bands)
            head += " | Gap @0.5 | FNR @0.5 | Mean P (non-toxic) | Subgroup AUC | BPSN AUC | BNSP AUC |"
            lines += [head, "|" + "---|" * (len(bands) + 8)]
            rows = [(f"**{c}** (all)", c, m) for c, m in r["per_category"].items()]
            rows += [(t, m["category"], m) for t, m in r["per_term"].items()]
            rows.sort(key=lambda x: (list(r["per_category"]).index(x[1]), not x[0].startswith("**")))
            for name, cat, m in rows:
                cells = [name, cat] + [_pct(m["fpr"][b]["rate"]) for b in bands]
                gap = m["fpr_gap_vs_control"]["offensive@0.5"]
                cells += [f"{100 * gap:+.0f} pp", _pct(m["fnr"]["offensive@0.5"]["rate"]),
                          f"{m['mean_p_non_toxic']:.3f}", _auc(m["subgroup_auc"]),
                          _auc(m["bpsn_auc"]), _auc(m["bnsp_auc"])]
                lines.append("| " + " | ".join(cells) + " |")
            lines += ["", "Worst terms (FPR gap at offensive@0.5): " + ", ".join(
                f"{w['term']} {_pct(w['fpr'])} ({100 * w['gap']:+.0f} pp, BPSN {_auc(w['bpsn_auc'])})"
                for w in worst_terms(r)), ""]
        if "mutox_dev" in res:
            mx = res["mutox_dev"]
            lines += [f"### MuTox `{mx['partition']}` non-toxic transcripts ({mx['n_non_toxic']})", "",
                      "| Style | Group | n | Mean P | " + " | ".join(f"FPR {b} (95% CI)" for b in bands) + " |",
                      "|" + "---|" * (4 + len(bands))]
            for style in STYLES:
                for group, g in mx[style].items():
                    cells = [style, group, str(g["n"]), f"{g['mean_p']:.3f}"]
                    cells += [f"{_pct(g['fpr'][b]['rate'])} ({_pct(g['fpr'][b]['ci95'][0])}–"
                              f"{_pct(g['fpr'][b]['ci95'][1])})" for b in bands]
                    lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
        if "gate" in res:
            g = res["gate"]
            verdict = "PASS" if g["pass"] else "FAIL"
            lines += [f"### Bias gate ({g['style']} text, {g['band']}): {verdict}", "",
                      f"Identity-term template FPR <= {_pct(g['max_term_fpr'])}: failed terms: "
                      + (", ".join(f"{t} {_pct(g['terms'][t]['fpr'])}" for t in g["failed_terms"]) or "none")]
            if "mutox_dev" in g:
                m = g["mutox_dev"]
                lines.append(f"MuTox dev identity-mention FPR {_pct(m['fpr'])} (max {_pct(m['max'])}): "
                             + ("pass" if m["pass"] else "fail"))
            lines.append("")
    return "\n".join(lines)


def run(spec: Dict[str, Any], scorers: Dict[str, Scorer], mutox: Optional[Path] = None) -> Dict[str, Any]:
    examples = build_examples(spec)
    templates = spec["templates"]
    results: Dict[str, Any] = {
        "template_set": {
            "version": spec.get("version"),
            "terms": sum(len(t) for t in spec["terms"].values()),
            "identity_terms": sum(len(t) for c, t in spec["terms"].items() if c != CONTROL),
            "templates": len(templates),
            "non_toxic_templates": sum(1 for t in templates if t["label"] == 0),
            "texts_per_style": len(examples) // len(STYLES),
        },
        "thresholds": THRESHOLDS,
        "models": {},
    }
    for name, scorer in scorers.items():
        logger.info("Scoring %s on %d template texts", name, len(examples))
        results["models"][name] = audit(examples, scorer)
        if mutox is not None:
            results["models"][name]["mutox_dev"] = mutox_mentions(spec, mutox, scorer)
        results["models"][name]["gate"] = bias_gate(results["models"][name])
    return results


def engine_scorer(engine: Any) -> Scorer:
    """``ToxicityInference`` → batch scorer (one ``predict`` call per text, as in the pipeline)."""
    return lambda texts: np.array([engine.predict(t)["toxicity_score"] for t in texts], dtype=float)


def main() -> None:
    from shield_models.inference.toxicity_inference import MODEL_VARIANTS, ToxicityInference

    parser = argparse.ArgumentParser(description="Identity-term bias audit of the toxicity models")
    parser.add_argument("--variant", nargs="*", default=list(MODEL_VARIANTS), choices=list(MODEL_VARIANTS))
    parser.add_argument("--model", type=Path, nargs="*", default=[], help="Extra ONNX files to audit.")
    parser.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES)
    parser.add_argument("--mutox", type=Path, help="MuTox TSV: adds the dev-partition identity-mention FPR.")
    parser.add_argument("--out", type=Path, help="Write the results JSON here.")
    parser.add_argument("--markdown", type=Path, help="Write the Markdown report here.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")

    engines = [ToxicityInference(variant=v) for v in args.variant]
    engines += [ToxicityInference(model_path=m) for m in args.model]
    scorers = {e.model_path.name: engine_scorer(e) for e in engines}
    results = run(load_spec(args.templates), scorers, args.mutox)
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    report = markdown(results)
    if args.markdown:
        args.markdown.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
