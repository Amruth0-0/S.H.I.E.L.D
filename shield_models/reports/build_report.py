"""
build_report.py
===============
Assemble the Phase 2 toxicity report (``shield_models/reports/toxicity_phase2_report.md``)
from the JSON results the pipeline scripts write. Sections whose inputs do not exist yet say
so instead of guessing, so the report is always honest about what was measured.

Sections: corpus, model comparison, test metrics vs targets, Phase 1 vs rebuilt, calibration
and thresholds (β, θ), quantization, latency (component, end-to-end, profile), ASR domain
mismatch (synthetic + live, WER effect), live-style set results, bias/fairness caveats.

Usage:
    python -m shield_models.reports.build_report
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
EXPORTED = ROOT / "shield_models" / "exported" / "phase2"
LIVE_RESULTS = ROOT / "shield_models" / "live_eval" / "results"
CORPUS_STATS = ROOT / "datasets" / "processed" / "toxicity" / "corpus_stats.json"
REPORT_PATH = Path(__file__).resolve().parent / "toxicity_phase2_report.md"


def load(path: Path) -> Optional[Dict[str, Any]]:
    return json.loads(path.read_text()) if path.exists() else None


def pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}%"


def ms(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.1f} ms"


def table(header: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def missing(what: str, command: str) -> str:
    return f"_Not measured yet: {what}. Run `{command}`._"


def corpus_section() -> str:
    stats = load(CORPUS_STATS)
    if not stats:
        return missing("corpus statistics", "python -m shield_models.toxicity.build_corpus")
    rows = [[src, split, v["n"], v["toxic"], pct(v["toxic"] / v["n"])]
            for src, splits in stats["per_source"].items() for split, v in sorted(splits.items())]
    return (f"{stats['rows']} rows after cleaning and cross-source deduplication "
            f"({stats['rows_before_dedup']} before). Waseem & Hovy is excluded: it ships tweet IDs only.\n\n"
            + table(["source", "split", "rows", "toxic", "toxic share"], rows))


def comparison_section() -> str:
    cmp = load(EXPORTED / "toxicity_model_comparison.json")
    if not cmp:
        return missing("model comparison", "python -m shield_models.toxicity.compare_models --runs ...")
    rows = [[name, r["model"], f"{r['n_parameters'] / 1e6:.0f}M", f"{r['val_selection_score']:.4f}",
             f"{r['test_f1_macro']['clean']:.4f}", f"{r['test_f1_macro']['asr_noisy']:.4f}",
             f"{r['size_mb']['int8']:.0f} MB", ms(r["latency_single_snippet"]["int8"]["p95_ms"]),
             f"{r['train_seconds'] / 60:.0f} min"]
            for name, r in cmp["models"].items()]
    return (table(["run", "base model", "params", "val score", "test F1 clean", "test F1 ASR-noised",
                   "INT8 size", "INT8 p95", "train time"], rows)
            + f"\n\nSelection rule: {cmp['selection_rule']}. Recommended: **{cmp['recommended']}**. "
              "Test F1 here is at 0.5 before calibration; the deployed model's calibrated numbers follow.")


def test_section() -> str:
    ev = load(EXPORTED / "toxicity_evaluation.json")
    if not ev:
        return missing("deployed model evaluation", "python -m shield_models.toxicity.evaluate_toxicity --run-dir ...")
    clean, noisy = ev["test"]["clean"]["at_beta"], ev["test"]["asr_noisy"]["at_beta"]
    rows = [["Macro F1", "≥ 80.0%", pct(clean["f1_macro"]), pct(noisy["f1_macro"])],
            ["Accuracy", "≥ 90.0%", pct(clean["accuracy"]), pct(noisy["accuracy"])],
            ["Toxic recall", "", pct(clean["recall_toxic"]), pct(noisy["recall_toxic"])],
            ["False-positive rate", "", pct(clean["false_positive_rate"]), pct(noisy["false_positive_rate"])]]
    per_source = [[src, r["n"], pct(r["f1_macro"]), pct(r["accuracy"])]
                  for src, r in ev["test"]["clean"]["per_source_at_beta"].items()]
    (tn, fp), (fn, tp) = clean["confusion_matrix"]
    return (f"Deployed `{ev['deployed_file']}` ({ev['model']}), threshold β = {ev['calibration']['censor_threshold_beta']:.2f}, "
            f"{ev['test_set']['n']} test rows.\n\n"
            + table(["metric", "target", "clean test", "ASR-noised test"], rows)
            + f"\n\nConfusion matrix (clean test, rows = true non-toxic / toxic): [[{tn}, {fp}], [{fn}, {tp}]]\n\n"
            + table(["source", "rows", "macro F1", "accuracy"], per_source)
            + "\n\nAcceptance: " + ", ".join(f"{k} {'✅' if v else '❌'}" for k, v in ev["acceptance"].items()))


def phase1_section() -> str:
    dm = load(EXPORTED / "toxicity_domain_mismatch.json")
    note = ("Phase 1's reported 91.34% macro F1 / 96.88% accuracy were never measured: `train_toxicity.py` and "
            "`hyperparameter_search.py` only had mock modes that wrote those constants to JSON. The Phase 1 "
            "baseline below is the shipped Phase 1 runtime and INT8 model, run unchanged.\n\n")
    if not dm or "phase1" not in dm["systems"]:
        return note + missing("Phase 1 vs rebuilt", "python -m shield_models.toxicity.eval_domain_mismatch")
    rows = []
    for name, r in dm["systems"].items():
        s = r["synthetic"]
        rows.append([name, r["mode"], f"{r['threshold']:.2f}", pct(s["clean"]["f1_macro"]), pct(s["clean"]["accuracy"]),
                     pct(s["all_default"]["f1_macro"]), pct(s["all_default"]["f1_drop_vs_clean"])])
    return note + (f"Same {dm['n_synthetic']} test rows for both systems.\n\n"
                   + table(["system", "mode", "threshold", "macro F1 clean", "accuracy clean",
                            "macro F1 ASR-noised", "F1 drop"], rows))


def calibration_section() -> str:
    cal = load(EXPORTED / "toxicity_calibration.json")
    if not cal:
        return missing("calibration", "python -m shield_models.pipeline.calibrate_thresholds --run-dir ...")
    rows = [[v, f"{c['ece_none']:.4f}", f"{c['ece_temperature']:.4f}", f"{c['ece_platt']:.4f}"]
            for v, c in cal["calibration"].items()]
    sim = cal["decision_simulation_val_asr_noisy"]
    sim_rows = [[k.replace("emotion_", ""), pct(v["previous_theta"]["toxic_muted"]), pct(v["tuned_theta"]["toxic_muted"]),
                 pct(v["tuned_theta"]["clean_muted"])] for k, v in sim.items()]
    p = cal["deployed_calibration"]
    b = cal["beta_selection"]["report"]
    return (f"Fitted on {cal['n_val']} validation rows ({cal['tuned_on']}).\n\n"
            + table(["validation text", "ECE uncalibrated", "ECE temperature", "ECE Platt (deployed)"], rows)
            + f"\n\nDeployed calibration: P(toxic) = sigmoid({p['a']:.3f} · margin + {p['b']:.3f}). "
              f"Temperature-only T = {cal['temperature_only']:.3f} is reported for comparison; Platt also removes the "
              "prior shift from class-weighted training.\n\n"
            + f"**β (censor threshold) = {cal['censor_threshold_beta']:.2f}**: best macro F1 on ASR-noised validation with "
              f"FPR ≤ {pct(cal['beta_selection']['max_fpr'])} (F1 {pct(b['f1_macro'])}, FPR {pct(b['false_positive_rate'])}, "
              f"recall {pct(b['recall_toxic'])}). At the old default 0.60: F1 {pct(cal['beta_at_default_0_60']['f1_macro'])}, "
              f"FPR {pct(cal['beta_at_default_0_60']['false_positive_rate'])}.\n\n"
            + f"**θ (fusion threshold for toxic → mute) = {cal['fusion_toxic_threshold_theta']:.3f}** "
              f"(was {cal['theta_inputs']['previous_theta']}): w_e·SER trigger + w_t·β. Share of validation snippets muted:\n\n"
            + table(["emotion confidence", "toxic muted (old θ)", "toxic muted (new θ)", "clean muted (new θ)"], sim_rows))


def quantization_section() -> str:
    ex = load(EXPORTED / "toxicity_export_report.json")
    if not ex:
        return missing("quantization", "python -m shield_models.toxicity.export_onnx --run-dir ...")
    m = ex["metrics_at_0_5"]
    rows = [[name, pct(m[name]["test_clean"]["f1_macro"]), pct(m[name]["test_asr_noisy"]["f1_macro"])]
            for name in ("pytorch", "onnx_fp32", "onnx_int8")]
    drops = ex["int8_f1_macro_drop"]
    return (f"FP32 {ex['size_mb']['fp32']:.1f} MB → INT8 {ex['size_mb']['int8']:.1f} MB (target < 70 MB). "
            f"INT8 macro-F1 drop: {100 * drops['clean']:.2f} pts clean, {100 * drops['asr_noisy']:.2f} pts ASR-noised "
            f"(target < 1.0).\n\n" + table(["backend", "test F1 clean (0.5)", "test F1 ASR-noised (0.5)"], rows))


def latency_section() -> str:
    parts = []
    bench = load(EXPORTED / "toxicity_benchmark.json")
    if bench:
        rows = [[bs, ms(s["p50_ms"]), ms(s["p95_ms"]), ms(s["p99_ms"]), f"{s['throughput_snippets_per_s']:.0f}/s"]
                for bs, s in bench["by_batch_size"].items()]
        parts.append(f"Toxicity component, {bench['machine']['cpu_count']} CPUs, {bench['machine']['ort_threads']} "
                     f"ORT threads, {bench['model_size_mb']} MB model; cold load {ms(bench['cold_start']['load_ms'])}.\n\n"
                     + table(["batch", "p50", "p95", "p99", "throughput"], rows))
    else:
        parts.append(missing("component latency", "python -m shield_models.toxicity.phase2_benchmark"))
    e2e = load(EXPORTED / "toxicity_e2e_benchmark.json")
    if e2e:
        rows = [[lvl["concurrency"], ms(lvl["asr"]["p50_ms"]), ms(lvl["asr"]["p95_ms"]), ms(lvl["toxicity"]["p50_ms"]),
                 ms(lvl["toxicity"]["p95_ms"]), ms(lvl["end_to_end"]["p50_ms"]), ms(lvl["end_to_end"]["p95_ms"])]
                for lvl in e2e["by_concurrency"]]
        fb = e2e["fallback"]
        parts.append(f"End to end (speech in → decision out), {e2e['n_clips']} clips, ASR {e2e['asr_model']}. "
                     f"{e2e['note']}\n\n"
                     + table(["sessions", "ASR p50", "ASR p95", "toxicity p50", "toxicity p95", "e2e p50", "e2e p95"], rows)
                     + f"\n\nWarm load (ASR + toxicity concurrently) {ms(e2e['startup']['concurrent_warm_load_ms'])}; first "
                       f"request after warm-up {ms(e2e['startup']['first_request_after_warmup_ms'])}. Fallback: hanging "
                       f"toxicity → {fb['hanging']['action']} in {ms(fb['hanging']['elapsed_ms'])}, crashing → "
                       f"{fb['crashing']['action']} ({'verified' if fb['passed'] else 'FAILED'}).")
    else:
        parts.append(missing("end-to-end latency", "python -m shield_models.pipeline.benchmark_e2e"))
    prof = load(EXPORTED / "toxicity_pipeline_profile.json")
    if prof:
        rows = [[stage, pct(share)] for stage, share in prof["share_of_p50"].items()]
        parts.append(f"Stage profile (share of summed p50); bottleneck: **{prof['bottleneck']}**.\n\n"
                     + table(["stage", "share"], rows))
    return "\n\n".join(parts)


def mismatch_section() -> str:
    dm = load(EXPORTED / "toxicity_domain_mismatch.json")
    if not dm:
        return missing("domain mismatch", "python -m shield_models.toxicity.eval_domain_mismatch")
    noise_types = [k for k in next(iter(dm["systems"].values()))["synthetic"] if k != "clean"]
    rows = [[noise] + [pct(r["synthetic"][noise]["f1_drop_vs_clean"]) for r in dm["systems"].values()]
            for noise in noise_types]
    out = ("Synthetic ASR corruption on the test split (macro-F1 drop vs clean text):\n\n"
           + table(["corruption"] + list(dm["systems"]), rows))
    live_rows = [[name, pct(r["live"].get("f1_macro_ground_truth")), pct(r["live"].get("f1_macro_asr")),
                  pct(r["live"].get("f1_drop")), f"{r['live'].get('mean_wer', float('nan')):.3f}"]
                 for name, r in dm["systems"].items() if "f1_drop" in r["live"]]
    if live_rows:
        out += ("\n\nLive-style set, ground-truth vs faster-whisper transcripts:\n\n"
                + table(["system", "F1 ground truth", "F1 ASR", "F1 drop", "mean WER"], live_rows))
    else:
        out += "\n\n" + missing("live-style ground truth vs ASR", "python -m shield_models.live_eval.run_live_eval")
    if "improvement_over_phase1" in dm:
        out += "\n\nImprovement over Phase 1: " + ", ".join(
            f"{k.replace('_', ' ')} {100 * v:+.2f} pts" for k, v in dm["improvement_over_phase1"].items())
    return out


def live_section() -> str:
    rows, wer_rows = [], []
    for path in sorted(LIVE_RESULTS.glob("*_metrics.json")) if LIVE_RESULTS.exists() else []:
        m = load(path)
        for name in ("ground_truth_transcripts", "asr_transcripts"):
            r = m[name]
            rows.append([m["system"], name.split("_")[0], pct(r["accuracy"]), pct(r["f1_macro"]), f"{r['ece']:.3f}",
                         str(r["confusion_matrix"]), ms(m["toxicity_latency_ms"]["p50"]), ms(m["toxicity_latency_ms"]["p95"])])
        wer_rows += [[m["system"], bucket, v["n"], pct(v["accuracy"]), pct(v["recall_toxic"])]
                     for bucket, v in m["by"]["wer_bucket"].items()]
    if not rows:
        return missing("live-style set evaluation (needs the recorded, frozen set)",
                       "python -m shield_models.live_eval.run_live_eval --system phase1|rebuilt")
    return (table(["system", "transcript", "accuracy", "macro F1", "ECE", "confusion", "tox p50", "tox p95"], rows)
            + "\n\nAccuracy by WER bucket (ASR transcripts):\n\n"
            + table(["system", "WER", "clips", "accuracy", "toxic recall"], wer_rows)
            + "\n\nFailure ranking: see `shield_models/live_eval/failure_analysis.md`.")


def bias_section() -> str:
    bias = load(EXPORTED / "toxicity_bias.json")
    caveats = [
        "**Davidson AAVE caveat.** Davidson et al. (2017) annotations over-label African-American English as "
        "offensive (Sap et al., 2019). Training on it can teach the same dialect bias.",
        "**Jigsaw identity-term bias.** Comments mentioning identity groups are over-represented among toxic "
        "Jigsaw examples, so benign identity mentions can be censored (Dixon et al., 2018).",
        "**Accent and speaker variation.** ASR error rates differ by accent and with overlapping speakers, and "
        "errors propagate into toxicity decisions; see the live-set breakdowns by accent and speaker count.",
        "The dialect proxy in `shield_analytics` measures dialect, not race, and has its own error rate.",
    ]
    out = "\n".join(f"- {c}" for c in caveats)
    if bias:
        rows = []
        for name, r in bias.items():
            d = r["dialect"]
            rows.append([name, pct(r["identity_terms"]["mean_benign_fpr"]), pct(r["identity_terms"]["max_benign_fpr"]),
                         ", ".join(r["identity_terms"]["identities_with_any_false_positive"]) or "none",
                         pct(d.get("AAVE", {}).get("false_positive_rate")), pct(d.get("SAE", {}).get("false_positive_rate"))])
        out += "\n\n" + table(["system", "identity FPR mean", "identity FPR max", "identities with FPs",
                               "FPR AAVE-proxy", "FPR SAE-proxy"], rows)
    else:
        out += "\n\n" + missing("bias probes", "python -m shield_models.toxicity.bias_probe")
    return out


SECTIONS: List[tuple[str, Callable[[], str]]] = [
    ("Training corpus", corpus_section),
    ("Model comparison: accuracy vs speed", comparison_section),
    ("Deployed model: test metrics vs targets", test_section),
    ("Comparison with Phase 1", phase1_section),
    ("Calibration and threshold tuning", calibration_section),
    ("ONNX INT8 quantization", quantization_section),
    ("Latency", latency_section),
    ("ASR domain mismatch", mismatch_section),
    ("Live-style evaluation set", live_section),
    ("Bias and fairness caveats", bias_section),
]


def build() -> Path:
    body = ["# S.H.I.E.L.D. toxicity classifier — Phase 2 evaluation", "",
            "Generated by `python -m shield_models.reports.build_report` from the JSON results in "
            "`shield_models/exported/phase2/` and `shield_models/live_eval/results/`.", ""]
    for title, render in SECTIONS:
        body += [f"## {title}", "", render(), ""]
    REPORT_PATH.write_text("\n".join(body))
    return REPORT_PATH


if __name__ == "__main__":
    print(f"Wrote {build()}")
