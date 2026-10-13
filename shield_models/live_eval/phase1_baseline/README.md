# Phase 1 toxicity baseline (frozen)

The Issue #2 toxicity runtime and INT8 model, kept **unchanged** so the rebuilt classifier can be
compared against what Phase 1 actually shipped.

- `toxicity_inference.py`: byte-identical copy of `shield_models/inference/toxicity_inference.py` as it was at commit e2dc6f8 (PR #37)
  as of the last Phase 1 commit. It needs network access for its `distilbert-base-uncased`
  tokenizer, and falls back to a keyword "mock mode" when the model cannot be loaded.
- The shipped INT8 model is `shield_models/exported/toxicity_model_int8.onnx` (Git LFS), byte-identical
  to the Phase 1 file and still served as the `jigsaw` option; `toxicity/systems.py` loads it from there.

Phase 1's reported metrics (91.34% macro F1, 96.88% accuracy, 20 Optuna trials) were never
measured: the training and search scripts only had mock modes that wrote those constants. Use
`shield_models.toxicity.systems.load_system("phase1")` to measure the baseline.
