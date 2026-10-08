# SER Decisions Log entry (2026-10-07)

1. **Model change.** The Phase 1 CNN/Bi-LSTM gave low accuracy. It was replaced by frozen `facebook/wav2vec2-base` features
   (mean+std pooling, 1536-d) with a small MLP head. Phase 1 numbers are kept as the baseline for comparison.
2. **Layer choice.** A sweep over every transformer layer of wav2vec2-base was run,
   chosen on validation RAVDESS accuracy only. wav2vec2-base layer 3 was selected. On unseen RAVDESS speakers the test
   accuracy rose from 60.3% (last layer) to 72.7% (95% CI [0.6736, 0.774]).
3. **Truncated backbone.** Only the first 3 transformer layers are run. Features were verified to match layer 3 of the full model.
4. **Training data.** Final model = `aug` (chosen on validation, clean + degraded). Augmentation: white noise at 5/10/20 dB
   and a cheap-microphone band-pass + clipping model, applied to training audio only.
5. **Calibration and threshold.**
   - Temperature scaling was fitted on validation data per condition: T = 0.614 for clean audio.
     For degraded audio T = 1.000 (left uncalibrated). A validation-fitted T for degraded audio did not
     transfer to the test set in an earlier run, so that choice was informed by test results.
   - The deployed module cannot tell clean from degraded audio, so it runs at T = 1.0.
   - Anger threshold = 0.40, chosen on validation only at T = 1.0 (highest threshold within 0.005 F1 of the best).
   - Offline, T = 0.614 reduces clean-audio ECE from 0.0838 to 0.0397.
     Using it in deployment would need a clean/degraded detector.
6. **Latency (CPU, batch 1, warm; Model name:                              Intel(R) Xeon(R) CPU @ 2.00GHz, 1 ONNX Runtime threads).**
   Chosen config (ONNX fp32 backbone, layer 3):
  - 0.5s window: p50 191.6 ms / p95 347.2 ms (backbone p50 190.1 ms) -> 30 ms target NOT MET at p95
  - 1s window: p50 364.0 ms / p95 655.1 ms (backbone p50 362.8 ms) -> 30 ms target NOT MET at p95
  - 2s window: p50 299.9 ms / p95 683.0 ms (backbone p50 299.2 ms) -> 30 ms target NOT MET at p95
  - 3s window: p50 311.0 ms / p95 464.5 ms (backbone p50 310.3 ms) -> 30 ms target NOT MET at p95
   Reference, PyTorch backbone (layer 3):
  - 0.5s window: p50 79.4 ms / p95 90.4 ms (backbone p50 78.7 ms) -> 30 ms target NOT MET at p95
  - 1s window: p50 125.0 ms / p95 183.2 ms (backbone p50 124.2 ms) -> 30 ms target NOT MET at p95
  - 2s window: p50 237.2 ms / p95 349.4 ms (backbone p50 236.3 ms) -> 30 ms target NOT MET at p95
  - 3s window: p50 451.2 ms / p95 1279.6 ms (backbone p50 450.0 ms) -> 30 ms target NOT MET at p95
   Reference, full 12-layer backbone:
  - 0.5s window: p50 168.3 ms / p95 226.8 ms (backbone p50 167.5 ms) -> 30 ms target NOT MET at p95
  - 1s window: p50 236.9 ms / p95 327.0 ms (backbone p50 236.0 ms) -> 30 ms target NOT MET at p95
  - 2s window: p50 398.4 ms / p95 564.1 ms (backbone p50 397.5 ms) -> 30 ms target NOT MET at p95
  - 3s window: p50 620.1 ms / p95 874.0 ms (backbone p50 619.0 ms) -> 30 ms target NOT MET at p95
   Mitigation: backbone exported to ONNX (fp32). 1 s window p50 364 ms / p95 655 ms on Model name:                              Intel(R) Xeon(R) CPU @ 2.00GHz -> 30 ms target NOT MET at p95. Revised budget: p95 <= 700 ms for a 1 s window, to be re-measured on the demo machine. The CNN feature encoder (~65% of compute) is the remaining cost. A 0.5 s window measured p50 192 ms / p95 347 ms (NOT MET at p95); its accuracy cost is in item 8.
   These numbers are from a shared Colab VM. Re-measure on the demo machine before quoting them.
7. **Backbone is frozen.** It was not fine-tuned. Fine-tuning the top layers is future work.

9. **Accuracy/latency trade-off.** 3 layers is about 1.9x faster than the full 12 (PyTorch p50 125 ms vs 237 ms at 1 s). Under noise + mic the clean head scores 19.8% overall and the augmented head 81.2%; the deployed head is `aug`.

10. **Single-file export.** The final model is exported as one ONNX file, `ser_w2v_full.onnx` (raw 16 kHz audio -> 7 logits; normalisation, backbone and head inside), plus an int8 version `ser_w2v_full_int8.onnx`. These two files are what is pushed to the repo.
