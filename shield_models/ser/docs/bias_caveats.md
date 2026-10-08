# SER bias and fairness caveats

- **Acted emotion.** RAVDESS and TESS are acted, not natural, speech. Accuracy on spontaneous call audio will be lower.
- **Few speakers.** RAVDESS has 24 actors (test set: 5 actors, 300 clips, 95% CI on accuracy [0.6736, 0.774]).
  TESS has only 2 female speakers, and the same speakers appear in train, validation and test, so TESS accuracy
  (100.0%) is not a measure of generalisation. The speaker-disjoint RAVDESS figure is the headline.
- **Accent and demographic coverage.** RAVDESS actors are North American; TESS speakers are female. The backbone was pretrained on
  read English speech (LibriSpeech). Accents, ages and recording conditions outside this are not covered.
- **Speaker variation.** Accuracy differs a lot between test actors (one male actor is far below the rest). With 5 actors this
  cannot be attributed to gender, and should be read as a sign of limited speaker coverage.
- **Synthetic degradation.** The noisy and microphone test sets are simulated (white noise + band-pass/clipping), not real recordings.
  Real background noise is harder. Noisy-test accuracy: RAVDESS 59.7% (noise + mic) vs 72.7% clean.
- **Label mapping.** RAVDESS "calm" is mapped to "neutral"; this blurs the neutral class and contributes to sad->neutral confusion.
- **Small validation set.** Layer, model, calibration and threshold were tuned on validation data with only 2 RAVDESS actors.
  The degraded validation set was easier than the degraded test set, which is why a validation-fitted temperature did not transfer.
- **Anger metrics.** Anger precision/recall on the combined test set are lifted by TESS. Use the RAVDESS-only figures
  (anger_gate_auc.csv, per-emotion tables) as the speaker-independent numbers.
- **Live set.** Results on the frozen live-style set are pending; they supersede the figures above for live use.
