"""
augment_asr_noise.py
====================
Transcript-style noise augmentation for toxicity training text.

The toxicity classifier never sees typed text in production: it sees Whisper-tiny /
faster-whisper transcripts of short speech windows. Those differ from social-media
text in predictable ways, which this module simulates:

  - lowercase, no punctuation (Whisper output after the pipeline's text cleaning)
  - filler words ("um", "uh", "like", "you know") and disfluent repetitions ("i i")
  - ASR word errors: deletions, insertions, and phonetic/homophone substitutions
  - spoken forms: "u" → "you", "2" → "two", contractions with the apostrophe dropped

Usage:
    from shield_models.toxicity.augment_asr_noise import ASRNoiseAugmenter
    aug = ASRNoiseAugmenter(seed=13)
    aug.augment("You're such an idiot, lol!")   # e.g. "um your such an idiot"

    python -m shield_models.toxicity.augment_asr_noise --text "I will find you."
"""

from __future__ import annotations

import argparse
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

FILLERS: Sequence[str] = ("um", "uh", "like", "you know", "i mean", "so", "okay", "yeah")

# Real-word confusions Whisper-class models make on casual speech (applied both ways).
# Only label-preserving swaps are listed: a swap that erases the toxic word
# ("hate" -> "hey") would teach the model to flag clean text.
HOMOPHONES: Dict[str, str] = {
    "your": "you're",
    "there": "their",
    "to": "too",
    "then": "than",
    "its": "it's",
    "know": "no",
    "right": "write",
    "hear": "here",
    "would": "wood",
    "for": "four",
    "whole": "hole",
    "weak": "week",
    "shut": "shot",
    "loser": "looser",
}
HOMOPHONES.update({v: k for k, v in list(HOMOPHONES.items()) if v not in HOMOPHONES})

# Chat-speak that Whisper would render as full words.
SPOKEN_FORMS: Dict[str, str] = {
    "u": "you",
    "ur": "your",
    "r": "are",
    "y": "why",
    "pls": "please",
    "plz": "please",
    "lol": "",
    "lmao": "",
    "omg": "oh my god",
    "wtf": "what the fuck",
    "stfu": "shut the fuck up",
    "idk": "i don't know",
    "im": "i'm",
    "dont": "don't",
    "cant": "can't",
    "2": "two",
    "4": "four",
}

_INSERTABLE: Sequence[str] = ("the", "a", "and", "i", "it", "is", "that", "oh")
_PUNCT_RE = re.compile(r"[^\w\s']")
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class NoiseConfig:
    """Per-token probabilities for each transcript-style corruption."""

    filler_prob: float = 0.08
    repeat_prob: float = 0.04
    delete_prob: float = 0.04
    insert_prob: float = 0.03
    homophone_prob: float = 0.15
    drop_apostrophe_prob: float = 0.5


class ASRNoiseAugmenter:
    """Rewrite text so it looks like a noisy speech transcript.

    Args:
        config: Corruption probabilities. Defaults to ``NoiseConfig()``.
        seed: Seed for reproducible augmentation.
    """

    def __init__(self, config: Optional[NoiseConfig] = None, seed: Optional[int] = None) -> None:
        self.config = config or NoiseConfig()
        self._rng = random.Random(seed)

    def normalize(self, text: str) -> str:
        """Lowercase, expand chat-speak, strip punctuation (no random noise)."""
        text = _PUNCT_RE.sub(" ", text.lower())
        tokens = []
        for token in text.split():
            replacement = SPOKEN_FORMS.get(token, token)
            if replacement:
                tokens.append(replacement)
        return _SPACE_RE.sub(" ", " ".join(tokens)).strip()

    def augment(self, text: str) -> str:
        """Return one random ASR-style rendering of ``text``."""
        cfg = self.config
        rng = self._rng
        tokens = self.normalize(text).split()
        noisy: List[str] = []
        for token in tokens:
            if rng.random() < cfg.filler_prob:
                noisy.extend(rng.choice(FILLERS).split())
            if rng.random() < cfg.delete_prob and len(tokens) > 3:
                continue
            if rng.random() < cfg.homophone_prob and token in HOMOPHONES:
                token = HOMOPHONES[token]
            if rng.random() < cfg.drop_apostrophe_prob:
                token = token.replace("'", "")
            noisy.append(token)
            if rng.random() < cfg.repeat_prob:
                noisy.append(token)
            if rng.random() < cfg.insert_prob:
                noisy.append(rng.choice(_INSERTABLE))
        return " ".join(noisy) if noisy else self.normalize(text)

    def augment_batch(self, texts: Sequence[str]) -> List[str]:
        """Augment every text in ``texts``."""
        return [self.augment(t) for t in texts]


def main() -> None:
    parser = argparse.ArgumentParser(description="Show ASR-style renderings of a text.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    aug = ASRNoiseAugmenter(seed=args.seed)
    for _ in range(args.n):
        print(aug.augment(args.text))


if __name__ == "__main__":
    main()
