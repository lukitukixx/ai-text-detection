"""How we judge a detector: thresholds, counts, margins of error and AUROC.

A detector gives each text a score: its estimated probability that an AI wrote it.
A text is "flagged" when its score is strictly above the detector's threshold.
"""

import math
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

# The strictness steps on the page's slider: the share of human validation texts each
# detector is allowed to flag wrongly. The headline uses 1 in 100.
STEPS = (0.005, 0.01, 0.02, 0.05, 0.10)
HEADLINE = 0.01


def threshold_for_rate(human_scores, rate: float) -> float:
    """The threshold that flags at most `rate` of these human texts, as close to it as ties allow.

    Sort the scores from highest to lowest and take the score at position floor(rate * n).
    Only scores strictly above it are flagged, so at most that many texts are.
    """
    scores = np.sort(np.asarray(human_scores, dtype=float))[::-1]
    if scores.size == 0:
        raise ValueError("need at least one human score to set a threshold")
    allowed = math.floor(rate * scores.size + 1e-9)  # the small nudge absorbs 0.29 * 100 = 28.999...
    if allowed >= scores.size:
        return -math.inf  # every text may be flagged
    return float(scores[allowed])


@dataclass(frozen=True)
class Counts:
    """How many AI texts a detector caught and how many human texts it flagged wrongly."""

    ai_caught: int
    ai_total: int
    human_flagged: int
    human_total: int

    @property
    def ai_rate(self) -> float | None:
        return self.ai_caught / self.ai_total if self.ai_total else None

    @property
    def human_rate(self) -> float | None:
        return self.human_flagged / self.human_total if self.human_total else None


def flag_counts(scores, is_ai, threshold: float) -> Counts:
    """Count caught AI texts and wrongly flagged human texts at one threshold."""
    scores = np.asarray(scores, dtype=float)
    is_ai = np.asarray(is_ai).astype(bool)
    flagged = scores > threshold
    return Counts(
        ai_caught=int((flagged & is_ai).sum()),
        ai_total=int(is_ai.sum()),
        human_flagged=int((flagged & ~is_ai).sum()),
        human_total=int((~is_ai).sum()),
    )


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a share of k out of n: a fair margin of error, even for small n."""
    if n == 0:
        raise ValueError("no texts, so no share to give a margin for")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def auroc(scores, is_ai) -> float:
    """Area under the ROC curve: 1 means AI texts always score higher than human ones, 0.5 is a coin flip."""
    return float(roc_auc_score(np.asarray(is_ai), np.asarray(scores, dtype=float)))
