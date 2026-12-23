"""PCV-PatchCore — interface placeholder. NOT a defined method yet.

RESEARCH DEFINITION MISSING. The project documentation does not yet formally
specify PCV-PatchCore ("process-conditioned" PatchCore). This module therefore
defines only an abstract interface so that the experiment framework can be
written against it. No architecture is implied or proposed here.

Open questions that must be answered by the project team before implementation
(see docs/pcv_patchcore_open_questions.md):
  1. What is the "process condition" variable(s) and where does it come from at
     training and test time (metadata, inferred from the image, both)?
  2. How does conditioning act on PatchCore: separate memory banks per
     condition, condition-aware feature normalisation, conditional scoring, ...?
  3. Which conditions are seen in training vs. held out as "unseen"?
  4. Is PCV-PatchCore compared against plain PatchCore, against PatchCore+QARS,
     or both?

STATUS: placeholder — not implemented.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Sequence


class ProcessConditionedDetector(ABC):
    """Minimal interface any PCV-PatchCore variant must satisfy."""

    @abstractmethod
    def fit(self, images: Sequence[Any], conditions: Optional[Sequence[Any]] = None) -> None:
        """Fit on normal training images, optionally with process-condition labels."""

    @abstractmethod
    def predict(self, images: Sequence[Any], conditions: Optional[Sequence[Any]] = None) -> dict:
        """Return at least {"image_scores": ..., "anomaly_maps": ...}."""


class PCVPatchCore(ProcessConditionedDetector):
    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "PCV-PatchCore has no formal research definition yet. "
            "See docs/pcv_patchcore_open_questions.md."
        )

    def fit(self, images, conditions=None):  # pragma: no cover
        raise NotImplementedError

    def predict(self, images, conditions=None):  # pragma: no cover
        raise NotImplementedError
