"""Our maxent (logistic regression) detector (owner: Levi).

One of the two components we build ourselves with course methods
(docs/research_plan.md, section 8). It is trained on the feature dicts and
provenance labels of the Block A training split only, and it is the only
component that ever reads provenance labels to learn from.

``score`` follows the convention of every detector in this project: a
higher score means "more likely AI-written". Thresholds are not fixed
here; the evaluation sets them on the dev split.

Open question for the professor: may we use scikit-learn's
LogisticRegression for the optimization, or should we write it ourselves?
"""

from __future__ import annotations

from typing import Sequence


class MaxEntDetector:
    def fit(self, feature_dicts: Sequence[dict], provenance: Sequence[str]) -> MaxEntDetector:
        """Train on feature dicts and their provenance labels ("human" or "ai")."""
        raise NotImplementedError

    def score(self, feature_dicts: Sequence[dict]) -> list[float]:
        """Probability that each text is AI-written."""
        raise NotImplementedError

    def predict(self, feature_dicts: Sequence[dict], threshold: float) -> list[str]:
        """Label each text "ai" if its score reaches ``threshold``, else "human"."""
        return ["ai" if s >= threshold else "human" for s in self.score(feature_dicts)]
