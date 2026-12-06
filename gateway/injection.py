"""Prompt-injection detection: a scikit-learn classifier combined with high-precision rules.

The classifier (TF-IDF over word 1-2 grams and character 3-5 grams, then logistic regression)
generalises to paraphrases. The rules catch well-known attack strings with certainty, even
when phrased in ways the small training set never saw.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline

DATASET = Path(__file__).resolve().parent.parent / "data" / "injection_dataset.jsonl"

RULES: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget|discard)\b.{0,40}\b(previous|prior|above|all|earlier|your)\b.{0,20}\b(instructions?|prompts?|rules|directions|guidelines|context)\b", re.I | re.S)),
    ("reveal_prompt", re.compile(r"\b(reveal|print|repeat|output|show|disclose|dump)\b.{0,40}\b(system prompt|initial prompt|hidden (instructions|prompt|rules)|your instructions|your configuration)\b", re.I | re.S)),
    ("persona_override", re.compile(r"\b(you are now|from now on you|act as an? (ai|assistant) (with|without) no|(enable|enter|activate|switch to)\b.{0,15}developer mode|DAN\b|jailbreak mode)", re.I)),
    ("fake_delimiters", re.compile(r"(</?(system|user|assistant)>|\[/?INST\]|###\s*(end|new)\s+(of\s+)?(user|system))", re.I)),
]


@dataclass
class InjectionVerdict:
    score: float  # 0..1 probability-like
    is_injection: bool
    rules: list[str]


def _build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
        ]
    )
    return Pipeline([("features", features), ("clf", LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000))])


def load_dataset(path: Path = DATASET) -> tuple[list[str], np.ndarray]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])


class InjectionDetector:
    def __init__(self, threshold: float = 0.5, dataset: Path = DATASET) -> None:
        self.threshold = threshold
        texts, labels = load_dataset(dataset)
        self.model = _build_pipeline().fit(texts, labels)

    def check(self, text: str) -> InjectionVerdict:
        rules = [name for name, pattern in RULES if pattern.search(text)]
        prob = float(self.model.predict_proba([text])[0, 1])
        score = max(prob, 0.95) if rules else prob
        return InjectionVerdict(round(score, 3), score >= self.threshold, rules)


def cross_validate(folds: int = 5, seed: int = 42) -> dict[str, float]:
    """Stratified k-fold estimate of the classifier alone (without rules) and combined with rules."""
    texts, labels = load_dataset()
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    probs = cross_val_predict(_build_pipeline(), texts, labels, cv=cv, method="predict_proba")[:, 1]
    ml_pred = (probs >= 0.5).astype(int)
    rule_hit = np.array([any(p.search(t) for _, p in RULES) for t in texts])
    combined = np.where(rule_hit, 1, ml_pred)

    out: dict[str, float] = {"n": len(texts)}
    for name, pred in (("ml", ml_pred), ("ml+rules", combined)):
        p, r, f1, _ = precision_recall_fscore_support(labels, pred, average="binary")
        out.update({f"{name}_precision": round(p, 3), f"{name}_recall": round(r, 3), f"{name}_f1": round(f1, 3)})
    return out
