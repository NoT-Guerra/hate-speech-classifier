"""Model definitions, training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from . import LABELS
from .preprocess import clean_tweet


def features() -> FeatureUnion:
    """Word uni/bi-grams + character 2-5-grams (robust to misspellings and obfuscation)."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    preprocessor=clean_tweet, ngram_range=(1, 2), min_df=2, sublinear_tf=True
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    preprocessor=clean_tweet,
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def candidate_models(seed: int = 42) -> dict[str, Pipeline]:
    """The models compared in the notebook.

    Hate speech is only ~6% of the data, so linear models use
    ``class_weight="balanced"``: without it they almost never predict the class.
    """
    return {
        "complement_nb": Pipeline([("features", features()), ("clf", ComplementNB(alpha=0.3))]),
        "logreg": Pipeline(
            [
                ("features", features()),
                (
                    "clf",
                    LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
                ),
            ]
        ),
        "linear_svm": Pipeline(
            [
                ("features", features()),
                ("clf", LinearSVC(C=0.3, class_weight="balanced", random_state=seed)),
            ]
        ),
    }


@dataclass
class Evaluation:
    name: str
    macro_f1: float
    hate_f1: float
    report: str
    confusion: np.ndarray


def evaluate(name: str, model: Pipeline, x_test, y_test) -> Evaluation:
    pred = model.predict(x_test)
    return Evaluation(
        name=name,
        macro_f1=f1_score(y_test, pred, average="macro"),
        hate_f1=f1_score(y_test, pred, labels=["hate_speech"], average="macro"),
        report=classification_report(y_test, pred, labels=list(LABELS), digits=3),
        confusion=confusion_matrix(y_test, pred, labels=list(LABELS)),
    )


def train_and_compare(x_train, y_train, x_test, y_test, seed: int = 42):
    """Fit every candidate and return (evaluations sorted by macro F1, fitted models)."""
    fitted, results = {}, []
    for name, template in candidate_models(seed).items():
        model = clone(template).fit(x_train, y_train)
        fitted[name] = model
        results.append(evaluate(name, model, x_test, y_test))
    results.sort(key=lambda r: r.macro_f1, reverse=True)
    return results, fitted
