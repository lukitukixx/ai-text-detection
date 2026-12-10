"""The classic detector: TF-IDF word features plus logistic regression.

TF-IDF turns a text into numbers: one per word or word pair in a fixed vocabulary,
higher when the term is frequent in this text but rare across texts in general.
Logistic regression then learns one weight per term: positive weights push towards
"AI", negative ones towards "human". Because the whole model is a list of terms and
weights, it can be copied into the web page and run in the visitor's browser
(docs/classic.js), and we can show which words drove each verdict.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Words are runs of two or more ASCII letters, digits or underscores. "(?a)" keeps
# Python to ASCII, so the JavaScript copy on the page splits every text identically.
TOKEN_PATTERN = r"(?a)\b\w\w+\b"
NGRAM_RANGE = (1, 2)  # single words and pairs of neighbouring words
MAX_FEATURES = 20000  # keeps the page's copy of the model around 1 MB


def train_classic(texts, is_ai, max_features: int = MAX_FEATURES, C: float = 1.0) -> Pipeline:
    """Fit TF-IDF and logistic regression on the training texts (is_ai: 1 = AI, 0 = human)."""
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    token_pattern=TOKEN_PATTERN,
                    ngram_range=NGRAM_RANGE,
                    sublinear_tf=True,  # 1 + log(count): the 10th "the" matters less than the 1st
                    max_features=max_features,
                ),
            ),
            # scikit-learn 1.10 names the regularisation strength alpha = 1 / C (C is deprecated).
            ("logreg", LogisticRegression(alpha=1 / C, max_iter=2000)),
        ]
    )
    return model.fit(list(texts), np.asarray(is_ai))


def scores(model: Pipeline, texts) -> np.ndarray:
    """The model's probability that each text was written by an AI."""
    return model.predict_proba(list(texts))[:, 1]


def top_terms(model: Pipeline, text: str, k: int = 8) -> list[tuple[str, float]]:
    """The k terms that moved this text's score most: weight > 0 pushes towards AI, < 0 towards human."""
    tfidf, logreg = model.named_steps["tfidf"], model.named_steps["logreg"]
    row = tfidf.transform([text])
    names = tfidf.get_feature_names_out()
    contributions = row.data * logreg.coef_[0][row.indices]
    order = np.argsort(-np.abs(contributions), kind="stable")[:k]
    return [(str(names[row.indices[i]]), float(contributions[i])) for i in order]


def _round(x: float) -> float:
    return float(f"{x:.7g}")


def export_json(model: Pipeline) -> dict:
    """Everything docs/classic.js needs to score a text exactly as Python does."""
    tfidf, logreg = model.named_steps["tfidf"], model.named_steps["logreg"]
    return {
        "terms": [str(t) for t in tfidf.get_feature_names_out()],
        "idf": [_round(v) for v in tfidf.idf_],
        "coef": [_round(v) for v in logreg.coef_[0]],
        "intercept": _round(logreg.intercept_[0]),
        "sublinear_tf": True,
        "ngram_range": list(NGRAM_RANGE),
    }
