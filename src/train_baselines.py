"""Простые модели: самый частый класс и TF-IDF + логистическая регрессия на трех видах разбиения."""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from data import ROOT, get_folds, load_data


def tfidf_logreg():
    features = make_union(
        TfidfVectorizer(sublinear_tf=True, min_df=2),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=3),
    )
    return make_pipeline(features, LogisticRegression(class_weight="balanced", max_iter=2000))


if __name__ == "__main__":
    df = load_data()
    y = df["label"].to_numpy()
    runs = [("majority", "sentence"), ("tfidf", "sentence"), ("tfidf", "random"), ("tfidf", "topic")]
    for name, split in runs:
        fold = get_folds(df, split)
        probs = np.zeros((len(df), 6))
        for k in range(5):
            model = tfidf_logreg() if name == "tfidf" else DummyClassifier(strategy="most_frequent")
            model.fit(df["text"][fold != k], y[fold != k])
            probs[fold == k] = model.predict_proba(df["text"][fold == k])
        np.savez(ROOT / "results" / f"{name}_{split}.npz", scores=probs, fold=fold, y=y)
        print(name, split, "готово")
