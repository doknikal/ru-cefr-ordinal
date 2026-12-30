"""Загрузка RU-CEFR-Short и разбиение на 5 частей без общих предложений."""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
SEED = 42


def load_data():
    df = pd.read_csv(ROOT / "data" / "ru_cefr_short.csv")
    df.columns = ["text", "level"]
    df["label"] = df["level"] - 1  # 0..5
    return df


def shared_sentence_groups(texts, min_words=4):
    """Фрагменты с одинаковым текстом или общим предложением получают один номер группы."""
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    where = defaultdict(list)
    for i, text in enumerate(texts):
        text = " ".join(text.lower().split())
        where[text].append(i)
        for sent in re.split(r"(?<=[.!?…])\s+", text):
            if len(sent.split()) >= min_words:
                where[sent].append(i)
    for idx in where.values():
        for i in idx[1:]:
            parent[find(i)] = find(idx[0])
    return np.array([find(i) for i in range(len(texts))])


def topic_groups(texts, n_topics=300):
    """Тематические кластеры: отрывки об одном и том же попадают в одну часть.

    ID исходных текстов не опубликованы, поэтому это приближенная замена разбиения по текстам.
    Группы с общими предложениями не разрываются.
    """
    vectorizer = TfidfVectorizer(
        analyzer=lambda t: [w[:6] for w in re.findall(r"[а-яёa-z]{4,}", t.lower())],
        sublinear_tf=True, min_df=2, max_df=0.02,
    )
    svd = TruncatedSVD(200, random_state=SEED)
    x = normalize(svd.fit_transform(vectorizer.fit_transform(texts)))
    topic = KMeans(n_topics, n_init=3, random_state=SEED).fit_predict(x)
    sentence = shared_sentence_groups(texts)
    # связные компоненты графа «тема - группа предложений»
    n = len(texts)
    graph = coo_matrix((np.ones(n), (topic, n_topics + sentence)), shape=(n_topics + n, n_topics + n))
    return connected_components(graph, directed=False)[1][topic]


def get_folds(df, kind="sentence"):
    """Возвращает для каждого фрагмента номер тестовой части (0..4)."""
    y = df["label"].to_numpy()
    fold = np.zeros(len(df), dtype=int)
    if kind == "random":
        parts = StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y)
    else:
        groups = shared_sentence_groups(df["text"]) if kind == "sentence" else topic_groups(df["text"])
        parts = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(df, y, groups)
    for k, (_, test) in enumerate(parts):
        fold[test] = k
    return fold
