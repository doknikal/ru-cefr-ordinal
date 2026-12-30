"""Метрики статьи (строгий и мягкий F1, MAE) и MAE, усредненная по уровням."""
import numpy as np
from sklearn.metrics import f1_score


def argmax_level(p):
    return p.argmax(1)


def median_level(p):
    """Медиана распределения по уровням: минимизирует ожидаемую абсолютную ошибку."""
    return (p.cumsum(1) < 0.5).sum(1).clip(0, 5)


def round_level(x):
    return np.rint(x.reshape(-1)).clip(0, 5).astype(int)


def evaluate(y, pred):
    err = np.abs(y - pred)
    relaxed = np.where(err <= 1, y, pred)  # ошибка на один уровень засчитывается как верный ответ
    return {
        "strict_f1_macro": 100 * f1_score(y, pred, average="macro"),
        "strict_f1_weighted": 100 * f1_score(y, pred, average="weighted"),
        "relaxed_f1_macro": 100 * f1_score(y, relaxed, average="macro"),
        "relaxed_f1_weighted": 100 * f1_score(y, relaxed, average="weighted"),
        "mae": err.mean(),
        "mae_macro": np.mean([err[y == c].mean() for c in np.unique(y)]),
        "far_errors_pct": 100 * (err >= 2).mean(),
    }
