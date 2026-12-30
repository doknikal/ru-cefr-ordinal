"""Собирает сохраненные предсказания в таблицы, считает доверительные интервалы и строит графики."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from data import LEVELS, ROOT, SEED, load_data, shared_sentence_groups
from metrics import argmax_level, evaluate, median_level, round_level

RES = ROOT / "results"
DECODERS = {"argmax": argmax_level, "median": median_level, "round": round_level}


def predictions():
    """{(запуск, способ выбора уровня): (y, предсказание, номер части)}"""
    out = {}
    for path in sorted(RES.glob("*.npz")):
        z = np.load(path)
        done = ~np.isnan(z["scores"]).any(1)  # контрольный запуск посчитан не на всех частях
        for name in ["round"] if z["scores"].shape[1] == 1 else ["argmax", "median"]:
            out[path.stem, name] = z["y"][done], DECODERS[name](z["scores"][done]), z["fold"][done]
    return out


def bootstrap_diff(y, a, b, groups, n=2000):
    """95% интервал разности (b - a) для MAE, доли грубых ошибок и строгого macro-F1; выборка по группам фрагментов."""
    rng = np.random.default_rng(SEED)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    mae, far, f1 = [], [], []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        err_a, err_b = np.abs(y[idx] - a[idx]), np.abs(y[idx] - b[idx])
        mae.append(err_b.mean() - err_a.mean())
        far.append(100 * ((err_b >= 2).mean() - (err_a >= 2).mean()))
        f1.append(100 * (f1_score(y[idx], b[idx], average="macro") - f1_score(y[idx], a[idx], average="macro")))
    return {name: np.round(np.percentile(v, [2.5, 97.5]), 3).tolist() for name, v in [("mae", mae), ("far_errors_pct", far), ("strict_f1_macro", f1)]}


if __name__ == "__main__":
    preds = predictions()
    rows = []
    for (run, decoder), (y, p, fold) in preds.items():
        folds = pd.DataFrame([evaluate(y[fold == k], p[fold == k]) for k in np.unique(fold)])
        row = {"run": run, "decoder": decoder, "folds": len(folds)}
        for m in folds:
            row[m], row[m + "_sd"] = folds[m].mean(), folds[m].std()
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(RES / "metrics.csv", index=False, float_format="%.4f")
    print(table[["run", "decoder", "strict_f1_macro", "relaxed_f1_macro", "mae", "mae_macro", "far_errors_pct"]].round(3).to_string())

    groups = shared_sentence_groups(load_data()["text"])
    diffs = []
    ce, corn, mse = ("rubert-ce_sentence", "argmax"), ("rubert-corn_sentence", "median"), ("rubert-mse_sentence", "round")
    for other in [("rubert-ce_sentence", "median"), corn, mse, ("tfidf_sentence", "argmax")]:
        y, a, _ = preds[ce]
        diffs.append({"base": ce, "other": other, **bootstrap_diff(y, a, preds[other][1], groups)})
    (RES / "bootstrap.json").write_text(json.dumps(diffs, ensure_ascii=False, indent=1))
    for d in diffs:
        print(d)

    per_level = pd.DataFrame({k[0]: f1_score(preds[k][0], preds[k][1], average=None) * 100 for k in (ce, corn, mse)}, index=LEVELS)
    per_level.to_csv(RES / "f1_by_level.csv", float_format="%.1f")
    print(per_level.round(1))

    errors = {k[0]: np.bincount(np.abs(preds[k][0] - preds[k][1]), minlength=6) for k in (ce, corn, mse)}
    errors = pd.DataFrame(errors, index=[f"ошибка {i}" for i in range(6)])  # на сколько уровней ошиблась модель
    errors.to_csv(RES / "error_counts.csv")
    print(errors)

    # грубые ошибки (на 2 уровня и больше): по уровням и по разбиениям; ce_median: кросс-энтропия с правилом выбора CORN
    keys = {"ce": ce, "ce_median": ("rubert-ce_sentence", "median"), "corn": corn, "mse": mse}
    far = {name: np.abs(preds[k][0] - preds[k][1]) >= 2 for name, k in keys.items()}
    y, _, fold = preds[ce]
    far_level = pd.DataFrame({n: [int(v[y == c].sum()) for c in range(6)] + [int(v.sum())] for n, v in far.items()}, index=LEVELS + ["всего"])
    far_fold = pd.DataFrame({n: [100 * v[fold == k].mean() for k in range(5)] for n, v in far.items()})
    far_level.to_csv(RES / "far_errors_by_level.csv")
    far_fold.to_csv(RES / "far_errors_by_fold.csv", float_format="%.2f")
    print(far_level, far_fold.round(2), sep="\n")

    control = ("rubert-ce-bs4_sentence", "argmax")
    if control in preds:  # батч 4, как в статье, против батча 16 на тех же частях
        for name, key in [("batch 16", ce), ("batch 4", control)]:
            yy, p, f = preds[key]
            print(name, [{m: round(v, 3) for m, v in evaluate(yy[f == k], p[f == k]).items() if m in ("strict_f1_macro", "mae")} for k in np.unique(preds[control][2])])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, key, title in zip(axes, [ce, corn], ["RuBERT, обычная классификация", "RuBERT, CORN (порядок уровней)"]):
        y, p, _ = preds[key]
        cm = confusion_matrix(y, p, normalize="true") * 100
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=80)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", color="white" if cm[i, j] > 45 else "black")
        ax.set(title=title, xticks=range(6), yticks=range(6), xticklabels=LEVELS, yticklabels=LEVELS, xlabel="Предсказание")
    axes[0].set_ylabel("Уровень учебника")
    fig.tight_layout()
    fig.savefig(RES / "confusion.png", dpi=200)
