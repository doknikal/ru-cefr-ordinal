"""Дообучение энкодера на 5 разбиениях. Пример: python src/train_transformer.py --loss corn"""
import argparse
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from data import ROOT, SEED, get_folds, load_data
from losses import N_OUTPUTS, compute_loss, to_scores

MODELS = {"rubert": "DeepPavlov/rubert-base-cased"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_fold(args, texts, y, train_idx, test_idx, device, seed):
    set_seed(seed)
    name = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=N_OUTPUTS[args.loss], dtype=torch.float32
    ).to(device)
    # веса обратно пропорциональны частоте класса в обучающей части, как в статье
    counts = np.bincount(y[train_idx], minlength=6)
    weights = torch.tensor(len(train_idx) / (6 * counts), dtype=torch.float32, device=device)

    def collate(idx):
        batch = tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=128, return_tensors="pt")
        return batch.to(device), torch.tensor(y[idx], device=device)

    loader = DataLoader(train_idx.tolist(), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for batch, target in loader:
            loss = compute_loss(args.loss, model(**batch).logits, target, weights)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
        print(f"  эпоха {epoch + 1}: train loss {total / len(loader):.4f}", flush=True)
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(test_idx), 64):
            batch, _ = collate(test_idx[s : s + 64])
            out.append(to_scores(args.loss, model(**batch).logits).cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="rubert")
    parser.add_argument("--loss", choices=N_OUTPUTS, default="ce")
    parser.add_argument("--split", choices=["sentence", "topic", "random"], default="sentence")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--folds", type=int, default=5, help="сколько частей из пяти посчитать")
    parser.add_argument("--limit", type=int, default=0, help="короткий прогон на части данных")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    df = load_data()
    if args.limit:
        df = df.sample(args.limit, random_state=SEED).reset_index(drop=True)
    texts, y = df["text"].tolist(), df["label"].to_numpy()
    fold = get_folds(df, args.split)
    scores = np.full((len(df), 1 if args.loss == "mse" else 6), np.nan)
    for k in range(args.folds):
        start = time.time()
        print(f"{args.model} {args.loss} {args.split}, часть {k + 1}/5", flush=True)
        train_idx, test_idx = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        scores[test_idx] = run_fold(args, texts, y, train_idx, test_idx, device, SEED + k)
        print(f"  {(time.time() - start) / 60:.1f} мин", flush=True)
    if not args.limit:
        batch = "" if args.batch_size == 16 else f"-bs{args.batch_size}"
        np.savez(ROOT / "results" / f"{args.model}-{args.loss}{batch}_{args.split}.npz", scores=scores, fold=fold, y=y)
