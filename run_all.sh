#!/bin/sh
# Полный запуск всех экспериментов (на Apple M4 около 4,5 часа)
set -e
PY=${PY:-python}
$PY src/train_baselines.py
$PY src/train_transformer.py --loss ce
$PY src/train_transformer.py --loss corn
$PY src/train_transformer.py --loss mse
$PY src/train_transformer.py --loss ce --split topic
$PY src/train_transformer.py --loss ce --batch_size 4 --folds 2
$PY src/evaluate.py
