"""Три функции потерь с одинаковыми весами классов и способы получить уровень из выхода модели."""
import torch
import torch.nn.functional as F

N_CLASSES = 6
N_OUTPUTS = {"ce": N_CLASSES, "mse": 1, "corn": N_CLASSES - 1}


def compute_loss(kind, logits, y, class_weights):
    w = class_weights[y]
    if kind == "ce":  # обычная классификация, порядок уровней не учитывается
        per_item = F.cross_entropy(logits, y, reduction="none")
    elif kind == "mse":  # уровень как число 0..5
        per_item = (logits.squeeze(-1) - y.float()) ** 2
    else:  # CORN: K-1 условных вопросов «уровень выше k, если он уже выше k-1?»
        k = torch.arange(N_CLASSES - 1, device=y.device)
        target = (y[:, None] > k).float()
        mask = (y[:, None] >= k).float()
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        per_item = (bce * mask).sum(1)
    return (per_item * w).sum() / w.sum()


def to_scores(kind, logits):
    """ce, corn -> вероятности шести уровней; mse -> одно число."""
    if kind == "ce":
        return logits.softmax(-1)
    if kind == "mse":
        return logits
    greater = torch.sigmoid(logits).cumprod(1)  # P(y > k)
    ones, zeros = torch.ones_like(greater[:, :1]), torch.zeros_like(greater[:, :1])
    greater = torch.cat([ones, greater, zeros], 1)
    return greater[:, :-1] - greater[:, 1:]
