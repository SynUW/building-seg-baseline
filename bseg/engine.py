"""Loss, inference and evaluation loops shared by train.py and evaluate.py."""
import torch
import torch.nn.functional as F

from bseg.imio import IGNORE
from bseg.metrics import BinaryConfusion


def bce_dice_loss(logits, target):
    """Masked BCE + soft Dice on the building class. logits: Bx1xHxW, target: BxHxW."""
    logits = logits[:, 0].float()
    valid = (target != IGNORE).float()
    t = (target == 1).float()
    bce = (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
    p = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * valid).sum() + 1)
    return bce + dice


@torch.no_grad()
def predict_probs(model, img, tta=False):
    """Building probability Bx HxW. tta averages the 8 dihedral transforms."""
    if not tta:
        return torch.sigmoid(model(img)[:, 0].float())
    acc = 0
    for k in range(4):
        for flip in (False, True):
            x = torch.rot90(img, k, dims=(2, 3))
            x = torch.flip(x, dims=(3,)) if flip else x
            y = torch.sigmoid(model(x).float())
            y = torch.flip(y, dims=(3,)) if flip else y
            acc = acc + torch.rot90(y, -k, dims=(2, 3))
    return acc[:, 0] / 8


@torch.no_grad()
def evaluate(model, loader, device, amp=True, tta=False, threshold=0.5, on_batch=None):
    model.eval()
    conf = BinaryConfusion()
    for img, mask, names in loader:
        img, mask = img.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            prob = predict_probs(model, img, tta)
        pred = (prob > threshold).long()
        conf.update(pred, mask)
        if on_batch is not None:
            on_batch(img, mask, prob, pred, names)
    return conf
