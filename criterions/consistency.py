import torch
from torch.nn import functional as F

from criterions.cross_entropy import ce_loss


def consistency_loss(logits, targets, name='ce', mask=None):
    assert name in ['ce', 'mse']
    if name == 'mse':
        probs = torch.softmax(logits, dim=-1)
        loss = F.mse_loss(probs, targets, reduction='none').mean(dim=1)
    else:
        loss = ce_loss(logits, targets, reduction='none')

    if mask is not None:
        # mask must not be boolean type
        loss = loss * mask

    return loss.mean()

