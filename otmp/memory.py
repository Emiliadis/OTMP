"""In-domain contrastive learning and Domain-Preserving Proxy Learning (DPP)."""
import torch
from torch import nn
from torch.nn import functional as F


class _Lookup(torch.autograd.Function):
    """Differentiate through the queries and update only their original slots."""

    @staticmethod
    def forward(ctx, queries, slots, bank, momentum, update):
        ctx.save_for_backward(queries, slots)
        ctx.bank, ctx.momentum, ctx.update = bank, momentum, update
        return queries @ bank.t()

    @staticmethod
    def backward(ctx, grad):
        queries, slots = ctx.saved_tensors
        bank, m = ctx.bank, ctx.momentum
        grad_queries = grad @ bank
        if ctx.update == "sequential":
            for x, k in zip(queries, slots.tolist()):
                bank[k] = F.normalize(m * bank[k] + (1 - m) * x, dim=0)
        else:
            for k in slots.unique().tolist():
                group = queries[slots == k]
                hard = group[(group @ bank[k]).argmin()]
                if ctx.update == "hybrid":
                    # Select the hardest sample before updating the mean bank.
                    j = k + len(bank) // 2
                    bank[j] = F.normalize(m * bank[j] + (1 - m) * hard, dim=0)
                    value = group.mean(0)
                else:
                    value = hard
                bank[k] = F.normalize(m * bank[k] + (1 - m) * value, dim=0)
        return grad_queries, None, None, None, None


def multi_positive_loss(scores, slots, labels, budget=50):
    """All same-label proxies are positives. Fill remaining slots with hard negatives."""
    positive = labels[slots, None] == labels[None, :]
    k = min(scores.shape[1], max(budget, int(positive.sum(1).max())))
    order = scores.detach().masked_fill(positive, float("inf")).topk(k, dim=1).indices
    candidates = scores.gather(1, order)
    mask = positive.gather(1, order)
    if k > budget:
        # An unusually large positive set must not evict the query's own proxy.
        extra = torch.arange(k, device=scores.device)[None, :] >= budget
        candidates = candidates.masked_fill(extra & ~mask, float("-inf"))
    log_prob = F.log_softmax(candidates, dim=1).masked_fill(~mask, 0)
    return -(log_prob.sum(1) / mask.sum(1)).mean()


class Memory(nn.Module):
    def __init__(self, centers, temperature, update="hybrid", labels=None):
        super().__init__()
        self.temperature = temperature
        self.update = update
        self.momentum = 0.1 if update == "hybrid" else 0.2
        self.register_buffer("labels", labels)
        self.register_buffer("bank", centers.repeat(2 if update == "hybrid" else 1, 1))

    def forward(self, features, slots):
        queries = F.normalize(features.float(), dim=1)
        scores = _Lookup.apply(queries, slots, self.bank, self.momentum, self.update)
        scores = scores / self.temperature
        if self.update != "hybrid":
            return F.cross_entropy(scores, slots)
        mean, hard = scores.chunk(2, dim=1)
        if self.labels is None:
            return 0.5 * (F.cross_entropy(hard, slots)
                          + F.relu(F.cross_entropy(mean, slots) - 0.2))
        return 0.5 * (multi_positive_loss(mean, slots, self.labels)
                      + multi_positive_loss(hard, slots, self.labels))
