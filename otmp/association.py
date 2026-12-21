"""Optimal Transport-Guided Association (OTGA)."""
import math

import numpy as np
import torch


@torch.no_grad()
def sinkhorn(cost, epsilon=0.03, steps=200, tolerance=1e-8):
    """Balanced entropic transport. Rows are night, columns are day."""
    rows, cols = cost.shape
    if min(rows, cols) < 1 or epsilon <= 0:
        raise ValueError("Transport needs two nonempty domains and positive epsilon")
    kernel = -cost.float() / epsilon
    u, v = kernel.new_zeros(rows), kernel.new_zeros(cols)
    for _ in range(steps):
        previous = u
        u = -math.log(rows) - torch.logsumexp(kernel + v[None, :], dim=1)
        v = -math.log(cols) - torch.logsumexp(kernel + u[:, None], dim=0)
        if (u - previous).abs().max().item() < tolerance:
            break
    return (kernel + u[:, None] + v[None, :]).exp()


@torch.no_grad()
def associate(day, night, rho, epsilon=0.03):
    """Return one global label per normalized cluster center, day first."""
    if not 0 < rho <= 1:
        raise ValueError("rho must be in (0, 1]")
    cosine = night @ day.t()
    plan = sinkhorn(1 - cosine, epsilon)
    conditional = plan / plan.sum(1, keepdim=True)
    target = conditional.argmax(1)
    rows = torch.arange(len(night), device=night.device)
    # Rank the decoded pairs by cosine, breaking ties by night cluster index.
    quality = cosine[rows, target].cpu().numpy()
    order = np.argsort(-quality, kind="stable")
    keep = torch.as_tensor(order[:math.ceil(rho * len(night))], device=night.device)
    labels = torch.arange(len(day) + len(night), device=night.device)
    # Rejected clusters retain unique labels. No capacity limit on a day label.
    labels[len(day) + keep] = target[keep]
    return labels
