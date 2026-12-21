"""Feature extraction and bidirectional retrieval without re-ranking."""
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

from .data import Images, NORMALIZE


@torch.no_grad()
def extract(model, data, domain, paths, workers, retrieval=False):
    model.eval()
    device = next(model.parameters()).device
    interpolation = T.InterpolationMode.BICUBIC
    if retrieval:
        interpolation = T.InterpolationMode.BILINEAR if data.wild else T.InterpolationMode.LANCZOS
    transform = T.Compose([T.Resize(data.size, interpolation=interpolation), T.ToTensor(), NORMALIZE])
    loader = DataLoader(Images(paths, [transform]), batch_size=64, num_workers=workers,
                        pin_memory=device.type == "cuda")
    features = []
    for images in loader:
        images = images.to(device)
        f = (model.embed(images, domain) + model.embed(images.flip(3), domain)) / 2
        features.append((F.normalize(f, dim=1) if retrieval else f).cpu())
    return torch.cat(features)


def metrics(query, gallery, chunk=256):
    """Compute CMC, mAP and mINP, skipping queries with no positive gallery image."""
    q, q_ids = query
    g, g_ids = gallery
    scores = []
    ranks = np.array([1, 5, 10, 20])
    for start in range(0, len(q), chunk):
        order = np.argsort(-(q[start:start + chunk] @ g.T), axis=1)
        for pid, indices in zip(q_ids[start:start + chunk], order):
            hits = np.flatnonzero(g_ids[indices] == pid) + 1
            if len(hits):
                ap = (np.arange(1, len(hits) + 1) / hits).mean()
                scores.append([*(hits[0] <= ranks), ap, len(hits) / hits[-1]])
    if not scores:
        raise ValueError("Query and gallery have no identities in common")
    return np.mean(scores, axis=0) * 100


def evaluate(model, data, workers, both=True):
    cache = {}

    def get(domain, split):
        key = (domain, split if data.wild else "test")
        if key not in cache:
            paths, ids = data.split(domain, split)
            features = extract(model, data, domain, paths, workers, retrieval=True)
            cache[key] = features.numpy(), ids
        return cache[key]

    results = []
    for i, direction in enumerate(data.directions):
        result = metrics(get(i, "query"), get(1 - i, "gallery"))
        print(direction, "R1 {:.2f}  R5 {:.2f}  R10 {:.2f}  R20 {:.2f}  "
              "mAP {:.2f}  mINP {:.2f}".format(*result), flush=True)
        results.append(result)
        if not both:
            break
    return np.array(results)
