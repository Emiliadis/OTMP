"""Per-domain k-reciprocal encoding (Zhong et al., CVPR 2017) and DBSCAN."""
import faiss
import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.cluster import DBSCAN
from torch.nn import functional as F


def reciprocal(rank, i, size):
    neighbors = rank[i, :size + 1]
    return neighbors[(rank[neighbors, :size + 1] == i).any(axis=1)]


def jaccard(features, k1=30, k2=6):
    """Use sparse neighborhood weights and materialize one distance matrix."""
    n = len(features)
    x = np.ascontiguousarray(features.numpy(), dtype=np.float32)
    index = faiss.IndexFlatL2(x.shape[1])
    index.add(x)
    _, rank = index.search(x, min(k1, n))
    half = [reciprocal(rank, i, round(k1 / 2)) for i in range(n)]
    indptr, columns, values = [0], [], []
    for i in range(n):
        neighbors = reciprocal(rank, i, k1)
        expanded = [neighbors]
        for j in neighbors:
            overlap = len(np.intersect1d(half[j], neighbors, assume_unique=True))
            if overlap > 2 * len(half[j]) / 3:
                expanded.append(half[j])
        ids = np.unique(np.concatenate(expanded))
        dist = 2 - 2 * (features[i:i + 1] @ features[ids].t())
        values.extend(F.softmax(-dist, dim=1)[0].tolist())
        columns.extend(ids)
        indptr.append(len(values))

    weights = csr_matrix((values, columns, indptr), shape=(n, n), dtype=np.float32)
    if k2 > 1:
        k = min(k2, n)
        neighbors = csr_matrix((np.full(n * k, 1 / k, dtype=np.float32),
                                rank[:, :k].ravel(), np.arange(0, n * k + 1, k)),
                               shape=(n, n))
        weights = (neighbors @ weights).tocsr()
    weights.sort_indices()
    inverted = weights.tocsc()
    distance = np.empty((n, n), dtype=np.float32)
    for i in range(n):
        common = np.zeros(n, dtype=np.float32)
        for pos in range(weights.indptr[i], weights.indptr[i + 1]):
            j = weights.indices[pos]
            block = slice(inverted.indptr[j], inverted.indptr[j + 1])
            common[inverted.indices[block]] += np.minimum(weights.data[pos], inverted.data[block])
        distance[i] = 1 - common / (2 - common)
    return np.maximum(distance, 0, out=distance)


def cluster(features, radius):
    labels = DBSCAN(eps=radius, min_samples=4, metric="precomputed",
                    n_jobs=-1).fit_predict(jaccard(features))
    count = int(labels.max()) + 1
    if not count:
        raise RuntimeError("DBSCAN found no clusters. Check input images and initialization.")
    centers = torch.stack([features[labels == k].mean(0) for k in range(count)])
    return labels, F.normalize(centers, dim=1)
