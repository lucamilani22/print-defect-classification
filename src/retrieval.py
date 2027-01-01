"""Frozen-feature retrieval on unit-normalized embeddings."""
import numpy as np


def normalize(features):
    features = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("Expected finite, nonzero embeddings")
    return features / norms


def predict(reference, labels, queries, method, beta):
    classes, indices = np.unique(labels, return_inverse=True)
    reference = normalize(reference)
    queries = normalize(queries)
    if method == "prototype":
        centers = [reference[indices == i].mean(axis=0) for i in range(len(classes))]
        return classes[(queries @ normalize(centers).T).argmax(axis=1)]
    similarity = queries @ reference.T
    if method == "nearest":
        return np.asarray(labels)[similarity.argmax(axis=1)]
    if method != "zip" or not np.isfinite(beta) or beta <= 0:
        raise ValueError("Choose nearest, prototype, or zip with positive finite beta")
    weights = np.exp(-beta * (1 - similarity))
    return classes[(weights @ np.eye(len(classes))[indices]).argmax(axis=1)]
