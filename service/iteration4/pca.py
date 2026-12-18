"""Select PCA dimensionality using validation queries against the fit-only library."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.preprocessing import FunctionTransformer

from .audit import audit_summary

DIMENSIONS = (2, 4, 6, 8, 10, 12)


def top10(library, ids, queries):
    # Stable ordering on the ID-sorted library also handles ties at rank 10.
    result = np.empty((len(queries), 10), dtype=ids.dtype)
    for start in range(0, len(queries), 128):
        block = slice(start, start + 128)
        distances = cdist(queries[block], library, metric="euclidean")
        result[block] = ids[np.argsort(distances, axis=1, kind="stable")[:, :10]]
    return result


def _measure(model, fit, queries, original):
    reduced = model.transform(queries)
    neighbors = top10(model.transform(fit.x), fit.ids, reduced)
    retained = (original[:, :, None] == neighbors[:, None, :]).any(axis=2).sum(axis=1)
    rmse = np.sqrt(np.mean((queries - model.inverse_transform(reduced)) ** 2))
    return float(retained.sum() / (len(queries) * 10)), float(rmse), neighbors, retained


def evaluate(fit, validation, test):
    if len(fit) < 10 or not len(validation) or not len(test):
        raise ValueError("Top-10 检索要求至少 10 名拟合用户，且验证和测试集均非空。")
    if not np.any(fit.x != fit.x[0]):
        raise ValueError("拟合画像完全相同，无法计算 PCA 解释方差比。")

    baseline = top10(fit.x, fit.ids, validation.x)
    candidates = []
    chosen = None
    for d in DIMENSIONS:
        if d > len(fit):
            candidates.append({"dimensions": d, "reason": "拟合样本数小于候选维数。"})
            continue
        model = PCA(n_components=d, svd_solver="full").fit(fit.x)
        variance = float(model.explained_variance_ratio_.sum())
        retention, rmse, _, _ = _measure(model, fit, validation.x, baseline)
        passed = variance >= 0.8 and retention >= 0.8
        candidates.append({"dimensions": d, "explained_variance_ratio": variance,
                           "validation_retention": retention, "validation_rmse": rmse,
                           "qualified": passed})
        if passed and chosen is None:
            chosen = model

    if chosen is None:
        # No projection or rotation when we keep the original 18 features.
        chosen = FunctionTransformer(validate=True).fit(fit.x)
        d = 18
    else:
        d = chosen.n_components
    original = top10(fit.x, fit.ids, test.x)
    retention, rmse, projected, retained = _measure(chosen, fit, test.x, original)
    records = [{"user_id": int(uid), "original": a.tolist(), "projected": b.tolist(),
                "retained": int(n), "fallback_candidate": int(n) < 8}
               for uid, a, b, n in zip(test.ids, original, projected, retained)]
    report = {
        "candidates": candidates, "dimensions": d, "compression_ratio": 1 - d / 18,
        "selection": "保留原始画像，候选维数未同时达标" if d == 18 else "满足双 80% 阈值的最小维数",
        "test_retention": retention, "test_rmse": rmse,
        "acceptance": "通过" if retention >= 0.8 else "需复核",
        "audit": audit_summary(records, "retained", "fallback_candidate"),
    }
    return report, chosen, {"neighbors.json": records}
