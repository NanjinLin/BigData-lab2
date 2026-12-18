"""Select a fit-only K-means model by full-validation silhouette."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

from ..classification import GENRE_NAMES
from .audit import audit_summary

PARAMETERS = {"init": "k-means++", "random_state": 42, "n_init": 20, "max_iter": 300,
              "tol": 1e-4, "algorithm": "lloyd"}


def select_k(scores):
    best = max(scores.values())
    return min(k for k, score in scores.items() if best - score <= 1e-12)


def _preferences(center):
    ranked = sorted(zip(GENRE_NAMES, center), key=lambda pair: (-pair[1], pair[0]))
    return [{"genre": genre, "weight": float(value)} for genre, value in ranked[:3]]


def _valid(labels):
    return 2 <= len(np.unique(labels)) < len(labels)


def evaluate(fit, validation, test):
    if not len(fit) or not len(validation) or not len(test):
        raise ValueError("聚类要求拟合、验证和测试集均非空。")
    models, scores, candidates = {}, {}, []
    distinct = len(np.unique(fit.x, axis=0))
    for k in range(2, 7):
        item = {"k": k}
        candidates.append(item)
        if distinct < k:
            item["reason"] = "不同拟合画像数少于 K。"
            continue
        model = KMeans(n_clusters=k, **PARAMETERS).fit(fit.x)
        labels = model.predict(validation.x)
        if len(np.unique(model.labels_)) != k or not _valid(labels):
            item["reason"] = "拟合簇数不足或验证集轮廓系数无定义。"
            continue
        scores[k] = float(silhouette_score(validation.x, labels, metric="euclidean"))
        item["validation_silhouette"] = scores[k]
        models[k] = model
    report = {"parameters": PARAMETERS, "candidates": candidates}
    if not scores:
        return {**report, "status": "unavailable", "reason": "没有有效的候选 K。"}, None, {}

    k = select_k(scores)
    model = models[k]
    predicted = model.predict(test.x)
    distances = np.linalg.norm(test.x - model.cluster_centers_[predicted], axis=1)
    sizes = np.bincount(predicted, minlength=k)
    clusters = [{"cluster": label, "test_count": int(size), "test_share": float(size / len(test)),
                 "top_genres": _preferences(model.cluster_centers_[label])}
                for label, size in enumerate(sizes)]
    assignments = {name: [{"user_id": int(uid), "cluster": int(label)}
                          for uid, label in zip(group.ids, labels)]
                   for name, group, labels in (("fit", fit, model.labels_),
                                               ("validation", validation, model.predict(validation.x)),
                                               ("test", test, predicted))}
    details = {"assignments.json": assignments}
    report.update(k=k, validation_silhouette=scores[k], clusters=clusters,
                  mean_squared_distance=float(np.mean(distances ** 2)))
    if not _valid(predicted):
        return {**report, "status": "unavailable",
                "reason": "测试集有效簇数不满足 2 ≤ 簇数 < 样本数，无法计算轮廓系数及核查。"}, model, details

    values = silhouette_samples(test.x, predicted, metric="euclidean")
    for item, distance, value in zip(assignments["test"], distances, values):
        item.update(distance=float(distance), silhouette=float(value), needs_review=bool(value < 0))
    report.update(test_silhouette=float(values.mean()),
                  audit=audit_summary(assignments["test"], "silhouette", "needs_review"))
    return report, model, details
