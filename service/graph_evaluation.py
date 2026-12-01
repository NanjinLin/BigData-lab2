"""Select defaults with validation only, then register independent held-out metrics."""
from __future__ import annotations

from collections import defaultdict
import platform
import random

from . import graph_algorithms as alg
from .movie_graph import GraphError

K = 10
USER_LIMIT = 400
WALK = {"tolerance": 1e-9, "max_iter": 400}
CANDIDATES = {
    "content_based": [{"rating_power": power} for power in (0, 1, 2)],
    "item_item_cf": [{"similarity_power": power} for power in (0.5, 1, 2)],
    "graph_kmeans": [{"clusters": n, "seed": 42, "n_init": 5} for n in (6, 10, 14)],
    "louvain": [{"resolution": r, "seed": 42} for r in (0.7, 1.0, 1.4)],
    "pagerank": [{**WALK, "alpha": alpha} for alpha in (0.75, 0.85, 0.95)],
    "topic_pagerank": [{**WALK, "alpha": alpha} for alpha in (0.75, 0.85, 0.95)],
}
RATIONALE = {
    "content_based": "对训练历史中高分电影的类型向量求加权中心，与候选的类型向量比较余弦相似度。",
    "item_item_cf": "沿电影共喜欢边聚合目标用户训练期高分历史，比较协同信号与类型信号。",
    "graph_kmeans": "在 L2 归一化的加权邻接行向量上聚类，比较共享邻居特征对社区的划分。",
    "louvain": "通过局部移动和聚合最大化加权模块度，比较直接依据边权发现的社区。",
    "pagerank": "以全图连接节点均匀重启，分析电影在共喜欢网络中的全局重要性。",
    "topic_pagerank": "改变随机游走重启分布，分析电影相对于训练类型、电影或用户历史的结构关联。",
}


def evaluation_users(graph, rows):
    relevant = defaultdict(set)
    for uid, mid, rating, _ in rows:
        if (rating >= 4 and uid in graph.users and mid in graph.indices and mid not in graph.users[uid]
                and len(graph.liked(uid)) >= alg.MIN_LIKES):
            relevant[uid].add(mid)
    ids = sorted(relevant)
    sample = sorted(random.Random(42).sample(ids, min(USER_LIMIT, len(ids))))
    return {u: relevant[u] for u in sample}, len(ids)


def score_configuration(graph, algorithm, params, users):
    import numpy as np
    resources = {}
    category = alg.TOOLS[algorithm][0]
    if category == "community":
        _, _, labels, resources = alg.partition(graph, algorithm, params)
    if algorithm == "pagerank":
        global_scores, resources = alg.pagerank(graph, params)
    if algorithm == "topic_pagerank":
        topic_scores = {genre: alg.topic_pagerank(graph, params, alg.genre_seeds(graph, genre))[0]
                        for genre in graph.topics if any(graph.degrees[graph.indices[m]] > 0
                                                        for m in alg.genre_seeds(graph, genre))}
    metrics, seen = [], set()
    for user, relevant in users.items():
        if category == "recommendation":
            scores = alg.RECOMMENDERS[algorithm](graph, user, params)
        elif category == "community":
            scores = alg.community_affinity(graph, user, labels)
        elif algorithm == "pagerank":
            scores = global_scores
        else:
            scores = topic_scores.get(alg.top_genre(graph, user), np.zeros(len(graph.ids)))
        top = [m for m, _ in alg.ranking(graph, scores, K, excluded=graph.users[user])]
        seen.update(top)
        metrics.append(alg.ranking_metrics(top, relevant, K))
    p, r, n = np.mean(metrics, axis=0)
    return {"precision_at_10": float(p), "recall_at_10": float(r), "ndcg_at_10": float(n),
            "catalog_coverage": len(seen) / len(graph.ids), "evaluated_users": len(users), **resources}


def evaluate(graph, validation, test, notify):
    import networkx
    import numpy
    import scipy
    import sklearn
    from threadpoolctl import threadpool_limits
    valid, n_valid = evaluation_users(graph, validation)
    if not valid:
        raise GraphError("验证期没有满足评价条件的用户。", "not_completed")
    selected = {}
    with threadpool_limits(limits=1):
        for algorithm, configs in CANDIDATES.items():
            notify(f"validation_{algorithm}")
            candidates = []
            for params in configs:
                outcome, cost = alg.timed(score_configuration, graph, algorithm, params, valid)
                candidates.append({"parameters": params, "metrics": outcome, "resources": cost})
            choice = max(candidates, key=lambda item: item["metrics"]["ndcg_at_10"])
            selected[algorithm] = {"parameters": choice["parameters"], "validation": choice["metrics"],
                                   "candidates": candidates, "rationale": RATIONALE[algorithm],
                                   "version": f"{graph.version}:{algorithm}"}
        # The test rows are consumed for evaluation only after every default is fixed.
        heldout, n_heldout = evaluation_users(graph, test)
        if not heldout:
            raise GraphError("测试期没有满足评价条件的用户。", "not_completed")
        for algorithm, item in selected.items():
            notify(f"test_{algorithm}")
            item["test"], item["test_resources"] = alg.timed(score_configuration, graph, algorithm,
                                                             item["parameters"], heldout)
    return {"graph_version": graph.version, "state": "completed", "algorithms": selected,
            "library_versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                                 "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                                 "networkx": networkx.__version__},
            "policy": {"k": K, "rating_threshold": 4, "seed": 42, "sample_cap": USER_LIMIT,
                       "eligible_validation_users": n_valid, "eligible_test_users": n_heldout,
                       "selection": "每种算法独立最大化验证 NDCG@10，平局采用候选顺序中的第一项。",
                       "pool": "只评估有至少 2 部训练高分电影和至少 1 部对应期间新高分电影的图谱用户。候选是图谱全部电影，排除该用户训练期已评分电影。两期分别固定随机抽样，聚合指标按用户等权。",
                       "community_proxy": "按训练高分电影对每个社区投票，用社区票数排序候选，作为外部关联指标。同时报告投影上的模块度等内部结构指标。",
                       "link_proxy": "全局 PageRank 对所有人共用，主题敏感 PageRank 以用户训练历史最常见类型作为评价主题。排序指标仅用于该离线评价。"}}
