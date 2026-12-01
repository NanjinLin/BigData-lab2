"""Six independent algorithm implementations operating on one MovieGraph."""
from __future__ import annotations

from collections import Counter
import math
import time

from .movie_graph import GraphError

TOOLS = {
    "content_based": ("recommendation", "基于内容的推荐"),
    "item_item_cf": ("recommendation", "Item-Item 协同过滤"),
    "graph_kmeans": ("community", "节点相似度 K-Means"),
    "louvain": ("community", "Louvain 模块度最大化"),
    "pagerank": ("link", "PageRank"),
    "topic_pagerank": ("link", "主题敏感 PageRank"),
}
MIN_LIKES = 2


def content_based(graph, user, params):
    import numpy as np
    likes = graph.liked(user)
    ids = [graph.indices[m] for m in likes]
    weights = np.asarray(list(likes.values()), dtype=float) ** params["rating_power"]
    vectors = graph.normalized_genres[ids]
    profile = weights @ vectors
    length = np.linalg.norm(profile)
    return graph.normalized_genres @ (profile / length if length else profile)


def item_item_cf(graph, user, params):
    import numpy as np
    likes = graph.liked(user)
    history = np.zeros(len(graph.ids))
    for movie, rating in likes.items():
        history[graph.indices[movie]] = rating - 3
    # Bounded normalizer keeps scores comparable within a user and rewards multiple neighbors.
    return graph.matrix.power(params["similarity_power"]) @ history / max(1, history.sum())


RECOMMENDERS = {"content_based": content_based, "item_item_cf": item_item_cf}


def ranking(graph, scores, k, *, excluded=(), allowed=None):
    import numpy as np
    take = scores.copy()
    for movie in excluded:
        if movie in graph.indices:
            take[graph.indices[movie]] = 0
    if allowed is not None:
        take[~np.isin(graph.ids, list(allowed))] = 0
    indices = np.lexsort((graph.ids, -take))[:k]
    return [(graph.ids[i], float(take[i])) for i in indices if take[i] > 0]


def recommendation_evidence(graph, algorithm, user, movie):
    likes = graph.liked(user)
    if algorithm == "content_based":
        overlap = [(m, sorted(graph.genres[m] & graph.genres[movie])) for m in likes]
        overlap = sorted(((m, genres) for m, genres in overlap if genres),
                         key=lambda t: (-len(t[1]), -likes[t[0]], t[0]))
        return [{"kind": "shared_genres", "history": graph.film(m), "rating": graph.rating_evidence(user, m),
                 "shared_genres": genres, "genre_source_id": 2} for m, genres in overlap[:3]]
    edges = [(m, graph.edges[tuple(sorted((m, movie)))]) for m in likes
             if tuple(sorted((m, movie))) in graph.edges]
    edges.sort(key=lambda t: (-t[1][0], t[0]))
    return [{"kind": "co_liked", "history": graph.film(m), "rating": graph.rating_evidence(user, m),
             "movie_similarity": weight, "common_training_users": support, "projection_source_id": 4,
             "co_like_examples": [[graph.rating_evidence(uid, m), graph.rating_evidence(uid, movie)]
                                  for uid in sorted(set(graph.by_movie[m]) & set(graph.by_movie[movie]))[:2]]}
            for m, (weight, support) in edges[:3]]


def network(graph, selected=None):
    import networkx as nx
    active = set(graph.ids if selected is None else selected)
    return nx.Graph((a, b, {"weight": w}) for (a, b), (w, _) in graph.edges.items() if a in active and b in active)


def graph_kmeans(graph, params, selected=None, structure=None):
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import normalize
    from threadpoolctl import threadpool_limits
    structure = structure if structure is not None else network(graph, selected)
    ids = sorted(structure)
    if len(ids) < params["clusters"]:
        raise GraphError("有效连接节点少于 K-Means 的社区数。", "insufficient_connections")
    indices = [graph.indices[m] for m in ids]
    features = normalize(graph.matrix[indices][:, indices])
    with threadpool_limits(limits=1):
        labels = KMeans(n_clusters=params["clusters"], n_init=5, random_state=42).fit_predict(features)
    return [set(m for m, label in zip(ids, labels) if label == c) for c in np.unique(labels)]


def louvain(graph, params, selected=None, structure=None):
    import networkx as nx
    structure = structure if structure is not None else network(graph, selected)
    if not structure:
        raise GraphError("指定范围没有有效电影投影边。", "insufficient_connections")
    return nx.community.louvain_communities(structure, weight="weight", resolution=params["resolution"], seed=42)


COMMUNITIES = {"graph_kmeans": graph_kmeans, "louvain": louvain}


def partition(graph, algorithm, params, selected=None):
    import networkx as nx
    structure = network(graph, selected)
    groups = sorted(COMMUNITIES[algorithm](graph, params, selected, structure),
                    key=lambda group: (-len(group), min(group)))
    labels = {movie: i + 1 for i, group in enumerate(groups) for movie in group}
    scoped = len(graph.ids) if selected is None else len(selected)
    stats = {"scope_nodes": scoped, "connected_nodes": len(structure), "isolated_nodes": scoped - len(structure),
             "edges": structure.number_of_edges(), "connected_components": nx.number_connected_components(structure),
             "density": nx.density(structure), "communities": len(groups),
             "modularity": nx.community.modularity(structure, groups, weight="weight"),
             "within_edge_share": sum(labels[a] == labels[b] for a, b in structure.edges) / structure.number_of_edges()}
    return structure, groups, labels, stats


def community_detail(graph, structure, group, label):
    edges = structure.subgraph(group)
    genres = Counter(g for movie in sorted(group) for g in sorted(graph.genres[movie]))
    featured = sorted(group, key=lambda m: (-edges.degree(m, weight="weight"), m))[:6]
    return {"community": label, "size": len(group), "internal_edges": edges.number_of_edges(),
            "genres": dict(genres.most_common(5)), "representatives": [graph.film(m) for m in featured]}


def subgraph(graph, movies, labels=None):
    ordered = sorted(set(movies))
    keep = set(ordered)
    return {"nodes": [{**graph.film(m), "community": labels.get(m) if labels else None} for m in ordered],
            "edges": [{"from": a, "to": b, "weight": weight, "common_training_users": support, "source_id": 4}
                      for (a, b), (weight, support) in graph.edges.items() if a in keep and b in keep]}


def walk(graph, params, seeds=None):
    import numpy as np
    active = graph.degrees > 0
    if not active.any():
        raise GraphError("电影投影没有有效连接。", "insufficient_connections")
    teleport = active.astype(float)
    if seeds is not None:
        teleport = np.zeros(len(graph.ids))
        for movie in seeds:
            i = graph.indices[movie]
            if active[i]:
                teleport[i] += 1
        if not teleport.any():
            raise GraphError("指定电影、用户或主题没有有效连接。", "insufficient_connections")
    teleport /= teleport.sum()
    alpha = params["alpha"]
    inv = np.divide(1, graph.degrees, out=np.zeros_like(graph.degrees), where=active)
    score = teleport.copy()
    for step in range(1, params["max_iter"] + 1):
        updated = alpha * (graph.matrix @ (score * inv)) + (1 - alpha) * teleport
        residual = float(np.abs(updated - score).sum())
        score = updated
        if residual < params["tolerance"]:
            break
    if residual >= params["tolerance"]:
        raise GraphError("PageRank 迭代未达到收敛阈值。", "not_completed")
    return score, {"iterations": step, "l1_residual": residual, "score_sum": float(score.sum()),
                   "scored_nodes": int((score > 0).sum())}


def pagerank(graph, params):
    return walk(graph, params)


def topic_pagerank(graph, params, seeds):
    return walk(graph, params, seeds)


def community_affinity(graph, user, labels):
    import numpy as np
    counts = Counter(labels.get(movie) for movie in graph.liked(user))
    counts.pop(None, None)
    return np.asarray([counts.get(labels.get(mid), 0) for mid in graph.ids], dtype=float)


def timed(call, *args, **kwargs):
    start = time.perf_counter()
    value = call(*args, **kwargs)
    return value, {"seconds": round(time.perf_counter() - start, 6)}


def overlap(left, right):
    a = {entry["movie_id"] for entry in left}
    b = {entry["movie_id"] for entry in right}
    return {"shared_movies": sorted(a & b), "jaccard": len(a & b) / len(a | b) if a or b else None}


def top_genre(graph, user):
    counts = Counter(genre for mid in graph.liked(user) for genre in sorted(graph.genres[mid]))
    return min(counts, key=lambda genre: (-counts[genre], genre)) if counts else None


def genre_seeds(graph, genre):
    return [mid for mid in graph.ids if genre in graph.genres[mid]]


def graph_bytes(graph):
    return sum(array.nbytes for array in (graph.matrix.data, graph.matrix.indices, graph.matrix.indptr,
                                          graph.genre_matrix, graph.normalized_genres))


def ranking_metrics(predictions, matched, k):
    hits = [1 if mid in matched else 0 for mid in predictions]
    dcg = sum(value / math.log2(i + 2) for i, value in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(matched), k)))
    return sum(hits) / k, sum(hits) / len(matched), dcg / ideal
