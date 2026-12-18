"""Train-only and provenance-checked MovieLens graph snapshots."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

from . import classification, preferences
from .classification import _cutoffs, _load_clean, _sha

PROJECTION = {"liked_rating": 4, "min_common_users": 5, "shrinkage": 10, "neighbors": 24}
PROFILE_FILES = ("profiles.json", "kmeans.json", "dbscan.json", "pca.json", "truncated_svd.json")
ATTRIBUTES_NOTE = "用户人口属性由用户自愿填写且未经核验。迭代三的排序和社区算法不使用人口属性。"


class GraphError(ValueError):
    def __init__(self, message, state="unavailable"):
        super().__init__(message)
        self.state = state


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def code_hash():
    digest = hashlib.sha256()
    for name in ("movie_graph.py", "graph_algorithms.py", "graph_evaluation.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def prerequisites(directory, report):
    """Resolve only the active iteration-two reports and their verified artifacts."""
    cls = classification.training_report(directory, report)
    pref = preferences.training_report(directory, report)
    if (cls.get("status") != "completed" or cls.get("task_id") != report["task_id"]
            or cls["source"].get("rule_version") != report.get("rule_version")
            or cls["source"].get("task_id") != report["task_id"]):
        raise GraphError("迭代二分类报告与清洗任务不一致。")
    experiment = cls.get("experiment_id", "")
    if not re.fullmatch(r"cls-[0-9a-f]{20}", experiment):
        raise GraphError("分类实验版本无效。")
    paths = ["report.json", "cleaned.tsv", "classification/report.json", "preferences/report.json"]
    for algorithm, model in cls["models"].items():
        name = f"models/{experiment}/{algorithm}.joblib"
        path = directory / "classification" / name
        if name != model["model_file"] or _sha(path) != model["model_sha256"]:
            raise GraphError(f"分类模型 {algorithm} 校验失败。")
        paths.append(f"classification/{name}")
    artifacts = {}
    for name in PROFILE_FILES:
        artifacts[name] = preferences.artifact(directory, pref, name)
        paths.append(f"preferences/{pref['experiment_id']}/{name}")
    snapshot = {name: _sha(directory / name) for name in paths}
    expected = {"cleaned.tsv": report["clean_data_sha256"]}
    expected.update({f"preferences/{pref['experiment_id']}/{name}": pref["artifacts"][name]["sha256"]
                     for name in PROFILE_FILES})
    expected.update({f"classification/{m['model_file']}": m["model_sha256"] for m in cls["models"].values()})
    if (any(snapshot[name] != value for name, value in expected.items())
            or read_json(directory / "report.json") != report
            or read_json(directory / "classification/report.json") != cls
            or read_json(directory / "preferences/report.json") != pref):
        raise GraphError("读取前置数据期间版本发生变化，请重试。")
    return cls, pref, artifacts, snapshot


def projection(incidence):
    """Symmetric union of each movie's top train-only co-like cosine neighbors."""
    import numpy as np
    from scipy.sparse import csr_matrix
    common = (incidence.T @ incidence).tocsr()
    norms = np.sqrt(common.diagonal())
    sources, destinations, weights = [], [], []
    for i in range(common.shape[0]):
        start, end = common.indptr[i:i+2]
        indices, support = common.indices[start:end], common.data[start:end]
        keep = (indices != i) & (support >= PROJECTION["min_common_users"])
        indices, support = indices[keep], support[keep]
        scores = support / (norms[i] * norms[indices]) * support / (support + PROJECTION["shrinkage"])
        take = np.lexsort((indices, -scores))[:PROJECTION["neighbors"]]
        sources.extend([i] * len(take))
        destinations.extend(indices[take])
        weights.extend(scores[take])
    selected = csr_matrix((weights, (sources, destinations)), shape=common.shape)
    selected = selected.maximum(selected.T).tocoo()
    return [(int(i), int(j), float(w), int(common[i, j]))
            for i, j, w in zip(selected.row, selected.col, selected.data) if i < j]


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE source (id INTEGER PRIMARY KEY, path TEXT, kind TEXT, cutoff TEXT, version TEXT);
CREATE TABLE user (id INTEGER PRIMARY KEY, gender TEXT, age INTEGER, occupation INTEGER, source INTEGER REFERENCES source);
CREATE TABLE movie (id INTEGER PRIMARY KEY, title TEXT, year INTEGER, source INTEGER REFERENCES source);
CREATE TABLE genre (name TEXT PRIMARY KEY, source INTEGER REFERENCES source);
CREATE TABLE rating (user INTEGER REFERENCES user, movie INTEGER REFERENCES movie, rating INTEGER CHECK(rating BETWEEN 1 AND 5),
                     timestamp INTEGER CHECK(timestamp <= {cutoff}), source INTEGER REFERENCES source, PRIMARY KEY(user,movie)) WITHOUT ROWID;
CREATE TABLE movie_genre (movie INTEGER REFERENCES movie, genre TEXT REFERENCES genre, source INTEGER REFERENCES source,
                          PRIMARY KEY(movie,genre)) WITHOUT ROWID;
CREATE TABLE user_analysis (user INTEGER REFERENCES user, kind TEXT, value TEXT, source INTEGER REFERENCES source,
                            PRIMARY KEY(user,kind)) WITHOUT ROWID;
CREATE TABLE movie_edge (a INTEGER REFERENCES movie, b INTEGER REFERENCES movie, weight REAL CHECK(weight > 0),
                         support INTEGER CHECK(support >= 5), source INTEGER REFERENCES source, CHECK(a < b),
                         PRIMARY KEY(a,b)) WITHOUT ROWID;
CREATE TABLE graph_version (version TEXT PRIMARY KEY);
"""


def build_snapshot(directory, report, database, notify):
    import numpy as np
    from scipy.sparse import csr_matrix
    notify("verify_inputs")
    started = time.perf_counter()
    cls, pref, artifacts, hashes = prerequisites(directory, report)
    rows, users, movies = _load_clean(directory, report)
    t1, t2 = _cutoffs(report)
    train, validation, test = [], [], []
    for row in rows:
        stamp = row[3]
        (train if stamp <= t1 else validation if stamp <= t2 else test).append(row)
    expected = {k: len(v) for k, v in zip(("train", "validation", "test"), (train, validation, test))}
    if expected != report.get("period_counts") or expected != pref.get("split_counts") or expected != cls.get("split_counts"):
        raise GraphError("三期评分数量与前两轮报告不一致。")
    if not train or not validation or not test:
        raise GraphError("训练、验证与测试三个期间均须有评分。")
    uid = {value: i for i, value in enumerate(sorted({row[0] for row in train}))}
    mid = {value: i for i, value in enumerate(sorted({row[1] for row in train}))}
    liked = [(uid[u], mid[m]) for u, m, rating, _ in train if rating >= PROJECTION["liked_rating"]]
    x, y = zip(*liked) if liked else ([], [])
    incidence = csr_matrix((np.ones(len(liked)), (x, y)), shape=(len(uid), len(mid)))
    notify("build_projection")
    edges = projection(incidence)
    genres = sorted({genre for m in mid for genre in movies[m][1]})
    identity = {"inputs": hashes, "implementation_sha256": code_hash(), "projection": PROJECTION,
                "source": preferences._source(report), "classification_experiment": cls["experiment_id"],
                "preferences_experiment": pref["experiment_id"]}
    version = "kg-" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    sources = [
        (1, "cleaned.tsv / users.dat", "fact", report["T1"], report["clean_data_version"]),
        (2, "cleaned.tsv / movies.dat", "fact", report["T1"], report["clean_data_version"]),
        (3, "cleaned.tsv / ratings.dat", "fact", report["T1"], report["clean_data_version"]),
        (4, "训练评分共喜欢投影", "derived", report["T1"], version),
    ]
    counts = Counter()
    ids = list(mid)
    train_counts = Counter(row[0] for row in train)
    profile_ids = set()
    notify("write_and_validate_graph")
    with closing(sqlite3.connect(database)) as db, db:
        db.executescript(SCHEMA.format(cutoff=t1))
        db.execute("INSERT INTO graph_version VALUES (?)", (version,))
        db.executemany("INSERT INTO source VALUES (?,?,?,?,?)", sources)
        db.executemany("INSERT INTO user VALUES (?,?,?,?,1)", ((u, *users[u]) for u in uid))
        db.executemany("INSERT INTO movie VALUES (?,?,?,2)", ((m, movies[m][0], movies[m][2]) for m in mid))
        db.executemany("INSERT INTO genre VALUES (?,2)", ((g,) for g in genres))
        db.executemany("INSERT INTO rating VALUES (?,?,?,?,3)", train)
        db.executemany("INSERT INTO movie_genre VALUES (?,?,2)", ((m, g) for m in mid for g in movies[m][1]))
        db.executemany("INSERT INTO movie_edge VALUES (?,?,?,?,4)", ((ids[a], ids[b], w, n) for a, b, w, n in edges))
        for i, (name, artifact) in enumerate(artifacts.items(), start=5):
            kind = name.removesuffix(".json")
            if "source" in artifact and artifact["source"] != identity["source"]:
                raise GraphError(f"{name} 数据版本不一致。")
            if kind == "profiles" and artifact["profile_cutoff"] != report["T1"]:
                raise GraphError("画像训练截止时间不一致。")
            members = {item["user_id"] for item in artifact["users"]}
            if kind == "profiles":
                profile_ids = members
                if len(profile_ids) != pref["eligible_users"]:
                    raise GraphError("画像覆盖数量与报告不一致。")
            if (members != profile_ids or not members <= uid.keys() or len(members) != len(artifact["users"])
                    or any("train_rating_count" in item and item["train_rating_count"] != train_counts[item["user_id"]]
                           for item in artifact["users"])):
                raise GraphError(f"{name} 用户或历史数量校验失败。")
            origin = (i, f"preferences/{pref['experiment_id']}/{name}", "derived", report["T1"], pref["experiment_id"])
            db.execute("INSERT INTO source VALUES (?,?,?,?,?)", origin)
            sources.append(origin)
            db.executemany("INSERT INTO user_analysis VALUES (?,?,?,?)",
                           ((item["user_id"], kind, json.dumps(item, allow_nan=False), i) for item in artifact["users"]))
            counts[kind] = len(members)
        checks = {"sqlite_integrity": db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
                  "foreign_keys": db.execute("PRAGMA foreign_key_check").fetchone() is None,
                  "rating_count": db.execute("SELECT COUNT(*) FROM rating").fetchone()[0] == expected["train"],
                  "all_events_within_T1": db.execute("SELECT MAX(timestamp) FROM rating").fetchone()[0] <= t1,
                  "analysis_coverage": all(n == len(profile_ids) for n in counts.values()),
                  "input_hashes": True}
        if not all(checks.values()):
            raise GraphError("图谱完整性校验失败。")
    summary = {
        "state": "completed", "graph_version": version, **identity, "validation": checks,
        "entities": {"users": len(uid), "movies": len(mid), "genres": len(genres)},
        "relationships": {"ratings": len(train), "movie_genres": sum(len(movies[m][1]) for m in mid),
                          "user_analysis": sum(counts.values()), "projected_movie_edges": len(edges)},
        "coverage": {"all_clean_users": len(users), "all_clean_movies": len(movies), "analysis_users": dict(counts),
                     "users_without_profile": len(uid) - len(profile_ids), "movies_missing_genre": sum(not movies[m][1] for m in mid),
                     "movies_isolated_in_projection": len(mid) - len({i for a, b, _, _ in edges for i in (a, b)})},
        "anomalies": {"users_without_training_ratings": len(users) - len(uid),
                      "movies_without_training_ratings": len(movies) - len(mid),
                      "movies_without_known_genres": sum(not movies[m][1] for m in mid),
                      "missing_user_attributes": sum(any(value is None for value in users[u]) for u in uid),
                      "failed_integrity_checks": []},
        "splits": expected, "sources": [dict(zip(("id", "path", "kind", "cutoff", "version"), s)) for s in sources],
        "iteration2": {"classification_models": cls["models"], "profile_parameters": pref["parameters"],
                       "profile_artifact": sources[4][1]},
        "attribute_note": ATTRIBUTES_NOTE, "build_seconds": round(time.perf_counter() - started, 4),
    }
    return summary, validation, test


class MovieGraph:
    def __init__(self, database, version):
        from collections import defaultdict
        import numpy as np
        from scipy.sparse import csr_matrix
        self.version = version
        self.users, self.by_movie, self.genres = {}, defaultdict(list), defaultdict(set)
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("SELECT version FROM graph_version").fetchone() != (version,):
                raise GraphError("图谱数据库与登记版本不符。")
            self.ids, titles = zip(*db.execute("SELECT id,title FROM movie ORDER BY id").fetchall())
            self.titles = dict(zip(self.ids, titles))
            self.indices = {mid: i for i, mid in enumerate(self.ids)}
            self.users = {uid: {} for (uid,) in db.execute("SELECT id FROM user")}
            for uid, mid, rating, stamp in db.execute("SELECT user,movie,rating,timestamp FROM rating"):
                self.users[uid][mid] = (rating, stamp)
                if rating >= PROJECTION["liked_rating"]:
                    self.by_movie[mid].append(uid)
            for mid, genre in db.execute("SELECT movie,genre FROM movie_genre"):
                self.genres[mid].add(genre)
            self.topics = sorted({g for genres in self.genres.values() for g in genres})
            self.genre_matrix = np.array([[g in self.genres[m] for g in self.topics] for m in self.ids], dtype=float)
            self.normalized_genres = self.genre_matrix / np.maximum(1, np.linalg.norm(self.genre_matrix, axis=1))[:, None]
            edges = db.execute("SELECT a,b,weight,support FROM movie_edge ORDER BY a,b").fetchall()
        self.edges = {(a, b): (weight, support) for a, b, weight, support in edges}
        first = [self.indices[a] for a, b, w, n in edges]
        second = [self.indices[b] for a, b, w, n in edges]
        weights = [w for a, b, w, n in edges]
        self.matrix = csr_matrix((weights + weights, (first + second, second + first)), shape=(len(self.ids), len(self.ids)))
        self.degrees = np.asarray(self.matrix.sum(axis=1)).ravel()

    def film(self, movie):
        return {"movie_id": movie, "title": self.titles[movie], "genres": sorted(self.genres[movie])}

    def liked(self, user):
        return {m: rating for m, (rating, _) in self.users[user].items() if rating >= PROJECTION["liked_rating"]}

    def rating_evidence(self, user, movie):
        rating, stamp = self.users[user][movie]
        return {"user_id": user, "movie_id": movie, "rating": rating, "timestamp": stamp, "source_id": 3}
