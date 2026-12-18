"""Frozen T1 high-rating profiles. Split people once, then filter by genre."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from ..classification import GENRE_NAMES, _cutoffs, _load_clean, _sha

TARGETS = ("Action", "Adventure", "Animation", "Comedy", "Crime", "Drama",
           "Horror", "Romance", "Sci-Fi", "Thriller")
PARTS = ("fit", "validation", "test")
POLICY = {"version": "genre-high-share-v1", "features": list(GENRE_NAMES),
          "min_history": 20, "high_score": 4, "min_genre_high": 5,
          "denominator": "sum of high-rating genre counts", "standardize": False,
          "rng": "numpy.RandomState", "seed": 42, "split_percent": [64, 80]}
FILES = ("user_ids.json", "profiles_18d.npy", "genre_counts.npy", "split_manifest.json")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),
                    encoding="utf-8")


def build_profiles(rows, users, movies, cutoff):
    history, high = Counter(), Counter()
    counts = defaultdict(Counter)
    for uid, mid, score, timestamp in rows:
        if timestamp > cutoff:
            continue
        history[uid] += 1
        if score >= POLICY["high_score"]:
            high[uid] += 1
            counts[uid].update(movies[mid][1])
    ids = sorted(u for u in users if history[u] >= POLICY["min_history"] and high[u])
    if not ids:
        raise ValueError("截至 T1 没有满足评分次数及高分要求的用户。")
    matrix = np.array([[counts[u][g] for g in GENRE_NAMES] for u in ids], dtype=np.int64)
    totals = matrix.sum(axis=1, keepdims=True)
    if (totals == 0).any():
        raise ValueError("有符合条件的用户全部高分电影均缺失有效类型，无法计算画像占比。")
    return np.asarray(ids), matrix, matrix / totals


def split_users(ids):
    shuffled = np.random.RandomState(POLICY["seed"]).permutation(np.sort(ids))
    cuts = [len(ids) * percent // 100 for percent in POLICY["split_percent"]]
    return {name: part.tolist() for name, part in zip(PARTS, np.split(shuffled, cuts))}


@dataclass(frozen=True)
class Group:
    ids: np.ndarray
    x: np.ndarray

    def __len__(self):
        return len(self.ids)


@dataclass(frozen=True)
class Dataset:
    path: Path
    metadata: dict
    ids: np.ndarray
    counts: np.ndarray
    profiles: np.ndarray
    split: dict

    def groups(self, genre):
        if genre not in TARGETS:
            raise ValueError("每次仅接受一个实验指定的电影类型。")
        eligible = self.counts[:, GENRE_NAMES.index(genre)] >= POLICY["min_genre_high"]
        result = {}
        for part in PARTS:
            # The ID axis is sorted, so distance ties are resolved by user ID.
            mask = eligible & np.isin(self.ids, self.split[part])
            result[part] = Group(self.ids[mask], self.profiles[mask])
        return result


def prepare_dataset(directory: Path) -> Dataset:
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if (report.get("status") != "completed" or report.get("task_id") != directory.name
            or not report.get("clean_data_version") or not report.get("clean_data_sha256")):
        raise ValueError("需要与任务目录匹配的已完成清洗报告及数据版本。")
    t1, t2 = _cutoffs(report)
    source = {k: report.get(k) for k in ("task_id", "clean_data_version", "clean_data_sha256",
                                         "rule_version", "rule_sha256", "T1", "T2", "period_counts")}
    source["tables"] = report["cleaning"]["tables"]
    identity = {"source": source, "policy": POLICY}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    root = directory / "iteration4" / "dataset" / key
    if not root.exists():
        rows, users, movies = _load_clean(directory, report)
        periods = Counter("train" if t <= t1 else "validation" if t <= t2 else "test"
                          for _, _, _, t in rows)
        if any(periods[p] != report["period_counts"].get(p) for p in ("train", "validation", "test")):
            raise ValueError("时间切分样本量与清洗报告不一致。")
        ids, counts, profiles = build_profiles(rows, users, movies, t1)
        split = split_users(ids)
        root.parent.mkdir(parents=True, exist_ok=True)
        # Publish the entire snapshot at once, even if two tools start together.
        stage = root.with_name(f".{key}-{uuid4().hex}")
        stage.mkdir()
        try:
            write_json(stage / FILES[0], ids.tolist())
            np.save(stage / FILES[1], profiles)
            np.save(stage / FILES[2], counts)
            write_json(stage / FILES[3], split)
            write_json(stage / "metadata.json", {
                **identity, "dataset_id": key, "eligible_users": len(ids),
                "excluded_users": len(users) - len(ids),
                "sizes": {p: len(split[p]) for p in PARTS},
                "sha256": {name: _sha(stage / name) for name in FILES}})
            try:
                stage.rename(root)
            except OSError:
                if not root.is_dir():
                    raise
        finally:
            if stage.exists():
                for name in (*FILES, "metadata.json"):
                    (stage / name).unlink(missing_ok=True)
                stage.rmdir()
    elif _sha(directory / "cleaned.tsv") != source["clean_data_sha256"]:
        raise ValueError("净表 SHA-256 与清洗报告不一致。")

    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if (metadata["dataset_id"] != key or metadata["source"] != source or metadata["policy"] != POLICY
            or any(_sha(root / name) != metadata["sha256"][name] for name in FILES)):
        raise ValueError("画像快照或划分清单校验失败。")
    ids = np.asarray(json.loads((root / FILES[0]).read_text(encoding="utf-8")))
    profiles = np.load(root / FILES[1], allow_pickle=False)
    counts = np.load(root / FILES[2], allow_pickle=False)
    split = json.loads((root / FILES[3]).read_text(encoding="utf-8"))
    if split != split_users(ids):
        raise ValueError("用户划分不符合固定种子和全局划分规则。")
    for array in (ids, profiles, counts):
        array.setflags(write=False)
    return Dataset(root, metadata, ids, counts, profiles, split)
