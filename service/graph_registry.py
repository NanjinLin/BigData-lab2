"""Publish and inspect immutable graph snapshots and registered evaluations."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
import threading
import uuid

from .classification import _save_json, _sha
from .graph_evaluation import evaluate
from .movie_graph import GraphError, MovieGraph, build_snapshot, code_hash, read_json

SNAPSHOT_ID = re.compile(r"kg-[0-9a-f]{20}-[0-9a-f]{8}")


def build(directory, report, notify=lambda _: None):
    root = directory / "graph"
    pending = root / f".building-{uuid.uuid4().hex}"
    pending.mkdir(parents=True)
    db = pending / "graph.sqlite3"
    try:
        summary, validation, test = build_snapshot(directory, report, db, notify)
        version = summary["graph_version"]
        summary["database_sha256"] = _sha(db)
        summary["database_bytes"] = db.stat().st_size
        summary["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        name = f"{version}-{uuid.uuid4().hex[:8]}"
        _save_json(pending / "summary.json", summary)
        destination = root / name
        pending.rename(destination)
        # Publish the validated graph independently so evaluation failure has an explicit state.
        _save_json(root / "active.json", {"snapshot": name, "graph_version": version})
        evaluation = evaluate(MovieGraph(destination / "graph.sqlite3", version), validation, test, notify)
        _save_json(destination / "evaluation.json", evaluation)
        registered = {"graph_version": version, "sha256": _sha(destination / "evaluation.json")}
        _save_json(destination / "evaluation-registration.json", registered)
        return summary, evaluation
    finally:
        if pending.exists():
            for path in pending.iterdir():
                path.unlink()
            pending.rmdir()


class GraphRegistry:
    def __init__(self):
        self.lock = threading.RLock()
        self.cache = {}

    def load(self, directory, report):
        root = directory / "graph"
        with self.lock:
            return self._load(directory, report, root)

    def _load(self, directory, report, root):
        try:
            pointer = read_json(root / "active.json")
            name = pointer.get("snapshot", "")
            if not SNAPSHOT_ID.fullmatch(name):
                raise GraphError("活动图谱登记无效。")
            path = root / name
            manifest = path / "summary.json"
            database = path / "graph.sqlite3"
            summary = read_json(manifest)
            source = summary["source"]
            if (any(report.get(key) != value for key, value in source.items())
                    or summary["graph_version"] != pointer["graph_version"]
                    or not name.startswith(summary["graph_version"] + "-")
                    or summary["implementation_sha256"] != code_hash()
                    or summary["state"] != "completed"
                    or not all(summary["validation"].values())):
                raise GraphError("图谱与当前清洗输入、实现或校验记录不一致，请重新构建。")
            inputs = {directory / item: sha for item, sha in summary["inputs"].items()}
            files = {manifest: _sha(manifest), database: summary["database_sha256"], **inputs}
            signature = tuple((str(file), file.stat().st_size, file.stat().st_mtime_ns, expected)
                              for file, expected in files.items())
            if directory in self.cache and self.cache[directory][0] == signature:
                graph = self.cache[directory][1]
            else:
                if any(_sha(file) != expected for file, expected in files.items()):
                    raise GraphError("图谱数据库或前置数据摘要校验失败，请重新构建。")
                graph = MovieGraph(database, summary["graph_version"])
                self.cache[directory] = (signature, graph)
            eval_path = path / "evaluation.json"
            registration_path = path / "evaluation-registration.json"
            if not registration_path.is_file():
                return path, summary, graph, None
            registration = read_json(registration_path)
            if (registration["graph_version"] != graph.version or registration["sha256"] != _sha(eval_path)):
                raise GraphError("评价结果摘要或图谱版本不一致。")
            evaluation = read_json(eval_path)
            if evaluation["graph_version"] != graph.version or evaluation["state"] != "completed":
                raise GraphError("评价结果与当前图谱不一致。")
            return path, summary, graph, evaluation
        except FileNotFoundError as exc:
            raise GraphError("图谱或前置数据文件缺失，请检查完整净表和迭代二产物后构建。") from exc
        except (OSError, KeyError, TypeError, ValueError, AttributeError, sqlite3.DatabaseError) as exc:
            if isinstance(exc, GraphError):
                raise
            raise GraphError("图谱登记或数据文件无法读取。") from exc
