"""Bind one immutable dataset to the two single-genre business tools."""
from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from ..classification import _now, _sha
from . import kmeans, pca
from .dataset import prepare_dataset, write_json


class GenreTools:
    def __init__(self, directory: Path):
        self.dataset = prepare_dataset(directory)
        self.experiments = Path(directory) / "iteration4" / "experiments"
        files = sorted(Path(__file__).parent.glob("*.py"))
        self.version = hashlib.sha256("".join(_sha(p) for p in files).encode()).hexdigest()

    def evaluate_genre_pca(self, genre: str) -> dict:
        return self._run("pca", genre, pca.evaluate)

    def evaluate_genre_kmeans(self, genre: str) -> dict:
        return self._run("kmeans", genre, kmeans.evaluate)

    def _run(self, algorithm, genre, evaluate):
        groups = self.dataset.groups(genre)
        experiment = f"{algorithm}-{genre}-{uuid.uuid4().hex[:12]}"
        output = self.experiments / experiment
        output.mkdir(parents=True)
        metadata = self.dataset.metadata
        report = {"experiment_id": experiment, "algorithm": algorithm, "genre": genre,
                  "dataset_id": metadata["dataset_id"], "task_id": metadata["source"]["task_id"],
                  "split_sha256": metadata["sha256"]["split_manifest.json"],
                  "implementation_sha256": self.version, "started_at": _now(),
                  "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__,
                               "scipy": scipy.__version__},
                  "sizes": {part: len(group) for part, group in groups.items()},
                  "status": "completed"}
        try:
            with threadpool_limits(limits=1):
                metrics, model, details = evaluate(**groups)
        except (ValueError, np.linalg.LinAlgError) as error:
            metrics, model, details = {"status": "unavailable", "reason": str(error)}, None, {}
        report.update(metrics)
        if model is not None:
            joblib.dump(model, output / "model.joblib", compress=3)
        for filename, records in details.items():
            write_json(output / filename, records)
        if "audit" in report:
            write_json(output / "audit.json", report["audit"])
        report["artifacts"] = {p.name: _sha(p) for p in sorted(output.iterdir())}
        report["finished_at"] = _now()
        write_json(output / "report.json", report)
        return report
