"""Regression tests for the single-genre tools, independent of Hadoop and LLMs."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import silhouette_samples
from threadpoolctl import threadpool_limits

from service.classification import GENRE_NAMES, _sha
from service.iteration4 import GenreTools, TARGETS, prepare_dataset
from service.iteration4 import kmeans, pca
from service.iteration4.audit import audit_summary, sample_indices
from service.iteration4.dataset import Group, build_profiles, split_users
from service.iteration4.summary import summary_rows


class PolicyTests(unittest.TestCase):
    def test_cutoff_high_threshold_multigenre_and_minimum(self):
        movies = {1: ("A", ("Action", "Drama")), 2: ("B", ("Drama",))}
        rows = ([(1, 1, 4, 40), (1, 2, 5, 15)] + [(1, 2, 3, 30)] * 18
                + [(1, 1, 5, 41)] * 10 + [(2, 1, 4, 10)] * 19 + [(3, 1, 3, 7)] * 20)
        ids, counts, x = build_profiles(rows, [3, 2, 1], movies, 40)
        self.assertEqual(ids.tolist(), [1])
        self.assertEqual(x.shape, (1, 18))
        self.assertEqual(counts.sum(), 3)
        self.assertAlmostEqual(x[0, 0], 1 / 3)
        self.assertAlmostEqual(x[0, GENRE_NAMES.index("Drama")], 2 / 3)

    def test_global_split_and_sampling(self):
        ids = np.arange(1, 104)
        parts = split_users(ids[::-1])
        self.assertEqual(parts, split_users(ids))
        self.assertEqual([len(x) for x in parts.values()], [65, 17, 21])
        self.assertEqual(sorted(sum(parts.values(), [])), ids.tolist())
        self.assertEqual(sample_indices(0), [])
        self.assertEqual(sample_indices(1), [0])
        self.assertEqual(sample_indices(105), [i * 104 // 31 for i in range(32)])
        summary = audit_summary([{"user_id": u, "score": -1, "flag": True} for u in (7, 9)],
                                "score", "flag")
        self.assertEqual(summary["worst_user_id"], 7)

    def test_nearest_neighbor_ties_and_k_tolerance(self):
        ids = np.arange(1, 13)
        actual = pca.top10(np.zeros((12, 18)), ids, np.zeros((1, 18)))
        self.assertEqual(actual.tolist(), [ids[:10].tolist()])
        self.assertEqual(kmeans.select_k({2: 0.2, 3: 0.2 + 5e-13}), 2)
        self.assertEqual(kmeans.select_k({2: 0.2, 3: 0.2 + 2e-12}), 3)
        self.assertEqual([r["genre"] for r in kmeans._preferences(np.ones(18))],
                         list(GENRE_NAMES[:3]))

    def test_pca_uncompressed_fallback_uses_identity(self):
        # The first 12 PCs explain only 12/17 of the variance on these profiles.
        fit = Group(np.arange(18), np.eye(18))
        other = Group(np.arange(18, 21), np.eye(18)[:3])
        report, model, details = pca.evaluate(fit, other, other)
        self.assertEqual(report["dimensions"], 18)
        self.assertEqual(report["test_retention"], 1)
        self.assertEqual(report["test_rmse"], 0)
        self.assertEqual(report["compression_ratio"], 0)
        self.assertEqual(report["audit"]["flagged_count"], 0)
        np.testing.assert_array_equal(model.transform(other.x), other.x)
        self.assertEqual(len(details["neighbors.json"]), 3)

    def test_invalid_cluster_candidates_are_reported(self):
        group = Group(np.arange(20), np.zeros((20, 18)))
        report, model, _ = kmeans.evaluate(group, group, group)
        self.assertEqual(report["status"], "unavailable")
        self.assertIsNone(model)
        self.assertEqual(len(report["candidates"]), 5)
        self.assertTrue(all("reason" in r for r in report["candidates"]))

    def test_summary_preserves_failed_genres_and_rejects_mixed_data(self):
        rows = [dict(genre=g, algorithm="pca", dataset_id="a", split_sha256="b",
                     implementation_sha256="c", versions={}, sizes={}, status="unavailable",
                     reason="无匹配用户", experiment_id=g) for g in TARGETS]
        self.assertEqual(summary_rows(rows)[-1]["reason"], "无匹配用户")
        with self.assertRaises(ValueError):
            summary_rows(rows[:-1])
        rows[1]["dataset_id"] = "different"
        with self.assertRaises(ValueError):
            summary_rows(rows)


class ToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "test-run"
        self.root.mkdir()
        records = []
        for mid, genre in enumerate(("Action", "Comedy", "Drama"), 1):
            records.append(("movies", [str(mid), "Film (2000)", genre]))
        for uid in range(1, 201):
            records.append(("users", [str(uid), "M", "25", "5", "10001"]))
            n = 4 + uid % 10
            for t in range(20):
                movie = 1 if t < n else 2 + uid % 2
                records.append(("ratings", [str(uid), str(movie), "4", str(t)]))
        content = "".join("C\t" + json.dumps({"table": t, "fields": f}) + "\n"
                          for t, f in records).encode()
        (self.root / "cleaned.tsv").write_bytes(content)
        report = dict(task_id=self.root.name, status="completed", clean_data_version="fixture",
                      clean_data_sha256=hashlib.sha256(content).hexdigest(),
                      T1="1970-01-01T00:00:19Z", T2="1970-01-01T00:01:00Z",
                      period_counts={"train": 4000, "validation": 0, "test": 0},
                      cleaning={"tables": {t: {"output": sum(k == t for k, _ in records)}
                                           for t in ("users", "movies", "ratings")}})
        (self.root / "report.json").write_text(json.dumps(report), encoding="utf-8")
        self.tools = GenreTools(self.root)

    def check_artifacts(self, report):
        folder = self.tools.experiments / report["experiment_id"]
        self.assertEqual(report, json.loads((folder / "report.json").read_text(encoding="utf-8")))
        for name, checksum in report["artifacts"].items():
            self.assertEqual(_sha(folder / name), checksum)
        return folder

    def test_filter_after_split_and_snapshot_integrity(self):
        data = prepare_dataset(self.root)
        self.assertEqual(data.split, self.tools.dataset.split)
        for part, group in data.groups("Action").items():
            self.assertEqual(group.ids.tolist(), sorted(u for u in data.split[part] if u % 10))
        with self.assertRaises(ValueError):
            self.tools.evaluate_genre_pca(["Action", "Comedy"])
        (data.path / "split_manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            prepare_dataset(self.root)

    def test_refuse_stale_clean_data_and_keep_failure_report(self):
        for func in (self.tools.evaluate_genre_pca, self.tools.evaluate_genre_kmeans):
            report = func("Horror")
            self.check_artifacts(report)
            self.assertEqual(report["status"], "unavailable")
            self.assertTrue(report["reason"])
        (self.root / "cleaned.tsv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            prepare_dataset(self.root)

    def test_pca_fit_only_all_candidates_and_repeatability(self):
        report = self.tools.evaluate_genre_pca("Action")
        folder = self.check_artifacts(report)
        self.assertEqual([c["dimensions"] for c in report["candidates"]], list(pca.DIMENSIONS))
        self.assertEqual(report["dimensions"], 2)
        groups = self.tools.dataset.groups("Action")
        np.testing.assert_allclose(joblib.load(folder / "model.joblib").mean_, groups["fit"].x.mean(0))
        self.assertEqual(len(json.loads((folder / "neighbors.json").read_text())), len(groups["test"]))
        again = self.tools.evaluate_genre_pca("Action")
        self.assertNotEqual(report["experiment_id"], again["experiment_id"])
        self.assertEqual(report["audit"], again["audit"])
        self.assertEqual(report["candidates"], again["candidates"])

    def test_kmeans_test_audit_uses_full_population(self):
        report = self.tools.evaluate_genre_kmeans("Action")
        folder = self.check_artifacts(report)
        self.assertEqual(len(report["candidates"]), 5)
        groups = self.tools.dataset.groups("Action")
        test = groups["test"]
        self.assertGreater(len(test), 32)
        model = joblib.load(folder / "model.joblib")
        self.assertEqual(model.n_init, 20)
        with threadpool_limits(limits=1):
            labels = model.predict(test.x)
            scores = silhouette_samples(test.x, labels)
        self.assertAlmostEqual(report["test_silhouette"], scores.mean())
        self.assertEqual(sum(c["test_count"] for c in report["clusters"]), len(test))
        expected = ((test.x - model.cluster_centers_[labels]) ** 2).sum(axis=1).mean()
        self.assertAlmostEqual(report["mean_squared_distance"], expected)
        for sample, idx in zip(report["audit"]["samples"], sample_indices(len(test))):
            self.assertEqual(sample["user_id"], test.ids[idx])
            self.assertAlmostEqual(sample["silhouette"], scores[idx])
        self.assertEqual(report["audit"]["sample_size"], 32)
