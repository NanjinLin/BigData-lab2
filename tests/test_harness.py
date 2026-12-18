"""No API credentials or external requests needed for these harness tests."""
import json
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from service.agent import DataGovernanceAgent
from service.app import create_server
from service.harness.acceptance import check_trace
from service.harness.experiments import Experiments, compare
from service.harness.runner import COLUMNS, Session, TASKS, default_prompt, verify_answer
from service.harness.runtime import ProgramError, execute
from service.harness.usage import read_usage, totals
from service.iteration4.summary import summary_row
from service.model import ModelError
from service.tasks import TaskError


def program(name):
    return f"""const table: Summary[] = [];
    for (const g of genres) {{
        const report = await tools.{name}({{genre:g}});
        table.push(summarize(report));
    }}
    return table;"""


def fake_report(algorithm, genre):
    return {"experiment_id": f"{algorithm}-{genre}", "algorithm": algorithm, "genre": genre,
            "sizes": {"fit": 50, "validation": 20, "test": 20}, "status": "completed",
            "dimensions": 8, "test_retention": .81232, "compression_ratio": .555556,
            "test_rmse": .012345, "acceptance": "通过", "k": 2, "validation_silhouette": .45,
            "test_silhouette": .431, "mean_squared_distance": .01234, "artifacts": {},
            "audit": {"flagged_count": 4, "sample_size": 20, "samples": ["full-only"]}}


class FixtureTools:
    def __init__(self, folder=None):
        self.dataset = SimpleNamespace(metadata={"dataset_id": "test", "sha256": {"split_manifest.json": "digest"},
                                                 "source": {"clean_data_version": "v1"}})
        self.version = "fake"
        if folder:
            self.experiments = folder / "iteration4" / "experiments"

    def _run(self, algorithm, genre):
        report = fake_report(algorithm, genre)
        if hasattr(self, "experiments"):
            folder = self.experiments / report["experiment_id"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return report

    def evaluate_genre_pca(self, genre):
        return self._run("pca", genre)

    def evaluate_genre_kmeans(self, genre):
        return self._run("kmeans", genre)


class FixtureModel:
    configured = True
    api_key = "test-secret-only"
    model = "test-responses"

    def __init__(self, task, chunk=10):
        self.requests = []
        self.algorithm, self.genres = TASKS[task]
        self.chunk = chunk

    def create(self, **kwargs):
        self.requests.append(kwargs)
        name = kwargs["tools"][0]["name"]
        feedback = [json.loads(e["output"]) for e in kwargs["input"] if e.get("type") == "function_call_output"]
        ptc = name == "run_typescript"
        if kwargs["tool_choice"] == "none":
            rows = feedback[-1] if ptc else [summary_row(r) for r in feedback]
            answer = {"rows": [[r["genre"], *(r[k] for k in COLUMNS[self.algorithm])] for r in rows],
                      "analysis": "已核对各类指标。"}
            output = [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}]
        else:
            args = ([{"source": program("evaluate_genre_"+self.algorithm)}] if ptc else
                    [{"genre": g} for g in self.genres[len(feedback):len(feedback)+self.chunk]])
            output = [{"type": "function_call", "name": name, "call_id": f"call-{len(feedback)+i}",
                       "arguments": json.dumps(a)} for i, a in enumerate(args)]
        size = len(json.dumps(kwargs["input"]))
        return {"output": output, "model": self.model,
                "usage": {"input_tokens": size, "output_tokens": 40, "total_tokens": size+40}}


class RuntimeTests(unittest.TestCase):
    def test_preflight_rejects_invalid_programs_before_any_real_evaluation(self):
        invoked = []
        good = program("evaluate_genre_pca")
        for source in ["while(true) {}", "return process.env;", "return [fetch('x')];",
                       good.replace("of genres", "of ['Action']"), good.replace("of genres", "in genres"),
                       good.replace("of genres", "of ['Action','Action']"), good.replace("pca", "kmeans"),
                       good.replace("summarize(report)", "report"), good.replace("return table", "return []"),
                       good.replace("return table", "process.exit();return table"), " " * 8300]:
            with self.subTest(source=source[:40]), self.assertRaises(ProgramError):
                execute(source, "evaluate_genre_pca", ("Action", "Drama"), invoked.append, summary_row)
        self.assertEqual(invoked, [])

    def test_single_invocation_and_loop(self):
        for source in [program("evaluate_genre_kmeans"),
                       'return [summarize(await tools.evaluate_genre_kmeans({genre: "Action"}))];']:
            rows = execute(source, "evaluate_genre_kmeans", ("Action",),
                           FixtureTools().evaluate_genre_kmeans, summary_row)
            self.assertEqual(rows[0]["k"], 2)
            self.assertNotIn("samples", rows[0])

    def test_missing_counts_never_treated_as_zero(self):
        for obj in (None, {}, {"input_tokens": 4, "output_tokens": 2, "total_tokens": 5},
                    {"input_tokens": True, "output_tokens": 2, "total_tokens": 3}):
            self.assertIsNone(read_usage({"usage": obj}))
        usage = totals([{"kind": "model", "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}},
                        {"kind": "model", "usage": None}])
        self.assertEqual(usage["measured_requests"], 1)
        self.assertIsNone(usage["total_tokens"])


class HarnessTests(unittest.TestCase):
    def test_acceptance_rejects_changed_usage_feedback_and_answer(self):
        for mode in ("standard", "ptc"):
            result = Session(FixtureModel("2.2"), FixtureTools(), "2.2", "test", mode, lambda _: None).run()
            record = {"task": "2.2", "results": {mode: result}}
            info = check_trace(record, mode)
            self.assertEqual(info["feedback_count"], 10 if mode == "standard" else 1)
            feedback = next(e for e in result["events"] if e["kind"] == "feedback")
            for target, changes in [(result["usage"], {"total_tokens": 1}), (feedback, {"bytes": 0}),
                                    (feedback, {"call_id": "changed"}), (result, {"answer": "{}"})]:
                with self.subTest(mode=mode, changes=changes), patch.dict(target, changes):
                    with self.assertRaises(TaskError):
                        check_trace(record, mode)

    def test_chart_pairs_exclude_other_snapshots_and_prioritize_selection(self):
        service = Experiments(SimpleNamespace(task_users={}))
        active = {"id": "chosen", "task_id": "demo", "mode": "both", "state": "completed", "task": "2.2",
                  "model": "model", "parameters": {}, "dataset_id": "snapshot", "started_at": "date",
                  "implementation_sha256": "version", "split_sha256": "split",
                  "comparison": {"saving_ratio": .5},
                  "results": {mode: {"rows": [], "usage": {"total_tokens": total}}
                              for mode, total in (("standard", 20), ("ptc", 10))}}
        history = [{**active, "id": "newer"}, {**active, "task": "2.1", "model": "other"},
                   {**active, "task": "2.1", "dataset_id": "other"},
                   {**active, "task": "3.1", "comparison": {"saving_ratio": None}},
                   {**active, "task": "3.2", "id": "another"}]
        with patch.object(service, "get", return_value=active), patch.object(service, "_folder", return_value=Path(".")), \
                patch.object(service, "_recent", return_value=history):
            pairs = service.charts("demo", "chosen")["pairs"]
        self.assertEqual(set(pairs), {"2.2", "3.2"})
        self.assertEqual(pairs["2.2"]["id"], "chosen")
        self.assertEqual(pairs["3.2"]["ptc"], 10)

    def test_all_tasks_separate_histories_exact_counts_and_payloads(self):
        for task, (_, genres) in TASKS.items():
            model = FixtureModel(task, chunk=3)
            for mode in ("standard", "ptc"):
                model.requests.clear()
                run = Session(model, FixtureTools(), task, default_prompt(task), mode, lambda _: None)
                result = run.run()
                self.assertTrue(result["verified"])
                self.assertEqual(model.requests[0]["input"], [{"role": "user", "content": default_prompt(task)}])
                usage = result["usage"]
                self.assertEqual(usage["business_calls"], len(genres))
                self.assertEqual(usage["model_requests"], 2 if mode == "ptc" else (len(genres)+2)//3 + 1)
                self.assertEqual(usage["output_tokens"], 40 * len(model.requests))
                self.assertEqual(usage["total_tokens"], usage["input_tokens"] + usage["output_tokens"])
                self.assertEqual([r["genre"] for r in result["rows"]], list(genres))
                self.assertEqual("full-only" in json.dumps(model.requests[-1]), mode == "standard")
                self.assertNotIn(model.api_key, json.dumps(result))

    def test_bad_program_can_be_corrected_once_and_all_requests_count(self):
        model = FixtureModel("2.1")
        original = model.create
        def first_bad(**kwargs):
            data = original(**kwargs)
            if len(model.requests) == 1:
                data["output"][0]["arguments"] = '{"source":"invalid"}'
            return data
        model.create = first_bad
        result = Session(model, FixtureTools(), "2.1", "test", "ptc", lambda _: None).run()
        self.assertTrue(result["verified"])
        self.assertEqual(result["usage"]["model_requests"], 3)
        self.assertEqual(result["usage"]["business_calls"], 1)
        self.assertEqual(result["usage"]["program_calls"], 2)
        info = check_trace({"task": "2.1", "results": {"ptc": result}}, "ptc")
        self.assertEqual(info["feedback_count"], 1)
        self.assertEqual(info["usage"]["model_requests"], 3)

    def test_model_failure_and_rejected_rows(self):
        model = FixtureModel("2.1")
        with patch.object(model, "create", side_effect=ModelError("offline")):
            result = Session(model, FixtureTools(), "2.1", "test", "standard", lambda _: None).run()
        self.assertEqual(result["state"], "failed")
        self.assertEqual(result["usage"]["model_requests"], 1)
        self.assertIsNone(result["usage"]["total_tokens"])
        rows = [summary_row(fake_report("pca","Action"))]
        text = json.dumps({"rows":[["Action",8,.999,.0123,"通过",4]], "analysis":"incorrect"})
        self.assertFalse(verify_answer(text, rows, "pca")[0])

    def test_savings_blocked_on_mismatch_or_incomplete_usage(self):
        sessions = [Session(FixtureModel("3.1"), FixtureTools(), "3.1", "test", mode, lambda _: None)
                    for mode in ("standard", "ptc")]
        for s in sessions:
            s.run()
        with patch("service.harness.experiments._evidence", side_effect=[[], [1]]):
            self.assertIsNone(compare(sessions)["saving_ratio"])
        with patch("service.harness.experiments._evidence", return_value=[]):
            sessions[0].result["usage"]["total_tokens"] = None
            self.assertIsNone(compare(sessions)["saving_ratio"])

    def test_http_pair_and_reload(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp, patch("service.harness.experiments.GenreTools", FixtureTools):
            root = Path(tmp)
            folder = root / "runs" / "demo"
            folder.mkdir(parents=True)
            (folder / "report.json").write_text('{"task_id":"demo","status":"completed"}')
            (folder / "cleaned.tsv").touch()
            model = FixtureModel("2.2")
            server = create_server(root, port=0, agent=DataGovernanceAgent(model))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/api/tasks/demo/experiments"
                req = Request(url, data=b'{"task":"2.2","mode":"both"}',
                              headers={"Content-Type":"application/json"})
                with urlopen(req) as stream:
                    uid = json.load(stream)["id"]
                for _ in range(100):
                    with urlopen(url+"/"+uid) as stream:
                        record = json.load(stream)
                    if record["state"] != "running":
                        break
                    time.sleep(.03)
                self.assertEqual(record["state"], "completed")
                self.assertTrue(record["comparison"]["consistent"])
                self.assertGreater(record["comparison"]["saving_ratio"], 0)
                self.assertNotIn(model.api_key, json.dumps(record))
                with urlopen(url) as stream:
                    self.assertEqual(json.load(stream)["history"][0]["id"], uid)
                before = len(model.requests)
                with urlopen(url+"/"+uid+"/charts") as stream:
                    charts = json.load(stream)
                self.assertEqual(charts["pairs"]["2.2"]["id"], uid)
                self.assertEqual(len(model.requests), before)
                self.assertTrue(all("error" in detail for detail in charts["details"].values()))
                for selected, reason in [(uid, "缺少可比"), ("changed", "总览记录已变化")]:
                    req = Request(url+"/"+uid+"/report", headers={"Content-Type":"application/json"},
                                  data=json.dumps({"pairs":{"2.2":selected}}).encode())
                    with self.assertRaises(HTTPError) as err:
                        urlopen(req)
                    self.assertEqual(err.exception.code, 422)
                    self.assertIn(reason, json.load(err.exception)["error"])
                self.assertEqual(len(model.requests), before)
            finally:
                server.shutdown()
                server.server_close()
