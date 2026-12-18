"""Run each pair with a captured model client, one dataset and two empty histories."""
from __future__ import annotations

import json
import logging
import re
import threading
import uuid

from ..classification import _sha
from ..iteration4 import GenreTools
from ..iteration4.summary import summary_row
from ..tasks import TaskError, utc_now
from .runner import TASKS, Session, default_prompt, encode


def verify_artifacts(folder, report):
    for name, digest in report["artifacts"].items():
        path = folder / name
        if path.resolve().parent != folder.resolve() or _sha(path) != digest:
            raise ValueError("分析产物校验失败。")
    return {k: v for k, v in report.items() if k not in ("experiment_id", "started_at", "finished_at")}


def _evidence(session):
    """Verify saved reports and each registered binary/JSON, ignoring per-invocation IDs."""
    evidence = []
    for report in session.reports:
        folder = session.tools.experiments / report["experiment_id"]
        if json.loads((folder / "report.json").read_text(encoding="utf-8")) != report:
            raise ValueError("磁盘报告与工具输出不一致。")
        evidence.append(verify_artifacts(folder, report))
    return evidence


def compare(sessions):
    a, b = sessions
    reasons = []
    left, right = a.result, b.result
    consistent = None
    if any(s.result["state"] != "completed" for s in sessions):
        reasons.append("有模式未执行完成")
    else:
        consistent = _evidence(a) == _evidence(b)
        if not consistent:
            reasons.append("业务报告或产物不一致")
        if any(r["status"] != "completed" for s in sessions for r in s.reports):
            reasons.append("有类型不可评价")
        if not left["verified"] or not right["verified"]:
            reasons.append("模型汇总未通过数值核对")
        if len({e["model"] for s in sessions for e in s.events if e["kind"] == "model"}) > 1:
            reasons.append("实际响应模型不同")
    standard, ptc = (s.result["usage"]["total_tokens"] for s in sessions)
    if not standard or ptc is None:
        reasons.append("缺少完整有效的 Token 用量")
    return {"consistent": consistent, "reasons": reasons,
            "saving_ratio": None if reasons else (standard - ptc) / standard}


def load_report(folder, record, row):
    """Only read JSON referenced by this run. Never load a serialized estimator."""
    key = row.get("experiment_id", "")
    if not re.fullmatch(r"(pca|kmeans)-[A-Za-z-]+-[0-9a-f]{12}", key):
        raise ValueError("实验产物编号无效。")
    path = folder / key / "report.json"
    if path.resolve().parent.parent != folder.resolve() or path.is_symlink():
        raise ValueError("实验产物路径无效。")
    report = json.loads(path.read_text(encoding="utf-8"))
    keys = ("task_id", "dataset_id", "split_sha256", "implementation_sha256")
    if (summary_row(report) != row
            or report["algorithm"] != TASKS[record["task"]][0]
            or any(report[k] != record[k] for k in keys)):
        raise ValueError("实验产物与记录不一致。")
    return report


class Experiments:
    def __init__(self, tasks):
        self.tasks = tasks
        self.running = {}
        tasks.task_users["iteration4"] = self.running

    def _folder(self, task_id):
        return self.tasks._directory(task_id) / "iteration4" / "comparisons"

    def get(self, task_id, run_id):
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise TaskError("实验编号无效。", 400)
        with self.tasks.lock:
            path = self._folder(task_id) / f"{run_id}.json"
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError as exc:
                raise TaskError("未找到实验记录。", 404) from exc
            except (ValueError, OSError) as exc:
                raise TaskError("读取实验记录失败。", 500) from exc
            if record["state"] == "running" and self.running.get(task_id) != run_id:
                record.update(state="failed", error="服务重启，实验中断，请重新发起。")
            return record

    def _recent(self, task_id):
        self.tasks.report(task_id)
        paths = sorted(self._folder(task_id).glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in paths[:30]:
            yield self.get(task_id, path.stem)

    def list_runs(self, task_id):
        fields = ("id", "task", "mode", "state", "started_at")
        history = [{k: record[k] for k in fields} for record in self._recent(task_id)]
        return {"prompts": {t: default_prompt(t) for t in TASKS}, "history": history}

    def charts(self, task_id, run_id):
        current = self.get(task_id, run_id)
        folder = self._folder(task_id).parent / "experiments"
        details = {}
        for result in current["results"].values():
            for row in result["rows"]:
                try:
                    report = load_report(folder, current, row)
                    detail = {key: report.get(key, []) for key in ("candidates", "clusters")}
                except (OSError, KeyError, ValueError, TypeError):
                    detail = {"error": "明细缺失或与实验版本不符，仍可查看汇总数据。"}
                details[row["experiment_id"]] = detail

        pairs = {task: {"id": run["id"], "started_at": run["started_at"],
                        "saving_ratio": run["comparison"]["saving_ratio"],
                        **{m: run["results"][m]["usage"]["total_tokens"] for m in ("standard", "ptc")}}
                 for task, run in self.selected_pairs(current).items()}
        return {"details": details, "pairs": pairs}

    def selected_pairs(self, current):
        """Use the same historical selection for charts and final acceptance."""
        pairs = {}
        keys = ("model", "parameters", "dataset_id", "implementation_sha256", "split_sha256")
        for run in [current, *self._recent(current["task_id"])]:
            if run["task"] in pairs or run["mode"] != "both" or run["state"] != "completed":
                continue
            saving = run.get("comparison", {}).get("saving_ratio")
            if saving is None or any(current.get(k) != run.get(k) for k in keys):
                continue
            pairs[run["task"]] = run
        return pairs

    def _save(self, record):
        with self.tasks.lock:
            path = self._folder(record["task_id"]) / (record["id"] + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(encode(record), encoding="utf-8")
            tmp.replace(path)

    def start(self, task_id, body, model):
        task, mode = body.get("task"), body.get("mode", "both")
        if (set(body) - {"mode", "task", "prompt"} or not isinstance(task, str)
                or task not in TASKS or mode not in ("both", "standard", "ptc")):
            raise TaskError("任务请选择 2.1、2.2、3.1 或 3.2，模式请选择 standard、ptc 或 both。")
        prompt = body.get("prompt", default_prompt(task))
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 4000:
            raise TaskError("请输入 1 至 4000 字的任务提示词。")
        if model is None or not model.configured:
            raise TaskError("请先在模型设置中填写模型、API 基础 URL 和 Key。", 503)
        if mode != "standard":
            try:
                import tree_sitter, tree_sitter_typescript  # noqa: F401
            except ImportError as exc:
                raise TaskError("PTC 依赖缺失，请安装 requirements-iteration4.txt。", 503) from exc
        with self.tasks.lock:
            self.tasks.report(task_id)
            directory = self.tasks._directory(task_id)
            if not (directory / "cleaned.tsv").is_file():
                raise TaskError("该任务缺少完整净表，请重新清洗。", 409)
            if task_id in self.running:
                raise TaskError("本任务已有实验运行中，请稍后再试。", 409)
            record = {"id": uuid.uuid4().hex, "task_id": task_id, "task": task, "mode": mode,
                      "prompt": prompt, "started_at": utc_now(), "state": "running", "results": {},
                      "model": model.model, "parameters": {"store": False, "sampling": "provider_default"},
                      "genres": list(TASKS[task][1])}
            try:
                self._save(record)
                self.running[task_id] = record["id"]
                threading.Thread(target=self._work, args=(directory, record, model), daemon=True).start()
            except (OSError, RuntimeError) as exc:
                self.running.pop(task_id, None)
                raise TaskError("无法保存记录或启动后台实验。", 500) from exc
            return {"id": record["id"], "task_id": task_id}

    def _work(self, directory, record, model):
        def publish(result):
            record["results"][result["mode"]] = result
            self._save(record)

        try:
            tools = GenreTools(directory)
            metadata = tools.dataset.metadata
            record.update(dataset_id=metadata["dataset_id"], split_sha256=metadata["sha256"]["split_manifest.json"],
                          clean_data_version=metadata["source"]["clean_data_version"],
                          implementation_sha256=tools.version)
            modes = ["standard", "ptc"] if record["mode"] == "both" else [record["mode"]]
            sessions = []
            for mode in modes:
                session = Session(model, tools, record["task"], record["prompt"], mode, publish)
                sessions.append(session)
                session.run()
            if len(sessions) == 2:
                record["comparison"] = compare(sessions)
            record["state"] = ("completed" if all(s.result["state"] == "completed" for s in sessions)
                               else "failed")
        except (ValueError, OSError, KeyError) as exc:
            record.update(state="failed", error=str(exc)[:600])
        except Exception:
            logging.exception("Iteration 4 experiment %s failed", record["id"])
            record.update(state="failed", error="实验异常中断，请查看服务日志。")
        finally:
            record["finished_at"] = utc_now()
            with self.tasks.lock:
                try:
                    self._save(record)
                finally:
                    self.running.pop(record["task_id"], None)
