"""Read-only verification of a four-task experiment set before export."""
from __future__ import annotations

import json
import re

from ..classification import _sha
from ..iteration4.dataset import FILES
from ..tasks import TaskError
from .experiments import load_report, verify_artifacts
from .runner import TASKS, encode, verify_answer
from .runtime import execute
from .usage import read_usage, totals


def require(ok, reason):
    if not ok:
        raise TaskError(reason, 422)


def check_trace(run, mode):
    result = run["results"][mode]
    events, rows = result["events"], result["rows"]
    algorithm, genres = TASKS[run["task"]]
    calls = [e for e in events if e["kind"] == "business"]
    requests = [e for e in events if e["kind"] == "model"]
    feedback = [e for e in events if e["kind"] == "feedback" and e["form"] != "error"]
    programs = [e for e in events if e["kind"] == "program" and not e.get("error")]
    require(result["state"] == "completed" and result["mode"] == mode
            and [e["seq"] for e in events] == list(range(1, len(events)+1)), "运行未完成或轨迹不完整。")
    require(len(requests) >= 2 and requests[-1] is events[-1] and requests[-1]["phase"] == "answer"
            and all(read_usage(e) and e["usage"]["input_tokens"] > 0 and e["model"] for e in requests)
            and totals(events) == result["usage"], "逐次 Token 用量缺失或与合计不一致。")
    tool = "evaluate_genre_" + algorithm
    planned = [call for e in requests for call in e["calls"]]
    returned = [e for e in events if e["kind"] == "feedback"]
    require([c["id"] for c in planned] == [e["call_id"] for e in returned]
            and all(c["name"] == (tool if mode == "standard" else "run_typescript") for c in planned),
            "模型请求与工具回传记录不对应。")
    require([r["genre"] for r in rows] == list(genres) == [e["genre"] for e in calls]
            and [r["experiment_id"] for r in rows] == [e["experiment_id"] for e in calls]
            and all(e["tool"] == tool and e["status"] == "completed" for e in calls),
            "业务调用的类型、顺序或执行结果有误。")
    if mode == "standard":
        require(not result["usage"]["program_calls"] and len(returned) == len(feedback) == len(calls)
                and all(f["form"] == "full_report" and f["call_id"] == c["call_id"]
                        and f["bytes"] == c["report_bytes"] and f["seq"] == c["seq"] + 1
                        for c, f in zip(calls, feedback)), "标准模式未逐类回传完整报告。")
    else:
        require(len(programs) == 1 and len(feedback) == 1
                and programs[0]["seq"] < calls[0]["seq"] < feedback[0]["seq"]
                and feedback[0]["form"] == "summary" and feedback[0]["bytes"] == len(encode(rows).encode())
                and all(e["call_id"] == programs[0]["call_id"] for e in calls+feedback),
                "PTC 的程序或摘要回传记录有误。")
        # Replay only the restricted control flow, substituting saved rows for business calls.
        saved = {r["genre"]: r for r in rows}
        require(execute(programs[0]["source"], tool, genres, saved.__getitem__, lambda row: row) == rows,
                "PTC 程序无法复现摘要顺序。")
    require(result["verified"] and verify_answer(result["answer"], rows, algorithm)[0],
            "模型回答未通过数值复核。")
    return {"usage": result["usage"], "duration_ms": result["duration_ms"],
            "models": sorted({e["model"] for e in requests}),
            "answer_input": requests[-1]["usage"]["input_tokens"],
            "bytes": sum(e["bytes"] for e in feedback), "feedback_count": len(feedback),
            "program": programs[0]["source"] if programs else None}


def _snapshot(directory, run):
    key = run["dataset_id"]
    require(re.fullmatch(r"[0-9a-f]{20}", key), "画像编号无效。")
    folder = directory / "iteration4" / "dataset" / key
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    source = meta["source"]
    require(meta["dataset_id"] == key and source["task_id"] == directory.name
            and source["clean_data_version"] == run["clean_data_version"]
            and _sha(directory / "cleaned.tsv") == source["clean_data_sha256"]
            and meta["sha256"]["split_manifest.json"] == run["split_sha256"]
            and all(_sha(folder / name) == meta["sha256"][name] for name in FILES),
            "净表、画像或用户划分与实验版本不符。")
    return meta


def _collect(directory, runs):
    missing = [t for t in TASKS if t not in runs]
    require(not missing, "缺少可比的双模式实验 "+ "、".join(missing)+"，请先完成并核对结果。")
    reference = runs["2.1"]
    meta = _snapshot(directory, reference)
    folder = directory / "iteration4" / "experiments"
    evidence, tasks = {}, {}
    models, ids = set(), set()
    for task, (algorithm, _) in TASKS.items():
        run = runs[task]
        require(run["task_id"] == directory.name and run["task"] == task and run["prompt"].strip()
                and run["clean_data_version"] == reference["clean_data_version"]
                and run["comparison"]["consistent"], f"{task} 结果不完整或来源不符。")
        item = {"id": run["id"], "prompt": run["prompt"], "started_at": run["started_at"],
                "rows": run["results"]["standard"]["rows"]}
        for mode in ("standard", "ptc"):
            info = item[mode] = check_trace(run, mode)
            models.update(info["models"])
            result = run["results"][mode]
            calls = [e for e in result["events"] if e["kind"] == "business"]
            for row, event in zip(result["rows"], calls):
                report = load_report(folder, run, row)
                uid = report["experiment_id"]
                fields = {"model.joblib", "audit.json", "neighbors.json" if algorithm == "pca" else "assignments.json"}
                require(uid not in ids and fields <= report["artifacts"].keys()
                        and event["report_bytes"] == len(encode(report).encode()), f"{task} 分析产物重复或缺失。")
                ids.add(uid)
                verified = verify_artifacts(folder / uid, report)
                key = (algorithm, row["genre"])
                require(evidence.setdefault(key, verified) == verified, f"{task} {row['genre']} 分析结果不一致。")
        a, b = (item[m]["usage"]["total_tokens"] for m in ("standard", "ptc"))
        require(a > 0 and b > 0 and run["comparison"]["saving_ratio"] == (a-b)/a, "总用量或节省率有误。")
        item["saving_ratio"] = (a-b)/a
        tasks[task] = item
    require(len(models) == 1, "四项任务的实际响应模型不一致。")
    return {"model": models.pop(), "parameters": reference["parameters"], "dataset": meta,
            "implementation": reference["implementation_sha256"], "tasks": tasks,
            "calls": len(ids), "action": {a: evidence[a,"Action"] for a in ("pca","kmeans")}}


def accept(service, task_id, run_id, expected=None):
    """Pin selections to the displayed overview and recheck artifacts without retraining."""
    try:
        current = service.get(task_id, run_id)
        runs = service.selected_pairs(current)
        require(expected is None or expected == {t: r["id"] for t,r in runs.items()},
                "总览记录已变化，请刷新后重试。")
        return _collect(service.tasks._directory(task_id), runs)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise TaskError("验收未通过，请检查记录、净表、画像和分析产物的完整性。", 422) from exc
