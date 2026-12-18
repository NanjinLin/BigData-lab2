"""Independent model conversations over the same immutable MovieLens snapshot."""
from __future__ import annotations

import json
import math
import time

from ..agent import _arguments, _text, _tool_calls
from ..iteration4 import TARGETS
from ..iteration4.summary import summary_row
from ..model import ModelError
from ..tasks import utc_now
from . import runtime
from .usage import read_usage, totals

TASKS = {"2.1": ("pca", TARGETS[:1]), "2.2": ("pca", TARGETS),
         "3.1": ("kmeans", TARGETS[:1]), "3.2": ("kmeans", TARGETS)}
COLUMNS = {
    "pca": ("dimensions", "test_retention", "test_rmse", "acceptance", "fallback_candidates"),
    "kmeans": ("k", "validation_silhouette", "test_silhouette", "mean_squared_distance", "needs_review"),
}


def default_prompt(task):
    algorithm, genres = TASKS[task]
    goal = ("用 PCA 压缩 18 维画像，按验证集双阈值选维，检查测试近邻保留情况和回退候选"
            if algorithm == "pca" else
            "用 K-means 对原始 18 维画像分群，按验证集轮廓系数选 K，检查测试集分群质量和边界用户")
    return (f"请依次对 {'、'.join(genres)} 偏好用户{goal}。"
            "每种类型独立评价一次，逐类汇总结果，解释最值得关注的指标和局限。")


def _contract(algorithm, genres, mode):
    name = "evaluate_genre_" + algorithm
    columns = ["genre", *COLUMNS[algorithm]]
    instructions = (
        f"你负责 MovieLens {algorithm} 实验。按给定顺序逐类调用 {name}，每类恰好一次。"
        f"类型列表为 {json.dumps(genres)}。不得编造数值。全部完成后仅返回 JSON 对象，"
        '格式为 {"rows":[[...]],"analysis":"中文简析"}。'
        f"rows 每类一行数组，顺序为 {','.join(columns)}。小数保留至少四位，比例用 0 到 1 的值。"
        "最后一列取 audit.flagged_count 或摘要对应值。不可用值用 null，分析中说明原因。"
    )
    if mode == "standard":
        desc = "独立评估指定类型并返回完整报告，含候选指标、测试结果和抽查明细。"
        properties = {"genre": {"type": "string", "enum": list(genres)}}
        instructions += "直接调用业务工具，可以一次发出多个有序调用。"
    else:
        desc = ("生成并执行 TypeScript 异步函数体，只给代码正文，不写函数声明或 Markdown。"
                "已提供只读类型数组 genres，禁止重新声明。只允许 const/let、数组、"
                "for (const genre of genres) { ... }、await tools." + name +
                "({genre})、summarize(报告)、数组.push(摘要)。"
                "先声明空数组，循环体内逐类获取报告、提取摘要并追加，最后 return 摘要数组。"
                "禁止使用其他函数、属性或语法。summarize 返回包含 genre 和所需汇总字段的对象。")
        instructions += "只能通过一次 run_typescript 生成调用程序，程序执行后根据摘要作答。"
        properties = {"source": {"type": "string"}}
        name = "run_typescript"
    tool = {"type": "function", "name": name, "description": desc, "strict": True,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}
    return instructions, tool


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _matches(value, expected):
    if type(expected) is float:
        return type(value) in (float, int) and math.isclose(value, expected, abs_tol=0.00005001)
    return value == expected and type(value) is type(expected)


def verify_answer(text, rows, algorithm):
    """Validate the model's numerical table against tool evidence, not its subjective prose."""
    value = text.strip()
    if value.startswith("```") and value.endswith("```"):
        value = value.partition("\n")[2][:-3]
    try:
        answer = json.loads(value)
    except (ValueError, RecursionError):
        return False, text
    if not isinstance(answer, dict) or not isinstance(answer.get("analysis"), str):
        return False, text
    predicted = answer.get("rows")
    fields = ("genre", *COLUMNS[algorithm])
    ok = (isinstance(predicted, list) and len(predicted) == len(rows)
          and bool(answer["analysis"].strip()) and all(
              isinstance(values, list) and len(values) == len(fields)
              and all(_matches(v, row[k]) for v, k in zip(values, fields))
              for values, row in zip(predicted, rows)))
    return ok, answer["analysis"]


class Session:
    def __init__(self, model, tools, task, prompt, mode, publish):
        self.model = model
        self.tools = tools
        self.algorithm, self.genres = TASKS[task]
        self.mode = mode
        self.publish = publish
        self.history = [{"role": "user", "content": prompt}]
        self.events = []
        self.reports = []
        self.name = "evaluate_genre_" + self.algorithm
        self.instructions, self.schema = _contract(self.algorithm, self.genres, mode)
        self.result = {"mode": mode, "state": "running", "events": self.events, "rows": [],
                       "answer_columns": ["genre", *COLUMNS[self.algorithm]],
                       "instructions": self.instructions, "schema": self.schema}

    def _event(self, kind, **data):
        event = {"kind": kind, "seq": len(self.events) + 1, "at": utc_now(), **data}
        self.events.append(event)
        self._publish()
        return event

    def _publish(self):
        self.result["usage"] = totals(self.events)
        self.publish(self.result)

    def _request(self, final):
        event = self._event("model", phase="answer" if final else "plan")
        start = time.monotonic()
        try:
            response = self.model.create(input=list(self.history), instructions=self.instructions,
                                         tools=[self.schema], tool_choice="none" if final else "required")
            event.update(usage=read_usage(response), response_id=response.get("id"),
                         model=response.get("model") or self.model.model)
            calls = _tool_calls(response)
            event["calls"] = [{"id": c.get("call_id"), "name": c.get("name")} for c in calls]
            self.history.extend(response["output"])
            return response, calls
        finally:
            event["duration_ms"] = round((time.monotonic() - start) * 1000)
            self._publish()

    def _invoke(self, genre, call_id):
        index = len(self.reports)
        if index >= len(self.genres) or genre != self.genres[index]:
            raise ValueError("业务工具调用重复、遗漏或类型顺序错误。")
        event = self._event("business", tool=self.name, genre=genre, call_id=call_id)
        start = time.monotonic()
        try:
            report = getattr(self.tools, self.name)(genre)
            if report["genre"] != genre or report["algorithm"] != self.algorithm:
                raise ValueError("业务报告类型不匹配。")
            self.reports.append(report)
            self.result["rows"].append(summary_row(report))
            event.update(experiment_id=report["experiment_id"], status=report["status"],
                         report_bytes=len(encode(report).encode()))
            return report
        finally:
            event["duration_ms"] = round((time.monotonic() - start) * 1000)
            self._publish()

    def _return(self, call_id, payload, form):
        output = encode(payload)
        self.history.append({"type": "function_call_output", "call_id": call_id, "output": output})
        self._event("feedback", form=form, call_id=call_id, bytes=len(output.encode()))

    def _program(self, call_id, args):
        source = args.get("source")
        if set(args) != {"source"} or not isinstance(source, str) or len(source.encode()) > 8192:
            raise ValueError("PTC 工具只接受 8 KB 以内的 source 字符串。")
        event = self._event("program", source=source, call_id=call_id)
        try:
            rows = runtime.execute(source, self.name, self.genres,
                                   lambda g: self._invoke(g, call_id), summary_row)
        except runtime.ProgramError as exc:
            event["error"] = str(exc)
            if self.reports or self.result["usage"]["program_calls"] >= 2:
                raise
            self._return(call_id, {"error": str(exc), "retry": "请修正程序后重新提交。"}, "error")
            return
        self._return(call_id, rows, "summary")

    def _plan(self):
        seen = set()
        while len(self.reports) < len(self.genres):
            _, calls = self._request(False)
            remaining = self.genres[len(self.reports):]
            if not calls or len(calls) > (1 if self.mode == "ptc" else len(remaining)):
                raise ValueError("模型未按要求发起工具调用，或调用次数超出任务范围。")
            validated = []
            for index, call in enumerate(calls):
                call_id = call.get("call_id")
                if (not isinstance(call_id, str) or not call_id or call_id in seen
                        or call.get("name") != self.schema["name"]):
                    raise ValueError("模型请求的工具或调用编号无效。")
                seen.add(call_id)
                args = _arguments(call)
                if self.mode == "standard" and args != {"genre": remaining[index]}:
                    raise ValueError("模型未按规定顺序请求单类型工具。")
                validated.append((call_id, args))
            for call_id, args in validated:
                if self.mode == "ptc":
                    self._program(call_id, args)
                else:
                    self._return(call_id, self._invoke(args["genre"], call_id), "full_report")

    def run(self):
        start = time.monotonic()
        try:
            self._plan()
            response, calls = self._request(True)
            answer = _text(response)
            if calls or not answer:
                raise ValueError("分析已保存，模型未返回最终回答。")
            verified, analysis = verify_answer(answer, self.result["rows"], self.algorithm)
            self.result.update(state="completed", answer=answer, analysis=analysis, verified=verified)
        except (ModelError, ValueError, OSError, RecursionError) as exc:
            self.result.update(state="failed", error=str(exc)[:600])
        finally:
            self.result["duration_ms"] = round((time.monotonic() - start) * 1000)
            self._publish()
        return self.result
