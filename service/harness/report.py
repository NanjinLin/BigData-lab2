"""Produce a PDF from validated local experiment data, with the existing SVG charts."""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from ..tasks import TaskError, TaskService
from .acceptance import accept
from .experiments import Experiments

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "service" / "static"
FILENAME = "第四次迭代_MovieLens聚类与降维工具调用对照实验.pdf"
_exporting = threading.Lock()


def render(data):
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as exc:
        raise TaskError("请先安装 requirements-iteration4.txt 的报告导出依赖。", 503) from exc
    try:
        with sync_playwright() as pw:
            channels = ["msedge", "chrome", None] if sys.platform == "win32" else [None, "chrome"]
            for channel in channels:
                try:
                    browser = pw.chromium.launch(channel=channel, headless=True)
                    break
                except Error:
                    if channel == channels[-1]:
                        raise TaskError("未找到可用浏览器，请运行 python -m playwright install chromium。", 503)
            page = browser.new_page(offline=True)
            page.set_content('<html lang="zh-CN"><head><title>MovieLens 聚类与降维工具调用对照实验</title></head><body></body></html>')
            page.add_style_tag(path=Path(__file__).with_name("report.css"))
            for script in (STATIC / "chart-renderers.js", STATIC / "experiment-charts.js",
                           Path(__file__).with_name("report.js")):
                page.add_script_tag(path=script)
            page.evaluate("data => buildReport(data)", data)
            page.evaluate("document.fonts.ready")
            return page.pdf(print_background=True, prefer_css_page_size=True)
    except Error as exc:
        raise TaskError("本机浏览器排版失败，请检查报告数据和浏览器安装。", 500) from exc


def export_pdf(service, task_id, run_id, expected):
    if not _exporting.acquire(blocking=False):
        raise TaskError("已有报告正在导出，请稍后重试。", 409)
    try:
        return render(accept(service, task_id, run_id, expected))
    finally:
        _exporting.release()


def main():
    parser = argparse.ArgumentParser(description="离线核验四项对照实验并生成匿名 PDF")
    parser.add_argument("task_id")
    parser.add_argument("--run", help="指定四项总览中的起始实验 ID，默认取最近记录")
    parser.add_argument("--check", action="store_true", help="仅核验，不启动浏览器")
    args = parser.parse_args()
    service = Experiments(TaskService(ROOT))
    try:
        history = service.list_runs(args.task_id)["history"]
        if not history:
            parser.error("没有可供验收的实验记录。")
        data = accept(service, args.task_id, args.run or history[0]["id"])
        for task, item in data["tasks"].items():
            a, b = (item[m]["usage"]["total_tokens"] for m in ("standard","ptc"))
            print(f"{task}  {item['id']}  {a:,} → {b:,}  节省率 {item['saving_ratio']:.2%}")
        print(f"通过核验，8 组结果，共 {data['calls']} 次业务调用。")
        if not args.check:
            output = ROOT / "output" / "pdf" / FILENAME
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(render(data))
            print(output)
    except (TaskError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
