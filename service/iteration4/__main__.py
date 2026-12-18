"""Local CLI. Each evaluation command executes exactly one business tool."""
import argparse
import json
import re
from pathlib import Path

from . import TARGETS, GenreTools, prepare_dataset


def main():
    parser = argparse.ArgumentParser(description="第四次迭代：生成共享画像或运行一次单类型评价")
    parser.add_argument("task_id", help="已完成的清洗任务编号")
    parser.add_argument("action", choices=("prepare", "pca", "kmeans"))
    parser.add_argument("genre", nargs="?", choices=TARGETS)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", args.task_id):
        parser.error("清洗任务编号格式错误。")
    if (args.action == "prepare") != (args.genre is None):
        parser.error("prepare 无需类型，pca 和 kmeans 必须指定一个类型。")
    directory = Path(__file__).resolve().parents[2] / "runs" / args.task_id
    try:
        if args.action == "prepare":
            data = prepare_dataset(directory)
            print(json.dumps({"path": str(data.path), "sizes": data.metadata["sizes"]}, ensure_ascii=False))
            return 0
        tools = GenreTools(directory)
        evaluate = tools.evaluate_genre_pca if args.action == "pca" else tools.evaluate_genre_kmeans
        report = evaluate(args.genre)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["status"] == "completed" else 1
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
