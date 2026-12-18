"""Construct and evaluate the iteration-three graph for one completed Hadoop run."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from service.graph_registry import build
from service.tasks import TaskService


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True)
    args = parser.parse_args()
    tasks = TaskService(ROOT)
    try:
        summary, result = build(tasks._directory(args.task_id), tasks.report(args.task_id),
                                lambda phase: print(phase, flush=True))
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"构建或评价未完成：{exc}\n")
    print(json.dumps({"graph_version": summary["graph_version"], "entities": summary["entities"],
                      "relationships": summary["relationships"], "algorithms": list(result["algorithms"])},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
