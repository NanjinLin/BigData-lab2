"""Package the verified source, inputs, graph and registered results."""
import argparse
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.verify_iteration3 import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "迭代三_完整提交包.zip")
    args = parser.parse_args()
    checked = verify(ROOT, args.task_id)
    task = ROOT / "runs" / args.task_id
    source = checked["iteration2"]
    active = task / "graph" / checked["snapshot"]
    priority = set()
    omitted = {".git", ".venv", "__pycache__", "runs", "tmp", "output", "node_modules", ".pytest_cache"}
    for folder, directories, names in os.walk(ROOT):
        directories[:] = [name for name in directories if name not in omitted and not name.startswith(".test-")]
        for name in names:
            if name not in omitted and not name.startswith(".env") and not name.endswith((".pyc", ".pyo", ".log", ".zip")):
                priority.add(Path(folder) / name)
    priority.update(task / name for name in ("report.json", "cleaned.tsv", "rules.json", "score_before.tsv",
                                             "score_after.tsv", "status.json") if (task / name).is_file())
    priority.update((task / "preferences" / source["preference_experiment"]).glob("*"))
    priority.update((task / "classification" / "models" / source["classifier_experiment"]).glob("*"))
    priority.update([task / "preferences" / "report.json", task / "classification" / "report.json",
                     task / "classification" / "reports" / f"{source['classifier_experiment']}.json",
                     task / "graph" / "active.json", *[item for item in active.iterdir() if item.is_file()]])
    priority.update(ROOT / entry["file"] for entry in checked["examples"])
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".pending.zip")
    with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for item in sorted(priority):
            archive.write(item, "MovieLens-iteration3/" + item.relative_to(ROOT).as_posix())
        archive.writestr("MovieLens-iteration3/交付校验记录.json", json.dumps(checked, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(pending) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"压缩包 CRC 校验失败：{bad}")
        count = len(archive.namelist())
    pending.replace(output)
    print(json.dumps({"status": checked["status"], "graph_version": checked["graph_version"],
                      "output": str(output), "files": count, "bytes": output.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()
