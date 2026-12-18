"""Verify the graph, its registered metrics and live tool evidence on MovieLens 1M."""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.verify_iteration2 import verify as verify_iteration2
from service.graph_agent import GraphService
from service.graph_algorithms import TOOLS
from service.movie_graph import GraphError
from service.tasks import TaskService


def require(check, message):
    if not check:
        raise ValueError(message)


def verify(project, task_id):
    inputs = verify_iteration2(project, task_id)
    tasks = TaskService(project)
    agent = GraphService(tasks)
    directory = tasks._directory(task_id)
    snapshot, summary, graph, metrics = agent.registry.load(directory, tasks.report(task_id))
    require(metrics and set(metrics["algorithms"]) == set(TOOLS), "六种算法的评价登记不完整。")
    cutoff = int(datetime.fromisoformat(summary["source"]["T1"].replace("Z", "+00:00")).timestamp())
    examples = [
        ("为用户2216推荐8部电影，排除恐怖片", "recommendation"),
        ("比较电影 MovieID 1 的社区归属", "community"),
        ("对比科幻主题的链接分析，返回前8名", "link"),
        ("浏览知识图谱中用户2216的训练评分关系，返回8部电影", "browse"),
    ]
    with closing(sqlite3.connect((snapshot / "graph.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        n, last = db.execute("SELECT COUNT(*), MAX(timestamp) FROM rating").fetchone()
        require(n == summary["splits"]["train"] and last <= cutoff, "图谱评分数或训练时间界限有误。")
        require(db.execute("PRAGMA foreign_key_check").fetchone() is None, "图谱外键校验失败。")
        require(db.execute("SELECT COUNT(*) FROM source WHERE cutoff<>?", (summary["source"]["T1"],)).fetchone()[0] == 0,
                "存在训练期之外的来源。")
        for tool, item in metrics["algorithms"].items():
            winner = max(item["candidates"], key=lambda c: c["metrics"]["ndcg_at_10"])
            require(winner["parameters"] == item["parameters"], f"{tool} 未采用验证集选出的参数。")
            require(all(item[period]["evaluated_users"] > 0 for period in ("validation", "test")),
                    f"{tool} 缺少有效离线评价。")
        results = []
        for question, category in examples:
            result = agent.ask(task_id, question)
            require(result["state"] == "completed" and result["intent"]["category"] == category
                    and result["graph_version"] == graph.version, f"{category} 实际运行未完成。")
            require(agent.result(task_id, result["run_id"])["graph_version"] == graph.version, "登记结果不可重读。")
            for output in result.get("tools", []):
                require(output["graph_version"] == graph.version and output["algorithm"] in TOOLS, "工具结果登记不一致。")
                if category == "recommendation":
                    require(len(output["rows"]) == 8, "推荐未返回请求的数量。")
                    for row in output["rows"]:
                        require(row["movie_id"] not in graph.users[2216] and "Horror" not in row["genres"], "推荐排除条件失效。")
                        require(row["evidence"], "推荐未提供证据。")
                        for evidence in row["evidence"]:
                            rating = evidence["rating"]
                            actual = db.execute("SELECT rating,timestamp FROM rating WHERE user=? AND movie=?",
                                                (rating["user_id"], rating["movie_id"])).fetchone()
                            require(actual == (rating["rating"], rating["timestamp"]), "推荐证据无法回查训练评分。")
                elif category == "community":
                    require(output["focus_movie"]["movie_id"] == 1 and output["subgraph"]["nodes"],
                            "社区未返回目标或代表性子图。")
                elif category == "link":
                    require(len(output["rows"]) == 8 and abs(output["convergence"]["score_sum"] - 1) < 1e-7,
                            "链接分析数量或概率和有误。")
            results.append(result)
        followup = agent.ask(task_id, "改成前5名，只用 Item-Item CF", results[0]["run_id"])
        require(followup["intent"]["user_id"] == 2216 and len(followup["tools"]) == 1
                and len(followup["tools"][0]["rows"]) == 5, "追问未继承上轮用户或未选中指定工具。")
        results.append(followup)
        try:
            agent.ask(task_id, "给未知用户999999推荐电影")
        except GraphError as error:
            require(error.state == "unknown_target", "未知用户未返回明确状态。")
        else:
            raise ValueError("未知用户生成了结果。")
    return {"status": "verified", "graph_version": graph.version, "snapshot": snapshot.name,
            "checks": summary["validation"], "iteration2": inputs,
            "examples": [{"question": entry["question"], "run_id": entry["run_id"], "file": entry["evidence"]} for entry in results]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True)
    options = parser.parse_args()
    print(json.dumps(verify(ROOT, options.task_id), ensure_ascii=False, indent=2))
