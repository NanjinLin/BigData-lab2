"""Execute, explain, and register graph Agent tool results."""
from __future__ import annotations

from datetime import datetime, timezone
import re
import threading
import uuid

from . import classification, graph_algorithms as alg, preferences
from .classification import _save_json
from .graph_intent import parse
from .graph_registry import build, GraphRegistry
from .movie_graph import GraphError, read_json
from .tasks import TaskError

OPTION_LIMITS = {"alpha": (0.5, 0.97), "max_iter": (10, 1000), "resolution": (0.2, 3),
                 "clusters": (2, 30), "rating_power": (0, 4), "similarity_power": (0.25, 4)}


def validate(graph, intent):
    if not 1 <= intent["top_k"] <= 50:
        raise GraphError("返回数量必须在 1 至 50 之间。", "invalid_input")
    if intent["user_id"] is not None and intent["user_id"] not in graph.users:
        raise GraphError(f"训练期图谱中不存在 UserID {intent['user_id']}。", "unknown_target")
    if intent["movie_id"] is not None and intent["movie_id"] not in graph.indices:
        raise GraphError(f"训练期图谱中不存在 MovieID {intent['movie_id']}。", "unknown_target")
    if intent["category"] == "recommendation":
        if intent["user_id"] is None:
            raise GraphError("请为推荐指定目标 UserID，例如 用户2216。", "clarification")
        if len(graph.liked(intent["user_id"])) < alg.MIN_LIKES:
            raise GraphError("该用户训练期高分电影少于 2 部，历史不足。", "insufficient_history")
    allowed = intent["algorithms"] or [name for name, (group, _) in alg.TOOLS.items() if group == intent["category"]]
    for name, value in intent["options"].items():
        low, high = OPTION_LIMITS.get(name, (1, 0))
        if (type(value) not in (float, int) or not low <= value <= high
                or name in ("clusters", "max_iter") and type(value) is not int):
            raise GraphError(f"参数 {name} 不在有效范围 {low}–{high} 内。", "invalid_input")
    return allowed


def recommendation(graph, name, params, intent):
    user = intent["user_id"]
    excluded = set(graph.users[user]) | set(intent["excluded_movies"])
    allowed = set(graph.ids) if not intent["topic"] else set(alg.genre_seeds(graph, intent["topic"]))
    allowed = {mid for mid in allowed if graph.genres[mid].isdisjoint(intent["excluded_genres"])}
    values = alg.RECOMMENDERS[name](graph, user, params)
    top = alg.ranking(graph, values, intent["top_k"], excluded=excluded, allowed=allowed)
    return {"state": "completed" if len(top) == intent["top_k"] else "insufficient_candidates",
            "message": "有正分且满足排除条件的候选少于请求数量。" if len(top) < intent["top_k"] else "",
            "train_ratings": len(graph.users[user]), "train_liked": len(graph.liked(user)),
            "score_meaning": ("候选类型向量与用户高分电影类型中心的余弦相似度。"
                              if name == "content_based" else "训练共喜欢相似度按用户高分历史加权聚合后的得分。"),
            "rows": [{"rank": rank, **graph.film(movie), "score": score,
                      "evidence": alg.recommendation_evidence(graph, name, user, movie)}
                     for rank, (movie, score) in enumerate(top, start=1)]}


def community(graph, name, params, intent):
    movie, topic, label = (intent[k] for k in ("movie_id", "topic", "community"))
    scope = set(alg.genre_seeds(graph, topic)) if topic else None
    structure, groups, labels, stats = alg.partition(graph, name, params, scope)
    if label is not None and not 1 <= label <= len(groups):
        raise GraphError(f"该算法没有社区 {label}，实际社区数为 {len(groups)}。", "unknown_target")
    if movie is not None:
        if movie not in labels:
            raise GraphError("目标电影未进入该范围的有边投影。", "insufficient_connections")
        if label is None:
            label = labels[movie]
    display = [label] if label is not None else range(1, min(len(groups), intent["top_k"]) + 1)
    summaries = [alg.community_detail(graph, structure, groups[i - 1], i) for i in display]
    if label is None:
        selected = [item["movie_id"] for summary in summaries[:5] for item in summary["representatives"][:4]]
    else:
        selected = [item["movie_id"] for item in summaries[0]["representatives"]]
        pivot = movie if movie is not None and labels[movie] == label else selected[0]
        neighbors = sorted((m for m in structure[pivot] if labels[m] == label),
                           key=lambda m: (-structure[pivot][m]["weight"], m))
        selected.extend([pivot] + neighbors[:15])
    return {"state": "completed", "graph_statistics": stats, "assignment": labels,
            "focus_movie": {**graph.film(movie), "community": labels[movie]} if movie is not None else None,
            "communities": summaries, "subgraph": alg.subgraph(graph, selected, labels),
            "message": "社区编号按当前算法的规模排序，每种算法独立编号。"}


def link(graph, name, params, intent):
    movie, user, topic = (intent[k] for k in ("movie_id", "user_id", "topic"))
    seeds = None
    allowed = None
    if movie is not None:
        i = graph.indices[movie]
        seeds = [movie]
        allowed = {graph.ids[j] for j in graph.matrix[i].indices}
    elif user is not None:
        seeds = list(graph.liked(user))
        allowed = {graph.ids[j] for m in seeds for j in graph.matrix[graph.indices[m]].indices}
    elif topic:
        seeds = alg.genre_seeds(graph, topic)
        allowed = set(seeds)
    if seeds is not None and (not allowed or not any(graph.degrees[graph.indices[m]] > 0 for m in seeds)):
        raise GraphError("目标在训练投影中缺少有效连接。", "insufficient_connections")
    seed_theme = topic
    if name == "topic_pagerank" and seeds is None:
        available = [g for g in graph.topics if any(graph.degrees[graph.indices[m]] > 0 for m in alg.genre_seeds(graph, g))]
        if not available:
            raise GraphError("图谱没有含有效连接的类型主题。", "insufficient_connections")
        seed_theme = min(available, key=lambda g: (-len(alg.genre_seeds(graph, g)), g))
        seeds = alg.genre_seeds(graph, seed_theme)
    if name == "pagerank":
        scores, metrics = alg.pagerank(graph, params)
        meaning = "全图均匀重启随机游走的长期访问概率。指定目标时，显示目标候选范围内的全局分数。"
    else:
        scores, metrics = alg.topic_pagerank(graph, params, seeds)
        meaning = "向电影、训练历史或类型种子重启后的长期访问概率。"
        if topic is None and movie is None and user is None:
            meaning += f" 本次默认使用训练电影覆盖最多的可连接类型 {seed_theme}。"
    excluded = set(graph.users[user]) if user is not None else {movie} if movie is not None else set()
    top = alg.ranking(graph, scores, intent["top_k"], excluded=excluded, allowed=allowed)
    return {"state": "completed" if len(top) == intent["top_k"] else "insufficient_candidates",
            "message": "符合范围的有效分数少于请求数量。" if len(top) < intent["top_k"] else "",
            "score_meaning": meaning + " 分数仅描述网络结构。",
            "convergence": metrics, "seed_count": len(set(seeds)) if name == "topic_pagerank" else None,
            "seed_theme": seed_theme if name == "topic_pagerank" else None,
            "rows": [{"rank": rank, **graph.film(m), "score": score}
                     for rank, (m, score) in enumerate(top, start=1)]}


def browse(graph, intent):
    user = intent["user_id"]
    movie = intent["movie_id"]
    if user is None and movie is not None and graph.by_movie[movie]:
        user = graph.by_movie[movie][0]
    if user is None and movie is None:
        user = max(graph.users, key=lambda uid: len(graph.users[uid]))
    if user is not None:
        history = graph.users[user]
        selected = [m for m, _ in sorted(history.items(), key=lambda item: (-item[1][1], item[0]))[:min(12, intent["top_k"])]]
        if movie is not None:
            selected = [movie] + [m for m in selected if m != movie]
    else:
        history, selected = {}, [movie]
    ratings = [graph.rating_evidence(user, m) for m in selected if m in history]
    relations = [{"movie_id": mid, "genre": g, "source_id": 2} for mid in selected for g in sorted(graph.genres[mid])]
    return {"user_id": user, "films": [graph.film(m) for m in selected], "ratings": ratings, "movie_genres": relations,
            "subgraph": alg.subgraph(graph, selected)}


HANDLERS = {"recommendation": recommendation, "community": community, "link": link}


class GraphService:
    def __init__(self, tasks):
        self.tasks = tasks
        self.registry = GraphRegistry()
        self.lock = threading.Lock()
        self.jobs = {}

    def status(self, task):
        directory = self.tasks._directory(task)
        missing = [path for path in ("cleaned.tsv", "classification/report.json", "preferences/report.json")
                   if not (directory / path).is_file()]
        with self.lock:
            job = dict(self.jobs.get(task, {}))
        if job.get("state") == "running":
            return {**job, "can_build": False, "can_query": False}
        base = {"build": job, "can_build": not missing, "can_query": False}
        try:
            path, summary, graph, evaluation = self.registry.load(directory, self.tasks.report(task))
            return {**base, "state": "completed", "can_query": bool(evaluation), "graph": summary,
                    "evaluation_state": "completed" if evaluation else "not_completed",
                    "evaluation_policy": evaluation["policy"] if evaluation else None,
                    "algorithms": evaluation["algorithms"] if evaluation else {}}
        except (TaskError, GraphError) as exc:
            return {**base, "state": "unavailable" if missing else "not_completed",
                    "reason": f"前置文件缺失：{'、'.join(missing)}" if missing else str(exc)}

    def start(self, task):
        directory = self.tasks._directory(task)
        report = self.tasks.report(task)
        with self.lock:
            if self.jobs.get(task, {}).get("state") == "running":
                return dict(self.jobs[task])
            self.jobs[task] = {"state": "running", "stage": "verify_inputs"}

        def notify(stage):
            with self.lock:
                self.jobs[task] = {"state": "running", "stage": stage}

        def work():
            try:
                summary, _ = build(directory, report, notify)
                result = {"state": "completed", "graph_version": summary["graph_version"]}
            except Exception as exc:
                result = {"state": "failed", "reason": str(exc)}
            with self.lock:
                self.jobs[task] = result

        threading.Thread(target=work, daemon=True).start()
        return {"state": "running", "stage": "verify_inputs"}

    def _load(self, task):
        directory = self.tasks._directory(task)
        with self.lock:
            if self.jobs.get(task, {}).get("state") == "running":
                raise GraphError("图谱构建或评价正在运行，请等待完成。", "not_completed")
        return self.registry.load(directory, self.tasks.report(task))

    @staticmethod
    def _result_file(path, run_id):
        if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise GraphError("执行记录 ID 无效。", "invalid_input")
        return path / "queries" / f"{run_id}.json"

    def result(self, task, run_id):
        path, _, graph, _ = self._load(task)
        try:
            result = read_json(self._result_file(path, run_id))
        except FileNotFoundError as exc:
            raise GraphError("本图谱版本下没有这条执行记录。", "unknown_target") from exc
        if result.get("graph_version") != graph.version or result.get("run_id") != run_id:
            raise GraphError("执行记录与活动图谱版本不一致。")
        return result

    def ask(self, task, question, previous=None, algorithm=None, parameters=None):
        if not isinstance(question, str) or not question.strip() or len(question) > 1000:
            raise GraphError("请提供 1 至 1000 字的问题。", "invalid_input")
        if algorithm is not None and (not isinstance(algorithm, str) or algorithm not in alg.TOOLS):
            raise GraphError("无此登记工具。", "unsupported")
        path, summary, graph, evaluation = self._load(task)
        context = None
        if previous is not None:
            try:
                stored = read_json(self._result_file(path, previous))
            except FileNotFoundError as exc:
                raise GraphError("上一轮记录不属于当前图谱，请重新提问。", "clarification") from exc
            if stored.get("graph_version") != graph.version or stored.get("run_id") != previous:
                raise GraphError("上一轮记录与当前图谱版本不一致。", "clarification")
            context = stored["intent"]
        intent = parse(graph, question, context, algorithm)
        if parameters is not None:
            if not isinstance(parameters, dict):
                raise GraphError("参数须为 JSON 对象。", "invalid_input")
            intent["options"].update(parameters)
        names = validate(graph, intent)
        category = intent["category"]
        run_id = uuid.uuid4().hex
        result = {"state": "completed", "run_id": run_id, "task_id": task, "graph_version": graph.version,
                  "question": question, "intent": intent, "created_at": datetime.now(timezone.utc).isoformat(),
                  "sources": summary["sources"],
                  "evidence": f"runs/{task}/graph/{path.name}/queries/{run_id}.json"}
        if category == "browse":
            result["graph_sample"] = browse(graph, intent)
        else:
            if evaluation is None:
                raise GraphError("图谱已校验，算法的评价尚未完成或未登记。", "not_completed")
            configured = evaluation["algorithms"]
            applicable = {parameter for name in names if name in configured for parameter in configured[name]["parameters"]}
            if set(intent["options"]) - applicable:
                raise GraphError("当前所选算法不支持这些参数。", "invalid_input")
            outcomes = []
            for name in names:
                if name not in configured:
                    outcomes.append({"algorithm": name, "name": alg.TOOLS[name][1], "state": "not_completed",
                                     "message": "该工具的评价结果尚未登记。", "graph_version": graph.version})
                    continue
                registered = configured[name]
                params = {**registered["parameters"], **{k: v for k, v in intent["options"].items() if k in registered["parameters"]}}
                standard = params == registered["parameters"] and not (category == "community" and intent["topic"])
                entry = {"algorithm": name, "name": alg.TOOLS[name][1], "algorithm_version": registered["version"],
                         "graph_version": graph.version, "parameters": params, "rationale": registered["rationale"],
                         "evaluation_scope": ("已登记的默认参数离线评价" if standard else "当前参数或子图仅做在线分析，未使用测试集复评。"),
                         "evaluation": {k: registered[k] for k in ("validation", "test")} if standard else None}
                try:
                    output, resources = alg.timed(HANDLERS[category], graph, name, params, intent)
                    entry.update(output)
                    entry["resources"] = {**resources, "shared_projection_and_genre_arrays_bytes": int(alg.graph_bytes(graph))}
                except GraphError as exc:
                    entry.update(state=exc.state, message=str(exc))
                outcomes.append(entry)
            result["tools"] = outcomes
            states = [item["state"] for item in outcomes]
            result["state"] = ("completed" if all(s == "completed" for s in states) else
                               states[0] if len(set(states)) == 1 else "partial")
            if len(outcomes) == 2:
                left, right = outcomes
                if "rows" in left and "rows" in right:
                    result["comparison"] = alg.overlap(left["rows"], right["rows"])
                if "assignment" in left and "assignment" in right:
                    from sklearn.metrics import adjusted_rand_score
                    common = sorted(set(left["assignment"]) & set(right["assignment"]))
                    result["comparison"] = {"shared_assigned_nodes": len(common),
                                            "adjusted_rand_index": float(adjusted_rand_score(
                                                [left["assignment"][m] for m in common], [right["assignment"][m] for m in common]))
                                            if common else None}
        _save_json(self._result_file(path, run_id), result)
        return result
