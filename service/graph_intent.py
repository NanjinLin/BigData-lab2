"""Bounded natural-language routing into the graph's six registered tools."""
from __future__ import annotations

import re

from .graph_algorithms import TOOLS
from .movie_graph import GraphError

ALIASES = {
    "content_based": r"content[ _-]based|基于内容|内容推荐",
    "item_item_cf": r"item[ _-]*item(?:[ _-]*cf)?|物品协同|电影协同|协同过滤",
    "graph_kmeans": r"graph[ _-]kmeans|k[ _-]?means|相似度聚类",
    "louvain": r"louvain|模块度",
    "pagerank": r"page[ _-]?rank",
    "topic_pagerank": r"topic[ _-](?:sensitive[ _-])?page[ _-]?rank|主题敏感(?:型)?(?:\s*page[ _-]?rank)?|主题\s*page[ _-]?rank|个性化\s*page[ _-]?rank",
}
GENRE_NAMES = {
    "动作": "Action", "冒险": "Adventure", "动画": "Animation", "儿童": "Children's", "喜剧": "Comedy",
    "犯罪": "Crime", "纪录": "Documentary", "剧情": "Drama", "奇幻": "Fantasy", "黑色电影": "Film-Noir",
    "恐怖": "Horror", "歌舞": "Musical", "悬疑": "Mystery", "爱情": "Romance", "科幻": "Sci-Fi",
    "惊悚": "Thriller", "战争": "War", "西部": "Western",
}
CATEGORY_NAMES = {"recommendation": "电影推荐", "community": "电影社区", "link": "链接分析", "browse": "图谱浏览"}


def first_id(pattern, text):
    match = re.search(pattern + r"\s*[:：=#]?\s*(\d+)(?!\w)", text, flags=re.I | re.ASCII)
    return int(match[1]) if match else None


def genres_in(graph, text):
    return [name for name in graph.topics if re.search(r"(?<![A-Za-z])" + re.escape(name) + r"(?![A-Za-z])", text, re.I)
            or any(cn in text for cn, en in GENRE_NAMES.items() if en == name)]


def movie_in(graph, text):
    quoted = re.findall(r'《([^》]+)》|“([^”]+)”|"([^"]+)"', text)
    title = next((part.strip() for group in quoted for part in group if part.strip()), None)
    if title:
        canonical = title.casefold()
        base = [(mid, value.casefold()) for mid, value in graph.titles.items()]
        exact = [mid for mid, value in base if value == canonical or re.sub(r"\s+\(\d{4}\)$", "", value) == canonical]
        hits = exact or [mid for mid, value in base if canonical in value]
        if not hits:
            raise GraphError(f"图谱中没有找到电影《{title}》。", "unknown_target")
        if len(hits) > 1:
            sample = "、".join(f"{graph.titles[m]}（{m}）" for m in hits[:5])
            raise GraphError(f"片名匹配多部电影，请指定 MovieID。候选包括 {sample}。", "clarification")
        return hits[0]
    return None


def explicit_algorithms(text):
    remainder = re.sub(ALIASES["topic_pagerank"], "", text, flags=re.I)
    return [name for name, pattern in ALIASES.items()
            if re.search(pattern, remainder if name == "pagerank" else text, flags=re.I)]


def parse(graph, question, previous=None, algorithm=None):
    question = question.strip()
    old = previous or {}
    used = [algorithm] if algorithm else explicit_algorithms(question)
    families = {TOOLS[tool][0] for tool in used}
    if len(families) > 1:
        raise GraphError("一次提问请选择一个任务；同类的两种算法可以一起对照。", "clarification")
    category = next(iter(families), None)
    if not category:
        for kind, expression in {
            "browse": r"(浏览|查看|展示|打开).{0,5}(知识)?图谱|图谱证据|图谱关系",
            "community": r"社区|图挖掘|社群|子图",
            "link": r"链接|重要性|中心性|影响力|关联排序|最重要",
            "recommendation": r"推荐|适合.*看|想看",
        }.items():
            if re.search(expression, question):
                category = kind
                break
    if re.search(r"user[ _-]*user|混合推荐|girvan|\bgnn\b|介数中心性|凝聚|层次聚类|最小割|\bleiden\b", question, re.I):
        raise GraphError("请求包含未登记算法。请从页面列出的本实验算法中选择。", "unsupported")
    if not used and "随机游走" in question:
        raise GraphError("请指定已登记的 PageRank 或主题敏感 PageRank。", "clarification")
    if not category:
        category = old.get("category")
    if not category:
        raise GraphError("请说明要推荐电影、发现电影社区、分析链接，还是浏览图谱。", "clarification")
    same = old if old.get("category") == category else {}
    exclusion = re.search(r"(?:排除|避开|不要|不含)\s*[:：]?\s*(.+)", question)
    base = question[:exclusion.start()] if exclusion else question
    if exclusion:
        for marker in re.finditer(r"(?:[，,；;。]\s*)(?:使用|用|返回|给出|取前|对比|比较|top|用户|UserID|算法)", exclusion[1], re.I):
            base = base + " " + exclusion[1][marker.start():]
            break
    user = first_id(r"(?:user\s*(?:id)?|用户(?:\s*id)?)", base)
    movie = first_id(r"(?:movie\s*id|电影\s*(?:id)?)", base)
    if movie is None:
        movie = movie_in(graph, base)
    options = dict(same.get("options", {}))
    old_algorithms = same.get("algorithms", [])
    if (used and used != old_algorithms) or re.search(r"对照|对比|两种算法|都用", question):
        options.clear()
    if not used:
        used = old_algorithms if not re.search(r"对照|对比|两种算法|都用", question) else []
    for pattern, name in ((r"(?:alpha|阻尼(?:系数)?)\s*[:：=是为]?\s*(\d*\.\d+|\d+)", "alpha"),
                          (r"(?:resolution|分辨率)\s*[:：=是为]?\s*(\d*\.\d+|\d+)", "resolution"),
                          (r"(?:\bk\b|clusters|聚类数|社区数)\s*[:：=是为]\s*(\d+)", "clusters"),
                          (r"(?:rating_power|评分权重指数)\s*[:：=是为]\s*(\d+(?:\.\d+)?)", "rating_power"),
                          (r"(?:similarity_power|相似度指数)\s*[:：=是为]\s*(\d+(?:\.\d+)?)", "similarity_power"),
                          (r"(?:max_iter|最大迭代次数)\s*[:：=是为]\s*(\d+)", "max_iter")):
        match = re.search(pattern, question, re.I)
        if match:
            options[name] = int(match[1]) if name in ("clusters", "max_iter") else float(match[1])
    limit = re.search(r"(?:top\s*[-=]?\s*|前\s*|数量\s*[:：=]\s*)(\d+)|(?:返回|推荐|给(?:我|出)?)\s*(\d+)\s*(?:部|个|条)|改成\s*(\d+)\s*(?:部|个|条)", base, re.I)
    subject = re.sub(r'《[^》]+》|“[^”]+”|"[^"]+"', "", base)
    found_topics = genres_in(graph, subject)
    if len(found_topics) > 1 and category in ("link", "community"):
        raise GraphError("每次链接分析或社区子图分析请选择一个电影类型。", "clarification")
    topic = found_topics[0] if found_topics else same.get("topic")
    reset_target = re.search(r"全图|所有电影|全局|清除目标", question) and not (user or movie or found_topics)
    if reset_target:
        user, movie, topic = None, None, None
    elif user is not None and category == "link":
        movie, topic = None, found_topics[0] if found_topics else None
    elif movie is not None and category == "link":
        user, topic = None, found_topics[0] if found_topics else None
    else:
        user = user if user is not None else (None if found_topics and category == "link" else same.get("user_id"))
        movie = movie if movie is not None else (None if found_topics and category == "link" else same.get("movie_id"))
    excluded_movies = set(same.get("excluded_movies", []))
    excluded_genres = set(same.get("excluded_genres", []))
    if re.search(r"取消排除|清除排除|不再排除", question):
        excluded_movies.clear()
        excluded_genres.clear()
    elif exclusion:
        excluded_genres.update(genres_in(graph, exclusion[1]))
        excluded_id = re.search(r"(?:movie\s*id|电影\s*(?:id)?|编号|id)\s*[:：=#]?\s*(\d+(?:\s*[,，、]\s*\d+)*)", exclusion[1], re.I)
        if excluded_id:
            excluded_movies.update(map(int, re.findall(r"\d+", excluded_id[1])))
        excluded_title = movie_in(graph, exclusion[1])
        if excluded_title is not None:
            excluded_movies.add(excluded_title)
        if not (genres_in(graph, exclusion[1]) or excluded_id or excluded_title is not None):
            raise GraphError("请把排除条件写成电影类型、MovieID 或《片名》。", "clarification")
    community = first_id(r"(?:社区|群落)(?:\s*id)?", base)
    return {"category": category, "algorithms": used, "user_id": user, "movie_id": movie, "topic": topic,
            "community": (community if community is not None
                          else None if (movie is not None and movie != same.get("movie_id")) or reset_target
                          else same.get("community")),
            "top_k": int(next(g for g in limit.groups() if g)) if limit else same.get("top_k", 10),
            "excluded_movies": sorted(excluded_movies), "excluded_genres": sorted(excluded_genres), "options": options}
