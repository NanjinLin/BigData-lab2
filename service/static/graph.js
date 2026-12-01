"use strict";

const $ = id => document.getElementById(id);
const states = {
  completed: "已完成", ready: "可运行", running: "运行中", unavailable: "数据不可用", not_completed: "未完成",
  failed: "失败", clarification: "需要补充", unknown_target: "目标不存在", invalid_input: "参数无效",
  insufficient_history: "历史不足", insufficient_candidates: "候选不足", insufficient_connections: "有效连接不足",
  unsupported: "工具未登记", partial: "部分完成"
};
const categories = {
  recommendation: ["电影推荐", "为用户2216推荐8部电影，排除恐怖片", "内容推荐 / Item-Item CF"],
  community: ["电影社区", "比较电影 MovieID 1 的社区归属", "K-Means / Louvain"],
  link: ["链接分析", "对比科幻主题的链接分析，返回前8名", "PageRank / 主题敏感 PageRank"]
};
const metrics = {
  precision_at_10: "Precision@10", recall_at_10: "Recall@10", ndcg_at_10: "NDCG@10", catalog_coverage: "目录覆盖率",
  evaluated_users: "评价用户数", modularity: "加权模块度", within_edge_share: "社区内边比例",
  scope_nodes: "范围节点", edges: "投影边", communities: "社区数", connected_nodes: "有边节点",
  isolated_nodes: "孤立节点", connected_components: "连通分量", density: "边密度", iterations: "迭代次数",
  l1_residual: "L1 残差", score_sum: "全图概率和", scored_nodes: "有分数节点", seconds: "用时 / 秒",
  shared_projection_and_genre_arrays_bytes: "共享数值数组 / 字节", clusters: "社区数", rating_power: "评分权重指数",
  similarity_power: "相似度指数", resolution: "分辨率", alpha: "阻尼系数", tolerance: "收敛阈值", max_iter: "最大迭代",
  n_init: "初始化次数", seed: "随机种子", sqlite_integrity: "数据库完整性", foreign_keys: "外键完整性",
  rating_count: "评分数量一致", all_events_within_T1: "评分均位于训练期", analysis_coverage: "画像产物覆盖一致",
  input_hashes: "前置文件摘要一致", all_clean_users: "净表用户", all_clean_movies: "净表电影",
  users_without_profile: "训练历史不足的用户", movies_missing_genre: "类型缺失的电影",
  movies_isolated_in_projection: "投影孤立电影", users_without_training_ratings: "无训练评分的净表用户",
  movies_without_training_ratings: "无训练评分的净表电影", movies_without_known_genres: "无已知类型的电影",
  missing_user_attributes: "用户属性缺失", build_seconds: "构建用时 / 秒"
};
const stages = {
  verify_inputs: "校验净表与迭代二产物", build_projection: "构建电影投影", write_and_validate_graph: "写入并校验图谱"
};
let active = null;
let previous = null;
let running = false;
let available = false;
let graphReady = false;
let timer = null;
let last = {};

function node(tag, text = "", className = "") {
  const element = document.createElement(tag);
  if (text !== "") element.textContent = text;
  if (className) element.className = className;
  return element;
}

function format(value) {
  if (typeof value === "boolean") return value ? "通过" : "未通过";
  if (typeof value !== "number") return value ?? "—";
  if (Number.isInteger(value)) return new Intl.NumberFormat("zh-CN").format(value);
  if (Math.abs(value) < 0.0001) return value.toExponential(2);
  return value.toFixed(6).replace(/0+$/, "").replace(/\.$/, "");
}

function chip(state) {
  const badge = node("span", states[state] || state, "status");
  badge.dataset.state = state;
  return badge;
}

function details(label, contents) {
  const block = node("details");
  block.append(node("summary", label), contents);
  return block;
}

function tiles(values) {
  const box = node("div", "", "metrics");
  Object.entries(values).forEach(([name, value]) => {
    const tile = node("div");
    tile.append(node("span", metrics[name] || name), node("strong", format(value), "number"));
    box.append(tile);
  });
  return box;
}

function textList(values) {
  const list = node("ul", "", "small-list");
  values.forEach(value => list.append(node("li", value)));
  return list;
}

async function request(path, data) {
  const options = data ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)} : {};
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw Object.assign(new Error(result.error || "请求失败。"), {state: result.state});
  return result;
}

function endpoint(task, path) {
  return "/api/tasks/" + encodeURIComponent(task) + "/graph/" + path;
}

function refreshButtons() {
  $("submit").disabled = running || !available;
  $("reset").disabled = running || !previous;
  $("dataset").disabled = running || !$("dataset").value;
  document.querySelectorAll("[data-question]").forEach(button => {
    button.disabled = running || !(button.dataset.question.startsWith("浏览") ? graphReady : available);
  });
}

function drawTaskStates() {
  const list = $("task-states");
  list.replaceChildren();
  Object.entries(categories).forEach(([key, [label, question, description]]) => {
    const item = node("div", "", "task");
    const line = node("div", "", "tool-head");
    line.append(node("strong", label), chip(last[key] || (available ? "ready" : "not_completed")));
    const suggestion = node("button", description + " ↗", "suggest");
    suggestion.type = "button";
    suggestion.dataset.question = question;
    item.append(line, suggestion);
    list.append(item);
  });
}

function showStatus(data) {
  available = Boolean(data.can_query);
  graphReady = Boolean(data.graph);
  const badge = $("graph-state");
  badge.textContent = data.graph ? "图谱已校验" : states[data.state] || "未完成";
  badge.dataset.state = data.state;
  $("graph-version").textContent = data.graph?.graph_version || "";
  $("build").disabled = !data.can_build || running;
  const phase = data.stage || "";
  const evaluation = phase.match(/^(validation|test)_(.+)$/);
  const message = data.build?.reason || data.reason || stages[phase]
    || (evaluation ? (evaluation[1] === "validation" ? "验证期选参 · " : "测试期评价 · ") + evaluation[2] : "")
    || (data.graph && !available ? "六个算法的离线评价尚未登记。" : "");
  $("graph-reason").textContent = message;
  $("graph-reason").hidden = !message;
  $("stats").replaceChildren();
  $("provenance").hidden = !data.graph;
  if (data.graph) {
    const graph = data.graph;
    const counts = [graph.entities.users, graph.entities.movies, graph.entities.genres,
                    graph.relationships.ratings, graph.relationships.projected_movie_edges];
    ["训练用户", "训练电影", "电影类型", "训练评分边", "共喜欢投影边"].forEach((label, i) => {
      const stat = node("div", "", "stat");
      stat.append(node("strong", format(counts[i])), node("span", label));
      $("stats").append(stat);
    });
    const coverage = Object.fromEntries(Object.entries(graph.coverage).filter(([, value]) => typeof value === "number"));
    const anomalies = Object.fromEntries(Object.entries(graph.anomalies).filter(([, value]) => typeof value === "number"));
    const nested = $("provenance-body");
    nested.replaceChildren(
      node("p", "训练截止 " + graph.source.T1 + " · 验证截止 " + graph.source.T2, "mono"),
      node("p", graph.attribute_note, "muted"),
      tiles({...graph.validation, ...coverage, ...anomalies, build_seconds: graph.build_seconds}),
      textList(["用户分析派生记录 " + format(graph.relationships.user_analysis) + " 条",
                "电影所属类型 " + format(graph.relationships.movie_genres) + " 条",
                "分类实验 " + graph.classification_experiment, "画像实验 " + graph.preferences_experiment]),
      textList(graph.sources.map(s => "#" + s.id + " · " + (s.kind === "fact" ? "数据事实" : "派生结果")
        + " · " + s.path + " · " + s.version + " · 截止 " + s.cutoff)));
    if (data.evaluation_policy) {
      const policy = data.evaluation_policy;
      nested.append(details("离线评价口径", textList([policy.selection, policy.pool, policy.community_proxy, policy.link_proxy])));
    }
  }
  drawTaskStates();
  refreshButtons();
}

async function status() {
  clearTimeout(timer);
  if (!active) {
    showStatus({state: "unavailable", reason: "未找到已完成的清洗任务。请先在数据 Agent 中完成数据清洗。"});
    return;
  }
  const current = active;
  try {
    const data = await request(endpoint(current, "status"));
    if (current !== active) return;
    showStatus(data);
    if (data.state === "running") timer = setTimeout(status, 1000);
  } catch (error) {
    if (current === active) showStatus({state: "unavailable", reason: error.message});
  }
}

function ranking(tool, sources) {
  const list = node("ol", "", "rankings");
  tool.rows.forEach(film => {
    const item = node("li");
    const heading = node("div", "", "film");
    heading.append(node("strong", film.title), node("span", format(film.score), "number"));
    item.append(heading, node("p", "MovieID " + film.movie_id + " · " + film.genres.join(" / "), "topics"));
    if (film.evidence?.length) {
      const list = node("ul", "", "evidence");
      film.evidence.forEach(e => {
        const origin = sources[e.rating.source_id];
        const time = new Date(e.rating.timestamp * 1000).toISOString();
        const desc = e.kind === "shared_genres" ? "共同类型 " + e.shared_genres.join(" / ") + "［来源 #2］"
          : "共同高分用户 " + e.common_training_users + " 人 · 边权 " + format(e.movie_similarity) + "［来源 #4］";
        const element = node("li", e.history.title + "（MovieID " + e.history.movie_id + "） · "
          + e.rating.rating + " 分 · " + time + " · " + origin.path + "［#" + origin.id + "］ · " + desc);
        if (e.co_like_examples?.length) {
          element.append(details("共同高分记录", textList(e.co_like_examples.map(pair =>
            pair.map(r => "UserID " + r.user_id + " → MovieID " + r.movie_id + "（" + r.rating + " 分，"
              + new Date(r.timestamp * 1000).toISOString() + "）").join(" / ")))));
        }
        list.append(element);
      });
      item.append(details("查看图谱证据", list));
    }
    list.append(item);
  });
  return list;
}

const colours = ["#8ed9b3", "#ffd27d", "#98c9f2", "#e8aacc", "#c7d88c", "#c3b2ec"];

function diagram(graph, evidence = null) {
  const figure = node("figure", "", "plot");
  const caption = node("figcaption", evidence
    ? "用户 → 电影 → 类型。点击节点查看名称和编号。"
    : "电影节点按社区着色，连线来自训练共喜欢投影。点击节点查看影片。");
  const canvas = node("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", caption.textContent);
  figure.append(canvas, caption);
  let displayed = [];
  const draw = () => {
    const box = canvas.getBoundingClientRect();
    if (!box.width) return;
    const w = box.width, h = box.height, scale = window.devicePixelRatio;
    canvas.width = w * scale;
    canvas.height = h * scale;
    const ctx = canvas.getContext("2d");
    ctx.scale(scale, scale);
    let links;
    if (evidence) {
      const types = [...new Set(evidence.movie_genres.map(r => r.genre))].sort();
      displayed = (evidence.user_id == null ? [] : [{key: "user", label: "UserID " + evidence.user_id,
        x: w * .12, y: h * .5, color: colours[2]}]).concat(
        graph.nodes.map((film, i) => ({key: film.movie_id, label: film.title + " · ID " + film.movie_id, short: String(film.movie_id),
          x: w * .47, y: h * (i + 1) / (graph.nodes.length + 1), color: colours[0]})),
        types.map((genre, i) => ({key: genre, label: genre, short: genre, x: w * .73,
          y: h * (i + 1) / (types.length + 1), color: colours[1]})));
      links = [...evidence.ratings.map(r => ["user", r.movie_id]), ...evidence.movie_genres.map(r => [r.movie_id, r.genre])];
    } else {
      displayed = graph.nodes.map((film, i) => {
        const angle = Math.PI * 2 * i / graph.nodes.length - Math.PI / 2;
        return {key: film.movie_id, label: film.title + " · ID " + film.movie_id + " · 社区 " + film.community,
          short: String(film.movie_id), x: w / 2 + Math.cos(angle) * w * .36, y: h / 2 + Math.sin(angle) * h * .39,
          color: colours[(film.community - 1) % colours.length]};
      });
      links = graph.edges.map(e => [e.from, e.to]);
    }
    const index = new Map(displayed.map(item => [item.key, item]));
    ctx.strokeStyle = "#88b2a04d";
    for (const [a, b] of links) {
      const from = index.get(a), to = index.get(b);
      if (!from || !to) continue;
      ctx.beginPath(); ctx.moveTo(from.x, from.y); ctx.lineTo(to.x, to.y); ctx.stroke();
    }
    ctx.font = "11px Segoe UI";
    ctx.textBaseline = "middle";
    for (const item of displayed) {
      ctx.fillStyle = item.color;
      ctx.beginPath(); ctx.arc(item.x, item.y, 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillText(item.short || item.label, item.x + 7, item.y);
    }
  };
  const resize = new ResizeObserver(draw);
  resize.observe(canvas);
  figure.addEventListener("graph-dispose", () => resize.disconnect());
  canvas.addEventListener("click", event => {
    const bounds = canvas.getBoundingClientRect();
    const match = displayed.find(p => Math.hypot(event.clientX - bounds.left - p.x, event.clientY - bounds.top - p.y) < 14);
    if (match) caption.textContent = match.label;
  });
  return figure;
}

function communityCards(tool) {
  const output = node("div");
  if (tool.focus_movie) {
    output.append(node("p", tool.focus_movie.title + " → 社区 " + tool.focus_movie.community, "muted"));
  }
  output.append(tiles(tool.graph_statistics), diagram(tool.subgraph));
  output.append(details("查看子图节点与边", textList([
    ...tool.subgraph.nodes.map(m => m.title + " · MovieID " + m.movie_id + " · 社区 " + m.community),
    ...tool.subgraph.edges.map(e => e.from + " ↔ " + e.to + " · 共喜欢 " + e.common_training_users + " 人 · 边权 " + format(e.weight))])));
  for (const community of tool.communities) {
    const section = node("div", "", "community");
    const content = node("div");
    content.append(node("p", "高频类型 " + Object.entries(community.genres).map(([genre, n]) => genre + " " + n).join(" / ")),
      node("p", "社区内边 " + format(community.internal_edges)),
      textList(community.representatives.map(m => m.title + " · MovieID " + m.movie_id)));
    section.append(details("社区 " + community.community + " · " + format(community.size) + " 部电影", content));
    output.append(section);
  }
  return output;
}

function toolCard(tool, sources) {
  const card = node("article", "", "tool");
  const heading = node("div", "", "tool-head");
  heading.append(node("h3", tool.name), chip(tool.state));
  card.append(heading);
  if (tool.message) card.append(node("p", tool.message, "muted"));
  if (tool.score_meaning) card.append(node("p", tool.score_meaning, "muted"));
  if (tool.rows) card.append(ranking(tool, sources));
  if (tool.communities) card.append(communityCards(tool));
  const measurement = node("div");
  if (tool.parameters) {
    measurement.append(node("p", tool.rationale, "muted"), tiles(tool.parameters));
  }
  if (tool.convergence) measurement.append(tiles(tool.convergence));
  if (tool.resources) measurement.append(tiles(tool.resources));
  if (tool.evaluation_scope) measurement.append(node("p", tool.evaluation_scope, "muted"));
  if (tool.evaluation) {
    for (const [key, label] of [["validation", "验证期"], ["test", "测试期"]]) {
      measurement.append(node("p", label, "muted"), tiles(tool.evaluation[key]));
    }
  }
  if (measurement.childElementCount) card.append(details("算法参数、评价与开销", measurement));
  return card;
}

function turn(question, data, error) {
  const element = node("section", "", "turn");
  const header = node("div", "", "question-row");
  header.append(node("h3", question));
  if (data) {
    const link = node("a", "下载本轮结果");
    link.href = endpoint(data.task_id, "results/" + data.run_id);
    header.append(link);
  }
  element.append(header);
  if (error) {
    element.append(chip(error.state || "failed"), node("p", error.message, "message"));
    return element;
  }
  element.append(node("p", "图谱 " + data.graph_version, "mono"));
  if (data.graph_sample) {
    const sample = data.graph_sample;
    element.append(diagram(sample.subgraph, sample), details("已登记的训练评分与类型关系", textList([
      ...sample.ratings.map(r => "UserID " + r.user_id + " → MovieID " + r.movie_id + " · " + r.rating
        + " 分 · " + new Date(r.timestamp * 1000).toISOString() + " · 来源 #3"),
      ...sample.films.map(m => m.title + " · MovieID " + m.movie_id + " → " + m.genres.join(" / ") + " · 来源 #2")])));
    return element;
  }
  const cards = node("div", "", "tools");
  const sources = Object.fromEntries(data.sources.map(source => [source.id, source]));
  data.tools.forEach(tool => cards.append(toolCard(tool, sources)));
  element.append(cards);
  if (data.comparison) {
    const compare = data.comparison;
    const label = "jaccard" in compare
      ? "排序对照 · 共同电影 " + compare.shared_movies.length + " 部 · Jaccard " + format(compare.jaccard)
      : "划分对照 · " + format(compare.shared_assigned_nodes) + " 个共同节点 · ARI " + format(compare.adjusted_rand_index);
    element.append(node("p", label, "muted"));
  }
  return element;
}

function reset() {
  previous = null;
  last = {};
  $("question").value = "";
  $("context").textContent = "可指定算法、目标、数量和排除条件。";
  $("answers").querySelectorAll("figure").forEach(fig => fig.dispatchEvent(new Event("graph-dispose")));
  $("answers").replaceChildren();
  drawTaskStates();
  refreshButtons();
}

document.addEventListener("click", event => {
  const button = event.target.closest("[data-question]");
  if (button) {
    $("question").value = button.dataset.question;
    $("question").focus();
    if (button.dataset.question.startsWith("浏览") && graphReady && !available) {
      $("ask").dispatchEvent(new Event("submit", {cancelable: true}));
    }
  }
});

$("dataset").addEventListener("change", () => {
  active = $("dataset").value;
  available = graphReady = false;
  reset();
  status();
});

$("reset").addEventListener("click", reset);
$("build").addEventListener("click", async () => {
  $("build").disabled = true;
  try {
    const data = await request(endpoint(active, "build"), {});
    reset();
    showStatus(data);
    await status();
  } catch (error) {
    showStatus({state: "failed", reason: error.message, can_build: true});
  }
});

$("ask").addEventListener("submit", async event => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || running || !(available || graphReady && question.startsWith("浏览"))) return;
  running = true;
  $("context").textContent = "正在调用图谱工具…";
  const kind = Object.keys(categories).find(key => categories[key][1] === question);
  if (kind) last[kind] = "running";
  drawTaskStates();
  refreshButtons();
  try {
    const data = await request(endpoint(active, "ask"), {question, previous});
    previous = data.run_id;
    last[data.intent.category] = data.state;
    $("answers").prepend(turn(question, data));
    $("question").value = "";
    $("context").textContent = "可继续追问，例如“改成前5名”或“用另一种算法对照”。";
  } catch (error) {
    if (kind) last[kind] = error.state || "failed";
    $("answers").prepend(turn(question, null, error));
    $("context").textContent = "可以修改问题后再次提交。";
  } finally {
    running = false;
    drawTaskStates();
    refreshButtons();
  }
});

(async () => {
  try {
    const tasks = (await request("/api/tasks")).filter(task => task.state === "completed");
    if (tasks.length) {
      $("dataset").replaceChildren(...tasks.map(task => {
        const option = node("option", task.task_id + (task.clean_table_available ? "" : " · 缺本地净表"));
        option.value = task.task_id;
        return option;
      }));
      $("dataset").value = (tasks.find(task => task.clean_table_available) || tasks[0]).task_id;
      active = $("dataset").value;
    } else {
      $("dataset").replaceChildren(node("option", "暂无已完成任务"));
    }
    await status();
  } catch (error) {
    showStatus({state: "unavailable", reason: error.message});
  }
})();
