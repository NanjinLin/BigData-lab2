/* Local print layout. Untrusted prompts and program listings are plain text. */
function buildReport({tasks, action, dataset, model, calls, implementation}) {
  const charts = ExperimentCharts;
  const {count, pct, names} = charts;
  const entries = Object.entries(tasks);
  const modes = ["standard", "ptc"];
  const sum = (mode,key) => entries.reduce((n,[,t])=>n+t[mode].usage[key],0);
  const change = v => (v<0 ? "增加 " : "减少 ")+pct(Math.abs(v));
  const seconds = m => (m.duration_ms/1000).toFixed(2);
  const sizes = r => [r.fit,r.validation,r.test].join(" / ");
  const {source} = dataset;
  let section;

  function add(tag,text,parent=section) {
    const el = document.createElement(tag);
    if (text!=null) el.textContent = text;
    parent.append(el);
    return el;
  }
  function page(tag,title) {
    section = add("section",null,document.body);
    const header = add("header");
    add("span","大数据分析 / 第四次迭代",header);
    add("span",tag,header);
    add("h1",title);
  }
  function table(headers,rows) {
    const grid = add("table");
    [headers,...rows].forEach((row,i)=>{
      const tr = add("tr",null,grid);
      for (const cell of row) add(i ? "td" : "th",cell,tr);
    });
  }
  function figure(svg,caption) {
    const fig = add("figure");
    fig.append(svg);
    add("figcaption",caption,fig);
  }

  const a = sum("standard","total_tokens"), b = sum("ptc","total_tokens");
  const requests = modes.reduce((n,m)=>n+sum(m,"model_requests"),0);
  const rank = [...entries].sort((x,y)=>y[1].saving_ratio-x[1].saving_ratio);
  const pairs = Object.fromEntries(entries.map(([key,r])=>[key,{
    standard:r.standard.usage.total_tokens,ptc:r.ptc.usage.total_tokens,saving_ratio:r.saving_ratio}]));

  page("01    实验结果","MovieLens 聚类与降维中的工具调用对照实验");
  add("p","同一分析任务交给 "+model+" 时，把循环和汇总放到程序中执行，能节省多少 Token？本实验在同一份 MovieLens 1M 净表上比较标准模式与程序化工具调用（PTC），分别考察单类和十类任务。");
  add("article","四项任务合计，标准模式使用 "+count(a)+" 个 Token，PTC 使用 "+count(b)+" 个，"+change(1-b/a)+"。两种模式各完成 "+calls/2+" 次业务分析，逐类核验结果一致。");
  figure(charts.overview(pairs),"图 1　全部横柱使用同一刻度。单类只分析 Action，十类任务在此基础上增加九种电影类型。");
  add("h2","八组运行的用量与耗时");
  table(["任务","模式","输入","输出","总 Token","模型请求","业务调用","耗时 / 秒"],
    entries.flatMap(([key,t])=>modes.map(m=>{
      const u=t[m].usage;
      return [key,charts.modes[m],count(u.input_tokens),count(u.output_tokens),count(u.total_tokens),
              u.model_requests,u.business_calls,seconds(t[m])];
    })));
  add("small","用量取自 "+requests+" 次模型响应的 usage。耗时从该模式发起模型请求前计至结果核对结束，包含业务计算，不含共享画像准备。");
  add("h2","如何读这组数字");
  add("p","四项合计"+(a>=b?"节省":"多用")+" "+count(Math.abs(a-b))+" 个 Token。合计节省率按两种模式的总量差除以标准模式总量计算，用量较大的任务占更高权重。单项节省率见图 1。");

  page("02    对照设计","固定数据、工具与任务提示词");
  add("h2","用户画像与全局划分");
  add("p","清洗规则 "+source.rule_version+" 产生 "+count(source.tables.ratings.output)+" 条有效评分。画像仅使用截至 "+source.T1+" 的 "+count(source.period_counts.train)+" 条。用户至少评分 20 次且至少有一条评分 ≥ 4。多类型高分电影在各类型分别计数，再除以该用户全部类型高分计数之和。18 维按英文类型名升序排列，未逐维标准化。");
  add("p","将 "+count(dataset.eligible_users)+" 名合格用户按编号升序排列，用 NumPy RandomState(42) 打乱，在 64% 和 80% 位置向下取整切分，得到拟合、验证、测试用户各 "+sizes(dataset.sizes)+" 人。各组再筛选对应类型高分次数 ≥ 5 的用户。同一用户可参与多种类型，不能将十行人数相加作为独立样本数。");
  add("h2","两条调用路径");
  add("p","每项任务以独立空会话开始，共用模型、服务商默认采样参数、数据划分和单类型 Python 工具。标准模式由模型发出独立函数调用，完整报告逐份回传。PTC 由模型写出 TypeScript，受限解释器循环执行同一工具，逐份提取摘要，最终回传摘要数组。两边都保存完整产物。");
  add("p","组内用户提示词完全一致。实现机制所需的系统指令和工具声明不同，相关消耗计入各自总量。下列文本取自实际运行记录。");
  for (const [key,t] of entries) {
    add("h2",key+"　"+names[key]);
    add("p",t.prompt).className="prompt";
  }

  const pca = action.pca, cluster = action.kmeans;
  const pRows = tasks["2.2"].rows, kRows = tasks["3.2"].rows;
  const failed = pRows.filter(r=>r.acceptance!=="通过");
  const sample = report=>report.audit.samples.find(s=>s.user_id===report.audit.worst_user_id);
  const p = sample(pca), k = sample(cluster);
  page("03    任务 2.1 与 2.2","PCA 降维后，相似用户还能找回多少？");
  add("p","仅用拟合集训练 PCA，并将拟合用户作为检索库。原空间与压缩空间分别按欧氏距离取前 10 名，距离并列取较小用户编号。以两份名单交集人数除以 10，对查询用户取平均。累计解释方差比与验证保留率均达 80% 时选最小候选维数，否则保留 18 维。");
  const six = pca.candidates.find(c=>c.dimensions===6);
  figure(charts.candidates(pRows[0],pca.candidates,true),"图 2　橙色虚线表示双指标阈值。Action 压到 6 维时，累计解释方差比为 "+pct(six.explained_variance_ratio)+"，验证近邻保留率为 "+pct(six.validation_retention)+"。前者衡量总体变异，后者直接检验相似用户检索。最终测试集不参与选维。");
  add("h2","十类独立测试");
  table(["类型","拟合 / 验证 / 测试","维数","压缩比","保留率","RMSE","验收","回退 / 抽查","用户 / 保留"],
    pRows.map(r=>[r.genre,sizes(r),r.dimensions,pct(r.compression_ratio),pct(r.test_retention),r.test_rmse.toFixed(5),
      r.acceptance,r.fallback_candidates+" / "+r.sample_size,r.worst_user_id+" / "+r.worst_retained]));
  add("small","压缩比为 1 − 维数 / 18。保留率和重构 RMSE 使用全测试集。末两列只统计按编号等距抽查的用户，保留少于 8 人为回退候选，末列为抽查中保留人数最少者。");
  add("article","测试保留率通过 "+(pRows.length-failed.length)+" 类。"+(failed.length ?
    "需复核的类型为 "+failed.map(r=>r.genre+"（"+pct(r.test_retention)+"）").join("、")+"。两种调用方式均得到这一结果，未用测试集重新选维。" : "所有类型均达到 80% 验收线。")+
    " Action 用户 "+p.user_id+" 的原始近邻中有 "+p.retained+" 人仍在压缩后的前十名，说明平均值会掩盖个体差异。");

  page("04    任务 3.1 与 3.2","K-means 如何划分用户偏好？");
  add("p","直接使用原始 18 维画像，按用户编号升序拟合。初始化采用 k-means++，固定种子 42，初始化 20 次，迭代上限 300，容差 0.0001，使用 Lloyd 算法。验证用户分给最近簇心，以全部验证用户的平均轮廓系数选 K，差距不超过 10⁻¹² 时选较小的 K。");
  figure(charts.candidates(kRows[0],cluster.candidates,false),"图 3　Action 以验证集选出 K = "+cluster.k+"。测试轮廓系数为 "+cluster.test_silhouette.toFixed(4)+"。系数接近 1 表示用户与同簇成员更相似，接近 0 表示分群边界模糊。这里衡量的是画像空间中的分群结构，推荐效果仍需另行评估。");
  add("h2","十类独立测试");
  table(["类型","拟合 / 验证 / 测试","K","验证轮廓","测试轮廓","平方距离","核查 / 抽查","用户 / 轮廓"],
    kRows.map(r=>[r.genre,sizes(r),r.k,r.validation_silhouette.toFixed(4),r.test_silhouette.toFixed(4),
      r.mean_squared_distance.toFixed(5),r.needs_review+" / "+r.sample_size,r.worst_user_id+" / "+r.worst_silhouette.toFixed(4)]));
  add("small","平方距离为测试画像到所分配拟合簇心的欧氏距离平方均值。个人轮廓系数基于全测试集计算。末列为抽查中轮廓系数最低的用户及其数值。");
  add("article","Action 抽查用户 "+k.user_id+" 属于簇 "+k.cluster+"，距簇心 "+k.distance.toFixed(4)+"，个人轮廓系数 "+k.silhouette.toFixed(4)+"。十种类型中有 "+kRows.filter(r=>r.needs_review>0).length+" 类的抽查样本出现负值。负值提示该用户与其他簇可能更接近，仍需结合偏好进行核查。");

  page("05    调用轨迹","模型读到了多少中间结果？");
  add("p","下面按执行轨迹统计业务结果的回传次数和 UTF-8 字节数。标准模式回传候选评价与抽查明细，PTC 回传报告摘要。字节数只描述结果载荷，模型实际计费或上下文长度不能由它直接换算。");
  table(["任务","模式","程序提交","业务调用","结果回传","回传字节","总结请求输入 Token"],
    entries.flatMap(([key,t])=>modes.map(m=>[key,charts.modes[m],t[m].usage.program_calls,
      t[m].usage.business_calls,t[m].feedback_count,count(t[m].bytes),count(t[m].answer_input)])));
  const batch = tasks["2.2"];
  add("h2","以十类降维为例");
  add("p","标准模式发出 "+batch.standard.usage.model_requests+" 次模型请求，PTC 发出 "+batch.ptc.usage.model_requests+
    " 次。两者均独立计算十类。总结请求的输入从 "+count(batch.standard.answer_input)+" 个 Token 变为 "+count(batch.ptc.answer_input)+
    " 个，"+change(1-batch.ptc.answer_input/batch.standard.answer_input)+"。这部分差异与完整报告留在本地、仅让模型读取摘要的执行轨迹相符。");
  add("pre",batch.ptc.program);
  add("small","代码取自任务 2.2 的成功提交。genres 是实验提供的有序类型列表，summarize 只从已完成报告中提取汇总字段。");
  const single=tasks["3.1"];
  add("h2","单次调用中的额外成本");
  add("p","在 Action 聚类中，标准模式输出 "+count(single.standard.usage.output_tokens)+" 个 Token，PTC 输出 "+count(single.ptc.usage.output_tokens)+
    " 个，包含程序生成和最终回答。两种模式分别耗时 "+seconds(single.standard)+" 秒和 "+seconds(single.ptc)+" 秒。程序生成也占用输出预算，Token 用量和等待时间应分开评估。");
  add("h2","从执行轨迹复核用量");
  add("p","在「四项总览」打开任务 2.2 的记录，切换到「执行轨迹」，按顺序累加每次请求的输入和输出。程序如经修正，失败尝试的用量也要计入。上表的字节数只统计成功返回的业务结果。");

  page("06    结果复核","怎样选择工具调用方式？");
  const gain = ([key,t])=>names[key]+"（"+change(t.saving_ratio)+"）";
  add("article","本轮节省率最高的是 "+gain(rank[0])+"，最低的是 "+gain(rank.at(-1))+"。四项输入合计从 "+count(sum("standard","input_tokens"))+" 变为 "+count(sum("ptc","input_tokens"))+"，输出合计从 "+count(sum("standard","output_tokens"))+" 变为 "+count(sum("ptc","output_tokens"))+"。");
  add("h2","适用场景与局限");
  for (const [one,many] of [["2.1","2.2"],["3.1","3.2"]]) {
    const delta=100*(tasks[many].saving_ratio-tasks[one].saving_ratio);
    add("p",names[many]+"的节省率比对应单类任务"+(delta>=0?"高":"低")+" "+Math.abs(delta).toFixed(2)+" 个百分点。"+
      (one==="2.1" ? "近邻两份名单可保留在本地，汇总时只需回退候选数、最差用户及保留数等字段。" :
        "聚类同样可以只回传选定 K、测试表现和核查统计，将各簇偏好与用户明细留作追溯。"));
  }
  add("p","重复步骤固定、明细多且输出字段明确时，适合用 PTC。若下一步依赖某位用户的具体近邻或单簇偏好，可直接读取报告再决定如何追问。每项只做了一次配对，先标准后 PTC，响应长度、网络和服务负载都可能影响结果，不能据此推断其他模型的节省率。");
  const leaders = cluster.clusters.map(c=>"簇 "+c.cluster+" 的首位偏好为 "+c.top_genres[0].genre);
  figure(charts.preferences(kRows[0],cluster.clusters),"图 4　同为 Action 偏好用户，"+leaders.join("，")+"。权重反映高分电影的类型构成。");
  add("h2","Harness 的职责与复核依据");
  add("p","本项目自建的 Harness 负责限定可用工具、校验参数与程序、按顺序执行并记录反馈。分析工具负责拟合和计算，模型负责组织调用和解释。导出前复核 "+calls+" 份单类报告、模型与明细校验值、模型回答关键数值和逐次用量。自由文本解释仍需人工判断。");
  table(["实验任务","对照记录编号","开始时间（UTC）"],entries.map(([key,t])=>[key+" "+names[key],t.id,t.started_at.slice(0,19).replace("T"," ")]));
  add("small","清洗任务 "+source.task_id+"　画像 "+dataset.dataset_id+"　工具版本 "+implementation.slice(0,16)+"　scikit-learn "+pca.versions.sklearn);
}
