/* Views own DOM only. Experiments.js owns requests, polling and selection. */
(() => {
  const charts = ExperimentCharts;
  const {modes,count,pct,names} = charts;
  const fixed = (n,d=4) => Number.isFinite(n) ? n.toFixed(d) : "—";
  const duration = ms => ms == null ? "—" : fixed(ms/1000,1)+" s";
  const note = text => node("p","exp-note",text);
  const warn = text => node("p","exp-warn",text);
  const heading = text => node("h3","",text);

  function table(headers, rows) {
    const wrap = node("div","detail-table-wrap"), grid = node("table","detail-table");
    for (const [i, values] of [headers,...rows].entries()) {
      const tr = node("tr");
      for (const value of values) {
        const cell = node(i ? "td" : "th");
        cell.append(value ?? "—");
        tr.append(cell);
      }
      grid.append(tr);
    }
    wrap.append(grid);
    return wrap;
  }

  function fold(title,content) {
    const item = node("details");
    item.append(node("summary","",title),content);
    return item;
  }

  function stats(entries) {
    const panel = node("div","exp-stats");
    for (const [name,value,tone] of entries) {
      const card = node("div",tone);
      card.append(node("small","",name),node("strong","",value));
      panel.append(card);
    }
    return panel;
  }

  function figure(svg,file) {
    const figure = node("figure","exp-chart"), wrap = node("div","exp-scroll");
    const save = node("button","text-button","下载 SVG");
    save.type = "button";
    save.onclick = () => {
      const xml = new XMLSerializer().serializeToString(svg);
      const link = node("a");
      link.href = URL.createObjectURL(new Blob([xml],{type:"image/svg+xml;charset=utf-8"}));
      link.download = file+".svg";
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),1000);
    };
    wrap.append(svg);
    figure.append(wrap,save);
    return figure;
  }

  function picker(options,selected,caption,change) {
    const label = node("label","exp-picker",caption), select = node("select");
    for (const [value,text] of options) select.add(new Option(text,value));
    select.value = selected;
    select.onchange = () => change(select.value);
    label.append(select);
    return label;
  }

  function usage(out,data) {
    const results = Object.values(data.results), c = data.comparison;
    const items = results.map(r=>[modes[r.mode]+" Token",count(r.usage.total_tokens)]);
    if (c?.saving_ratio != null) {
      const increase = c.saving_ratio < 0;
      items.push([increase ? "PTC 用量增加" : "PTC 用量节省",pct(Math.abs(c.saving_ratio)),increase ? "increase" : "saving"]);
    } else if (results.length===1) {
      const r = results[0];
      items.push(["模型请求",r.usage.model_requests],["业务调用",r.usage.business_calls+" / "+data.genres.length]);
    }
    if (items.length) out.append(stats(items));
    if (c?.reasons.length) out.append(warn("暂不计算节省率。"+c.reasons.join("，")+"。"));
    if (results.length) {
      out.append(figure(charts.tokens(results),data.id+"-tokens"),
        table(["模式","输入","输出","总 Token","模型请求","业务调用","程序提交","耗时"],results.map(r=>{
          const u = r.usage;
          return [modes[r.mode],count(u.input_tokens),count(u.output_tokens),count(u.total_tokens),
            u.model_requests,u.business_calls+" / "+data.genres.length,u.program_calls,duration(r.duration_ms)];
        })));
    }
    out.append(fold("原始提示词",node("p","exp-answer",data.prompt)));
    for (const r of results) {
      if (r.state === "completed" && r.usage.total_tokens == null) out.append(warn("模型没有返回完整的 Token 统计。"));
      if (r.verified === false) out.append(warn(modes[r.mode]+"汇总未通过核对，请以算法结果为准。"));
      if (r.analysis) out.append(fold(modes[r.mode]+" · 模型分析",node("p","exp-answer",r.analysis)));
    }
  }

  function overview(out,data,pairs,jump,download) {
    const actions = node("div","exp-line");
    const missing = Object.keys(names).filter(t=>!pairs[t]);
    const status = note(missing.length ? "待补齐双模式对照 "+missing.join("、") : "四项对照已齐，可离线核验并导出匿名报告。");
    const button = node("button","primary-button","验收并下载 PDF");
    button.disabled = missing.length > 0;
    button.onclick = async () => {
      button.disabled = true;
      status.textContent = "正在核验原始记录、用量及模型产物…";
      try {
        await download();
        status.textContent = "8 组实验、44 次业务调用核验通过，报告已生成。";
      } catch (error) { status.textContent = error.message; }
      finally { button.disabled = false; }
    };
    actions.append(status,button);
    out.append(actions);
    out.append(note("同一清洗任务下，按模型、参数、画像、划分和工具版本匹配。优先展示当前记录，其余取最近 30 条中各项最新的有效对照。"));
    if (!Object.keys(pairs).length) {
      out.append(note("暂无可比记录。完成一次双模式对照并通过核对后，可在这里查看。"));
      return;
    }
    out.append(figure(charts.overview(pairs),data.id+"-overview"));
    const rows = Object.entries(names).map(([key,name])=>{
      const p = pairs[key];
      if (!p) return [key+" · "+name,"—","—","—","暂无记录",""];
      const button = node("button","text-button","查看记录");
      button.onclick = () => jump(p.id);
      return [key+" · "+name,count(p.standard),count(p.ptc),pct(p.saving_ratio),
        new Date(p.started_at).toLocaleString("zh-CN"),button];
    });
    out.append(table(["任务","标准模式","PTC","节省率","开始时间",""],rows));
  }

  function metrics(rows, pca) {
    const headers = pca ? ["维数","压缩比","保留率","RMSE","验收","回退人数"] :
      ["K","验证轮廓","测试轮廓","平均平方距离","核查人数"];
    return table(["类型","拟合 / 验证 / 测试",...headers,"抽查","最差用户",pca ? "保留数" : "个人轮廓"],
      rows.map(r=>[r.genre,[r.fit,r.validation,r.test].join(" / "),
        ...(pca ? [r.dimensions,pct(r.compression_ratio),pct(r.test_retention),fixed(r.test_rmse,6),r.acceptance,r.fallback_candidates] :
        [r.k,fixed(r.validation_silhouette),fixed(r.test_silhouette),fixed(r.mean_squared_distance,6),r.needs_review]),
        r.sample_size,r.worst_user_id,pca ? r.worst_retained : fixed(r.worst_silhouette)]));
  }

  function candidatePanel(panel,row,detail,pca) {
    panel.replaceChildren();
    if (!detail?.candidates?.length) {
      panel.append(note(detail?.error || "本条记录没有可用的候选指标。"));
      return;
    }
    const points = detail.candidates;
    panel.append(stats(pca ? [["推荐维数", row.dimensions == null ? "—" : row.dimensions+" 维"],["测试保留率",pct(row.test_retention)],
      ["测试验收",row.acceptance,row.acceptance==="通过" ? "saving" : "increase"]] :
      [["选定簇数",row.k ?? "—"],["测试轮廓系数",fixed(row.test_silhouette)],["抽查需核查",count(row.needs_review)]]));
    panel.append(figure(charts.candidates(row,points,pca),row.experiment_id+"-selection"));
    const desc = pca ? "虚线表示 80% 阈值，选择两项指标同时达标的最小维数。未达标时保留原始 18 维。" :
      "按验证集平均轮廓系数选 K，分数并列时取较小的簇数。";
    panel.append(note(desc));
    const headers = pca ? ["维数","累计解释方差比","验证保留率","验证 RMSE","说明"] : ["K","验证轮廓系数","说明"];
    panel.append(fold("候选指标明细",table(headers,points.map(p=>pca ?
      [p.dimensions,pct(p.explained_variance_ratio),pct(p.validation_retention),fixed(p.validation_rmse,6),p.reason || (p.qualified ? "达标" : "未达标")] :
      [p.k,fixed(p.validation_silhouette),p.reason || (p.k===row.k ? "选定" : "—")]))));
    if (detail.clusters?.length) panel.append(figure(charts.preferences(row,detail.clusters),row.experiment_id+"-weights"));
  }

  function analysis(out,data,details) {
    const results = Object.values(data.results).filter(r=>r.rows.length);
    if (!results.length) return out.append(note("还没有可展示的分析结果。"));
    const pca = data.task.startsWith("2");
    const content = node("div");
    function show(result) {
      content.replaceChildren();
      if (result.rows.length>1) content.append(figure(charts.genreBars(result.rows,pca),data.id+"-"+result.mode+"-genres"));
      content.append(fold("查看完整指标与抽查统计",metrics(result.rows,pca)));
      for (const row of result.rows) if (row.reason) content.append(warn(row.genre+" · "+row.reason));
      const panel = node("div"), render = r=>candidatePanel(panel,r,details[r.experiment_id],pca);
      const controls = node("div","exp-line");
      controls.append(heading(pca ? "维数选择" : "簇数与偏好"));
      if (result.rows.length>1) controls.append(picker(result.rows.map(r=>[r.genre,r.genre]),result.rows[0].genre,
        "电影类型", genre=>render(result.rows.find(r=>r.genre===genre))));
      content.append(controls,panel);
      render(result.rows[0]);
    }
    if (results.length>1 && !data.comparison?.consistent) {
      out.append(picker(results.map(r=>[r.mode,modes[r.mode]]),results[0].mode,
        "查看模式",mode=>show(data.results[mode])));
    }
    out.append(content);
    show(results[0]);
  }

  function trace(out,data) {
    const grid = node("div","exp-traces");
    for (const result of Object.values(data.results)) {
      const section = node("section"), list = node("ol");
      section.append(heading(modes[result.mode]+" · "+result.usage.business_calls+" 次业务调用"),list);
      for (const e of result.events) {
        const item = node("li", "exp-event "+e.kind);
        if (e.kind === "model") {
          item.append(e.phase === "plan" ? "模型请求" : "模型总结");
          if (e.usage) item.append(note("输入 "+count(e.usage.input_tokens)+" · 输出 "+count(e.usage.output_tokens)+" Token"));
          else item.append(note(e.duration_ms == null ? "等待响应" : "用量不可用"));
        }
        if (e.kind === "business") {
          item.append(e.genre+" · "+e.tool);
          if (e.status !== "completed") item.append(note(e.status || (e.duration_ms == null ? "执行中" : "未完成")));
        }
        if (e.kind === "feedback") item.append("回传"+({summary:"摘要",full_report:"完整报告",error:"程序错误"}[e.form])+" · "+count(e.bytes)+" 字节");
        if (e.kind === "program") item.append(fold("模型生成的 TypeScript",node("pre","",e.source)));
        if (e.error) item.append(warn(e.error));
        const time = new Date(e.at).toLocaleTimeString("zh-CN",{hour12:false});
        item.append(node("small","",time+(e.duration_ms == null ? "" : " · "+count(e.duration_ms)+" ms")));
        list.append(item);
      }
      grid.append(section);
    }
    out.append(grid);
  }

  globalThis.ExperimentViews = {usage,overview,analysis,trace,note,warn};
})();
