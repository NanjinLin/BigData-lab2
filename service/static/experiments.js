/* Dialog lifecycle and requests. Each selection invalidates the previous poll. */
(() => {
  const el = name => $("exp-" + name);
  const dialog = el("dialog"), out = el("output"), views = ExperimentViews;
  const modes = {...ExperimentCharts.modes, both:"双模式对照"};
  const states = {running:"运行中", completed:"已完成", failed:"失败"};
  const url = () => "/api/tasks/" + encodeURIComponent(el("data").value) + "/experiments";
  let prompts = {}, ready = false, epoch = 0, timer, record, charts, view;

  function lock(busy) {
    const unavailable = !el("data").value || !Object.keys(prompts).length;
    el("start").disabled = busy || unavailable || !ready;
    el("start").textContent = busy ? "正在加载…" : "开始实验";
    el("new").disabled = busy || unavailable;
    for (const id of ["data","task","mode","prompt","history"]) el(id).disabled = busy;
  }

  function form(open) {
    el("form").hidden = !open;
    el("new").textContent = open ? "收起设置" : "＋ 新建实验";
    el("new").setAttribute("aria-expanded",String(open));
    dialog.scrollTop = 0;
  }

  function reset() {
    clearTimeout(timer);
    charts = record = null;
    view = "usage";
    out.replaceChildren();
    el("download").hidden = el("tabs").hidden = true;
    el("status").textContent = "";
    form(false);
    return ++epoch;
  }

  function error(err, token) {
    if (token !== epoch) return;
    el("status").textContent = err.message;
    lock(false);
  }

  async function downloadReport() {
    const pairs = Object.fromEntries(Object.entries(charts.pairs).map(([task,r])=>[task,r.id]));
    const response = await fetch(url()+"/"+record.id+"/report",jsonOptions("POST",{pairs}));
    if (!response.ok) throw new Error((await response.json()).error || "导出失败，请稍后重试。");
    const link = node("a");
    link.href = URL.createObjectURL(await response.blob());
    link.download = "第四次迭代_MovieLens聚类与降维工具调用对照实验.pdf";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  }

  function selectView(name) {
    const opened = view===name ? [...out.querySelectorAll("details")].map(d=>d.open) : [];
    view = name;
    for (const button of el("tabs").children) {
      button.setAttribute("aria-pressed",String(button.dataset.view === name));
      button.disabled = record.state === "running" && ["analysis","overview"].includes(button.dataset.view);
    }
    out.replaceChildren();
    for (const result of Object.values(record.results)) {
      if (result.error) out.append(views.warn(modes[result.mode]+" · "+result.error));
    }
    if (record.error) out.append(views.warn(record.error));
    if (view === "usage") views.usage(out,record);
    else if (view === "trace") views.trace(out,record);
    else if (!charts) out.append(views.note("正在读取图表数据…"));
    else if (charts.error) out.append(views.warn(charts.error));
    else if (view === "analysis") views.analysis(out,record,charts.details);
    else views.overview(out,record,charts.pairs,selectRun,downloadReport);
    out.querySelectorAll("details").forEach((d,i)=>{ if (opened[i]) d.open = true; });
  }

  function render() {
    const {task,mode,model,state,results,comparison,genres} = record;
    const calls = Object.values(results).reduce((n,r)=>n+r.usage.business_calls,0);
    const total = genres.length*(mode==="both" ? 2 : 1);
    const status = [task+" "+ExperimentCharts.names[task],modes[mode],model,states[state]];
    if (state === "running") status.push("业务调用 "+calls+" / "+total);
    if (comparison?.consistent) status.push("业务结果一致");
    if (comparison?.saving_ratio != null) status.push("数值核对通过");
    el("status").textContent = status.join("  ·  ");
    el("tabs").hidden = false;
    selectView(view);
  }

  async function loadRun(id, token) {
    try {
      const path = url()+"/"+id;
      const data = await api(path);
      if (token !== epoch) return;
      record = data;
      render();
      if (data.state === "running") {
        lock(true);
        timer = setTimeout(()=>loadRun(id,token),1400);
        return;
      }
      lock(false);
      el("download").hidden = false;
      el("download").href = path+"?download=1";
      const payload = await api(path+"/charts").catch(err=>({error:err.message}));
      if (token !== epoch) return;
      charts = payload;
      if (view === "analysis" || view === "overview") selectView(view);
    } catch (err) { error(err,token); }
  }

  function selectRun(id) {
    const token = reset();
    el("history").value = id;
    lock(true);
    el("status").textContent = "正在读取实验记录…";
    return loadRun(id,token);
  }

  function option(r) {
    const time = new Date(r.started_at).toLocaleString("zh-CN",{hour12:false});
    return new Option([r.task+" "+ExperimentCharts.names[r.task],modes[r.mode],time].join(" · "),r.id);
  }

  async function loadTask() {
    const token = reset();
    prompts = {};
    el("history").replaceChildren();
    lock(true);
    try {
      const data = await api(url());
      if (token !== epoch) return;
      prompts = data.prompts;
      el("prompt").value = prompts[el("task").value];
      for (const r of data.history) el("history").add(option(r));
      if (data.history.length) return selectRun(data.history[0].id);
      el("history").add(new Option("暂无实验记录",""));
      lock(false);
      el("status").textContent = "选择分析任务和调用模式，提交后可在这里查看用量、算法结果和执行轨迹。";
      form(true);
    } catch (err) { error(err,token); }
  }

  el("open").onclick = async () => {
    const token = reset();
    closeMobileMenu();
    dialog.showModal();
    lock(true);
    el("data").replaceChildren();
    el("history").replaceChildren();
    try {
      const [tasks,config] = await Promise.all([api("/api/tasks"),api("/api/model-config")]);
      if (token !== epoch) return;
      ready = config.configured;
      el("hint").textContent = ready ? config.model+" · 开始后将调用模型并消耗额度，关闭窗口仍在后台执行。" :
        "请先在左下角「模型设置」保存连接。查看历史记录无需配置。";
      for (const t of tasks.filter(t=>t.clean_table_available)) el("data").add(new Option(t.task_id,t.task_id));
      if (!el("data").value) {
        lock(false);
        el("status").textContent = "暂无带完整净表的清洗任务，请先在对话中完成清洗。";
        return;
      }
      if ([...el("data").options].some(o=>o.value === selectedTaskId)) el("data").value = selectedTaskId;
      await loadTask();
    } catch (err) { error(err,token); }
  };
  el("data").onchange = loadTask;
  el("new").onclick = () => form(el("form").hidden);
  el("task").onchange = () => { el("prompt").value = prompts[el("task").value]; };
  el("history").onchange = () => selectRun(el("history").value);
  el("close").onclick = () => dialog.close();
  dialog.onclose = reset;
  for (const button of el("tabs").children) button.onclick = () => {
    selectView(button.dataset.view);
    form(false);
  };
  el("form").onsubmit = async event => {
    event.preventDefault();
    if (el("start").disabled) return;
    const token = ++epoch;
    el("download").hidden = true;
    el("status").textContent = "正在提交实验…";
    lock(true);
    try {
      const body = {task:el("task").value,mode:el("mode").value,prompt:el("prompt").value};
      const run = await api(url(),jsonOptions("POST",body));
      if (token !== epoch) return;
      if (!el("history").value) el("history").replaceChildren();
      el("history").add(option({...body,id:run.id,started_at:Date.now()}),0);
      await selectRun(run.id);
    } catch (err) {
      if (token === epoch && record) el("download").hidden = false;
      error(err,token);
    }
  };
})();
