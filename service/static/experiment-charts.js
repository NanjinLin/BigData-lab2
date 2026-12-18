/* Pure SVG renderers. Keep the labels, scales and legend in the downloaded graphic. */
(() => {
  const {svgNode, root, label, line, title, colors, genres, valid} = MovieLensCharts.drawing;
  const blue = "#3269ad", teal = "#168577", amber = "#b47023";
  const count = v => valid(v) ? v.toLocaleString("zh-CN") : "—";
  const pct = v => valid(v) ? (v * 100).toFixed(2) + "%" : "—";
  const names = {"2.1":"PCA 单类", "2.2":"PCA 十类", "3.1":"K-means 单类", "3.2":"K-means 十类"};
  const modes = {standard:"标准模式", ptc:"PTC"};
  const rect = (x,y,width,height,fill,rx=3) => svgNode("rect",{x,y,width,height,fill,rx});
  const ink = {fill:colors.ink, "font-weight":600};

  function frame(caption, height, legend=[]) {
    const svg = root(caption,height);
    label(svg,caption,16,26,"start",{...ink,"font-size":16});
    legend.forEach(([name,color],i) => {
      const x = 887 - (legend.length-i)*132;
      svg.append(rect(x,15,11,11,color));
      label(svg,name,x+17,26);
    });
    return svg;
  }

  function tokens(results) {
    const svg = frame("Token 构成",54+results.length*50,[["输入",blue],["输出",teal]]);
    const max = Math.max(1,...results.map(r => r.usage.total_tokens || 0));
    results.forEach(({mode,usage:u},i) => {
      const y = 64 + 50*i;
      label(svg,modes[mode],16,y+4,"start",ink);
      if (!valid(u.total_tokens)) {
        label(svg,"暂无完整用量",122,y+4);
        return;
      }
      let x = 122;
      svg.append(rect(x,y-11,626,22,"#f0f4fa"));
      for (const [name,value,color] of [["输入",u.input_tokens,blue],["输出",u.output_tokens,teal]]) {
        const w = 626*value/max;
        svg.append(title(rect(x,y-11,w,22,color,1),name+" "+count(value)));
        if (w > 80) label(svg,count(value),x+w/2,y+4,"middle",{fill:"#fff"});
        x += w;
      }
      label(svg,count(u.total_tokens),878,y+4,"end",ink);
    });
    return svg;
  }

  function overview(pairs) {
    const svg = frame("四项任务 · 总 Token",326,[["标准模式",blue],["PTC",teal]]);
    const max = Math.max(1,...Object.values(pairs).flatMap(r => [r.standard,r.ptc]));
    label(svg,"PTC 用量变化",880,55,"end");
    Object.entries(names).forEach(([task,name],i) => {
      const y = 84+66*i, pair = pairs[task];
      label(svg,task+"  "+name,16,y+4,"start",ink);
      if (!pair) return label(svg,"暂无可比记录",164,y+4);
      [pair.standard,pair.ptc].forEach((value,j) => {
        const w = value/max*498, top = y-18+j*21;
        svg.append(rect(164,top,w,15,j ? teal : blue));
        label(svg,count(value),172+w,top+12,"start",ink);
      });
      const s = pair.saving_ratio;
      label(svg,(s < 0 ? "增加 " : "节省 ")+pct(Math.abs(s)),880,y+4,"end",
        {fill:s < 0 ? amber : teal,"font-weight":600});
    });
    return svg;
  }

  function genreBars(rows,pca) {
    const value = r => pca ? r.test_retention : r.test_silhouette;
    const values = rows.map(value).filter(valid);
    const lo = Math.min(0,...values), hi = pca ? 1 : Math.max(0.01,...values);
    const x = v => 158 + (v-lo)/(hi-lo)*532;
    const svg = frame(pca ? "各类型 · 测试近邻保留率" : "各类型 · 测试轮廓系数",64+rows.length*31);
    rows.forEach((r,i) => {
      const y = 60+i*31, v = value(r);
      label(svg,r.genre+" · "+(genres[r.genre] || ""),16,y+4);
      if (!valid(v)) return label(svg,"不可评价",158,y+4);
      const color = pca && v < .8 || v < 0 ? amber : blue;
      svg.append(rect(158,y-8,532,16,"#f0f4fa"),rect(Math.min(x(0),x(v)),y-8,Math.abs(x(v)-x(0)),16,color));
      label(svg,pca ? pct(v) : v.toFixed(4),777,y+4,"end",ink);
      label(svg,pca ? r.dimensions+" 维" : "K = "+r.k,878,y+4,"end");
    });
    if (pca || lo < 0) {
      const at = x(pca ? .8 : 0);
      line(svg,at,44,at,rows.length*31+46,{stroke:amber,"stroke-dasharray":"4 3"});
      label(svg,pca ? "80% 验收线" : "0",at,32,"middle",{fill:amber});
    }
    return svg;
  }

  function candidates(row,points,pca) {
    const series = pca ? [["explained_variance_ratio","累计解释方差比",blue],
      ["validation_retention","验证保留率",teal]] : [["validation_silhouette","验证轮廓系数",blue]];
    const key = pca ? "dimensions" : "k";
    const pointsY = points.flatMap(p => series.map(([field]) => p[field])).filter(valid);
    const low = pca ? 0 : Math.floor(Math.min(0,...pointsY)*10)/10;
    const high = pca ? 1 : Math.max(.05,Math.ceil(Math.max(...pointsY)*20)/20);
    const x = i => 92+i*750/Math.max(1,points.length-1);
    const y = v => 243-175*(v-low)/(high-low);
    const format = v => pca ? (100*v).toFixed(1)+"%" : v.toFixed(4);
    const svg = frame(row.genre+(pca ? " · PCA 选维" : " · K-means 选簇"),300,series.map(([,n,c])=>[n,c]));
    for (let i=0; i<=5; i++) {
      const v = low+(high-low)*i/5, threshold = pca && i===4;
      line(svg,78,y(v),860,y(v),threshold ? {stroke:amber,"stroke-dasharray":"5 4"} : {});
      label(svg,format(v),69,y(v)+4,"end",threshold ? {fill:amber} : {});
    }
    points.forEach((p,i) => {
      const selected = row[key] === p[key];
      if (selected) svg.append(rect(x(i)-32,48,64,237,"#3269ad0c",7));
      label(svg,(pca ? p[key]+" 维" : "K="+p[key])+(selected ? " ✓" : ""),x(i),274,"middle",selected ? ink : {});
    });
    for (const [field,name,color] of series) {
      points.forEach((p,i) => {
        const v = p[field], prev = points[i-1]?.[field];
        if (!valid(v)) return;
        if (valid(prev)) line(svg,x(i-1),y(prev),x(i),y(v),{stroke:color,"stroke-width":2.5});
        const dot = svgNode("circle",{cx:x(i),cy:y(v),r:row[key]===p[key]?6:4,fill:color,stroke:"#fff","stroke-width":1.5});
        svg.append(title(dot,name+" "+format(v)));
        const close = pca && Math.abs(p.explained_variance_ratio-p.validation_retention)<.20;
        const below = close && (field==="validation_retention") === (p.validation_retention<=p.explained_variance_ratio);
        label(svg,format(v),x(i),y(v)+(below ? 20 : -11),"middle",
          {fill:color,stroke:"#fff","stroke-width":3,"paint-order":"stroke"});
      });
    }
    return svg;
  }

  function preferences(row,clusters) {
    const types = [...new Set(clusters.flatMap(c=>c.top_genres.map(g=>g.genre)))].sort();
    const svg = frame(row.genre+" · 各簇前三类偏好权重",120+clusters.length*49);
    const width = 736/types.length;
    types.forEach((g,i)=>label(svg,genres[g]||g,145+(i+.5)*width,62,"middle"));
    clusters.forEach((c,i) => {
      const y = 93+49*i;
      label(svg,"簇 "+c.cluster+" · "+count(c.test_count)+" 人",16,y+5,"start",ink);
      types.forEach((genre,j) => {
        const weight = c.top_genres.find(item=>item.genre===genre)?.weight;
        const x = 145+j*width, shade = Math.min(1,Math.max(0,(weight||0)*2.5));
        svg.append(rect(x,y-20,width-4,42,"#f4f7fa"));
        if (!valid(weight)) return;
        const cell = rect(x,y-20,width-4,42,blue);
        cell.setAttribute("opacity",String(.1+.9*shade));
        svg.append(title(cell,genre+" "+pct(weight)));
        label(svg,(weight*100).toFixed(1)+"%",x+(width-4)/2,y+5,"middle",
          {fill:shade>.62 ? "#fff" : colors.ink,"font-size":width<57 ? 11 : 13});
      });
    });
    label(svg,"人数来自测试集，权重来自拟合簇心。空白表示未进入该簇前三名。",16,101+clusters.length*49);
    return svg;
  }

  globalThis.ExperimentCharts = {names,modes,count,pct,tokens,overview,genreBars,candidates,preferences};
})();
