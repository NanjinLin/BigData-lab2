const {test} = require("node:test");
const assert = require("node:assert/strict");

class Element {
  constructor(tag) { this.tag = tag; this.attributes = {}; this.children = []; }
  setAttribute(name,value) { this.attributes[name] = value; }
  append(...children) { this.children.push(...children); }
}
global.document = {createElementNS: (_,tag) => new Element(tag)};
require("../service/static/chart-renderers.js");
require("../service/static/experiment-charts.js");
const charts = ExperimentCharts;
const flatten = el => [el,...el.children.flatMap(flatten)];
const text = svg => flatten(svg).map(e=>e.textContent).join(" ");
const check = svg => assert.doesNotMatch(JSON.stringify(svg),/NaN|Infinity|undefined/);

test("missing token data is disclosed, increases retain the correct sign",()=>{
  const svg = charts.tokens([{mode:"standard",usage:{total_tokens:null}},
    {mode:"ptc",usage:{total_tokens:0,input_tokens:0,output_tokens:0}}]);
  check(svg);
  assert.match(text(svg),/暂无完整用量/);
  const pairs = charts.overview({"2.1":{standard:100,ptc:110,saving_ratio:-.1}});
  check(pairs);
  assert.match(text(pairs),/增加 10.00%/);
  assert.equal(text(pairs).match(/暂无可比记录/g).length,3);
});

test("negative silhouette and absent values use distinct marks",()=>{
  const svg = charts.genreBars([{genre:"Drama",test_silhouette:-.2,k:3},
    {genre:"Action",test_silhouette:null}],false);
  check(svg);
  assert.match(text(svg),/-0.2000/);
  assert.match(text(svg),/不可评价/);
  const pca = charts.genreBars([{genre:"Animation",dimensions:8,test_retention:.7923}],true);
  assert.match(text(pca),/80% 验收线/);
  assert.match(text(pca),/79.23%/);
});

test("gaps in candidate data never generate connecting segments",()=>{
  const svg = charts.candidates({genre:"Action",k:4},
    [{k:2,validation_silhouette:.2},{k:3,reason:"invalid"},{k:4,validation_silhouette:.4}],false);
  check(svg);
  assert.match(text(svg),/K=4 ✓/);
  assert.equal(flatten(svg).filter(e=>e.tag==="circle").length,2);
  assert.equal(flatten(svg).filter(e=>e.tag==="line" && e.attributes["stroke-width"]).length,0);
});

test("preference heatmap does not invent zero weights for unreported genres",()=>{
  const svg = charts.preferences({genre:"Action"},[
    {cluster:0,test_count:10,top_genres:[{genre:"Comedy",weight:.22}]},
    {cluster:1,test_count:8,top_genres:[{genre:"Crime",weight:.35}]}]);
  check(svg);
  assert.equal(flatten(svg).filter(e=>e.attributes.opacity).length,2);
  assert.match(text(svg),/22.0%/);
  assert.match(text(svg),/空白表示未进入/);
});
