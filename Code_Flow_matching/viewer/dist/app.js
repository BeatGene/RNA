import { MoleculeViewer } from "./molecule.js";

const $ = id => document.getElementById(id);
const labels = { input: "精修前", refined: "精修后", native: "实验结构" };
const colors = { input: "#566e8c", refined: "#bc501c", native: "#138366" };
const splits = { test: "测试集", val: "验证集", train: "训练集", all: "全部" };
const metrics = [
  {key: "lddt", label: "lDDT", scale: 1, direction: "越高越好"},
  {key: "tm_score", label: "TM-score", scale: 1, direction: "越高越好"},
  {key: "gdt_ts", label: "GDT-TS", scale: 1, direction: "越高越好"},
  {key: "c3_rmsd_a", label: "C3′ RMSD", scale: -1, direction: "Å · 越低越好"},
];
const state = { runId: null, data: null, target: null, model: null, split: "all", focus: null, tab: "explorer", phase6: null };
let runRequest = 0;
let viewer = null;
let webglError = "";

function element(tag, content, className) {
  const item = document.createElement(tag);
  if (content != null) item.textContent = content;
  if (className) item.className = className;
  return item;
}
const keyFor = target => `${target.split}/${target.pdb_id}`;
const format = (value, mode = 3) => Number.isFinite(value) ? value.toFixed(mode) : "—";
const sign = value => !Number.isFinite(value) ? "—" : Math.abs(value) < .0005 ? "0.000" : `${value > 0 ? "+" : "−"}${Math.abs(value).toFixed(3)}`;
const deltaClass = value => !Number.isFinite(value) || Math.abs(value) < 1e-9 ? "delta-neutral" : value > 0 ? "delta-positive" : "delta-negative";

function modelLabel(key) {
  const m = state.data?.models[key];
  if (key.startsWith("v3_epoch")) return "V3 · epoch " + key.split("epoch").at(-1);
  if (key.startsWith("abrefine_epoch")) return "ABRefine · epoch " + key.split("epoch").at(-1);
  const matches = m?.checkpoint?.match(/epoch=(\d+)/);
  return m?.label || m?.display_name || (matches ? `${m.task_name || key} · epoch ${matches[1]}` : key);
}
function setOptions(node, values, label, selected) {
  node.replaceChildren(...values.map(value => new Option(label(value), value)));
  if (values.includes(selected)) node.value = selected;
}
function scores(target, key, metric) {
  return target?.scores?.[key]?.metrics?.[metric] ?? null;
}
function values(target, model, spec) {
  const before = scores(target, "input", spec.key);
  const after = scores(target, model, spec.key);
  return {before, after, delta: Number.isFinite(before) && Number.isFinite(after) ? spec.scale * (after - before) : null};
}
function structureUrl(path) {
  return "/structure/" + encodeURIComponent(state.runId) + "/" + path.split("/").map(encodeURIComponent).join("/");
}
async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`读取失败 (${response.status})`);
  return await response.json();
}
function sceneStatus(message) {
  $("scene-status").textContent = webglError || message;
  $("scene-status").hidden = !(webglError || message);
}

function showTab(tab) {
  state.tab = tab;
  $("explorer").hidden = tab !== "explorer";
  $("overview").hidden = tab !== "overview";
  for (const name of ["explorer", "overview"]) $(name + "-tab").setAttribute("aria-selected", name === tab);
  if (tab === "overview") drawOverview();
}
function createViewer() {
  try {
    viewer = new MoleculeViewer($("viewport"), selectPicked, info => {
      const box = $("atom-info");
      box.hidden = !info;
      box.textContent = info ? `${labels[info.role]} · ${info.name}` : "";
    }, sceneStatus);
  } catch {
    webglError = "浏览器未能启动 WebGL。可继续浏览评分和下载 CIF。";
    sceneStatus(webglError);
  }
  for (const role of Object.keys(labels)) {
    const button = element("button");
    button.type = "button"; button.dataset.role = role; button.style.setProperty("--role", colors[role]);
    button.setAttribute("aria-pressed", "true");
    button.append(element("span", null, "swatch"), document.createTextNode(labels[role]));
    button.addEventListener("click", () => {
      const value = button.getAttribute("aria-pressed") !== "true";
      button.setAttribute("aria-pressed", value);
      viewer?.toggle(role, value);
    });
    $("layers").append(button);
  }
}
function renderList() {
  const query = $("pdb-search").value.trim().toUpperCase();
  const targets = (state.data?.targets || []).filter(target =>
    (state.split === "all" || state.split === target.split) && target.pdb_id.toUpperCase().includes(query));
  targets.sort((a, b) => a.pdb_id.localeCompare(b.pdb_id));
  $("target-count").textContent = targets.length;
  $("target-list").replaceChildren(...targets.map(target => {
    const button = element("button", null, "target-row");
    button.type = "button"; button.dataset.target = keyFor(target);
    const active = state.target && keyFor(target) === keyFor(state.target);
    if (active) button.setAttribute("aria-current", "true");
    button.append(element("strong", target.pdb_id), element("span", `${splits[target.split] || target.split} · ${target.length} nt`));
    button.addEventListener("click", () => chooseTarget(target));
    return button;
  }));
  if (!targets.length) $("target-list").append(element("p", "没有符合条件的目标", "empty"));
  $("dataset-filter").querySelectorAll("button").forEach(button => button.setAttribute("aria-pressed", state.split === button.dataset.split));
}
function renderTarget() {
  const target = state.target;
  if (!target) return;
  $("target-title").textContent = target.pdb_id;
  $("target-split").textContent = splits[target.split] || target.split;
  $("target-meta").textContent = `${target.length} nt · 链 ${target.native_chain_id || "—"} · seed ${target.seed} · sample ${target.sample} · ranking ${format(target.ranking_score)}`;
  $("score-protocol").textContent = state.data.openstructure_version || "同一实验结构作参照";
  $("overlay-note").textContent = target.structures.native_aligned ?
    "叠合使用数据包中的已对齐实验结构。原始实验坐标可单独下载。" :
    "此目标只有原始实验坐标。局部 C3′ 偏差需要已对齐实验结构。";
  $("metrics").replaceChildren(...metrics.map(spec => {
    const result = values(target, state.model, spec);
    const card = element("section", null, "metric");
    const title = element("div", null, "metric-head");
    const scoresRow = element("div", null, "metric-numbers");
    title.append(element("strong", spec.label), element("span", spec.direction, "metric-direction"));
    for (const [name, value, css] of [
      ["精修前", format(result.before)], ["精修后", format(result.after)], ["改善量", sign(result.delta), deltaClass(result.delta)],
    ]) {
      const box = element("div");
      box.append(element("small", name), element("strong", value, css));
      scoresRow.append(box);
    }
    card.append(title, scoresRow);
    return card;
  }));
  const downloads = [["精修前", "input"], ["精修后", state.model], ["实验原始", "native"], ["实验叠合", "native_aligned"]];
  $("downloads").replaceChildren(...downloads.filter(([, role]) => target.structures[role]).map(([name, role]) => {
    const link = element("a", name);
    link.href = structureUrl(target.structures[role]);
    link.download = `${target.pdb_id}_${role}.cif`;
    return link;
  }));
  const sequence = target.sequence || "";
  $("sequence").replaceChildren(...Array.from(sequence, (base, index) => {
    const button = element("button", null, "residue");
    button.type = "button"; button.dataset.residue = index;
    button.title = `序列位置 ${index + 1} · ${base}`;
    button.setAttribute("aria-label", button.title);
    button.append(element("span", base), element("small", index + 1));
    button.addEventListener("click", () => selectResidue(index));
    return button;
  }));
  selectResidue(state.focus, false);
  renderPhase6Panel(target);
}
function renderPhase6Panel(target) {
  const panel = $("phase6-panel"), box = $("phase6-metrics");
  if (!panel || !box || !state.phase6?.available || !target) {
    if (panel) panel.hidden = true;
    return;
  }
  const pid = target.pdb_id.toUpperCase();
  const qa = state.phase6.qa_by_pdb?.[pid];
  const inf = state.phase6.inf_by_pdb?.[pid];
  if (!qa && !inf) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const lines = [];
  if (qa) {
    lines.push(`N1 无真值 QA (val_clean): Input 健康分 ${Number(qa.inp_health).toFixed(3)} · Legacy-V3 QA=${Number(qa.v3_qa_score).toFixed(3)} (${Number(qa.v3_accept) ? "ACCEPT" : "KEEP-IN"}) · Legacy-AB QA=${Number(qa.ab_qa_score).toFixed(3)} (${Number(qa.ab_accept) ? "ACCEPT" : "KEEP-IN"})`);
  }
  if (inf) {
    for (const [mname, rec] of Object.entries(inf)) {
      lines.push(`N2 INF [${mname}]: all=${Number(rec.inf_all).toFixed(3)} · WC=${Number(rec.inf_wc).toFixed(3)} · STACK=${Number(rec.inf_stack).toFixed(3)} · Pucker=${(100 * Number(rec.pucker_acc)).toFixed(1)}% · MCQ=${Number(rec.mcq_deg).toFixed(1)}° · BondViol=${Number(rec.bond_viol_pct).toFixed(2)}%`);
    }
  }
  box.replaceChildren(...lines.map(text => element("p", text, "overlay-note")));
}
async function chooseTarget(target, resetView = true) {
  const same = state.target && keyFor(state.target) === keyFor(target);
  state.target = target;
  if (!same) state.focus = null;
  renderList();
  if (resetView) $("target-list").querySelector('[aria-current="true"]')?.scrollIntoView({block: "nearest"});
  renderTarget();
  if (!viewer) return;
  const chosenRun = state.runId, chosenModel = state.model;
  const paths = { input: target.structures.input, refined: target.structures[chosenModel], native: target.structures.native_aligned || target.structures.native };
  if (viewer.measureMode) viewer.clearMeasurements();
  await viewer.load(target, Object.fromEntries(Object.entries(paths).filter(([, path]) => path).map(([role, path]) => [role, structureUrl(path)])), resetView);
  if (state.runId === chosenRun && state.target === target && state.model === chosenModel) selectResidue(state.focus, false);
}
function selectPicked(role, label) {
  const field = role === "native" ? "native_label_seq_id" : "predicted_label_seq_id";
  const index = state.target?.residue_mapping?.findIndex(item => String(item[field]) === label);
  if (index >= 0) selectResidue(index, true, true);
}
function selectResidue(index, zoom = true, scroll = false) {
  state.focus = index;
  const mapping = index == null ? null : state.target?.residue_mapping?.[index];
  const local = viewer?.showResidue(mapping, zoom) || {};
  $("focus-selected").disabled = !mapping || !viewer;
  $("local-status").textContent = index == null ? "" : `序列位置 ${index + 1}`;
  for (const button of $("sequence").querySelectorAll("button")) {
    const active = index != null && Number(button.dataset.residue) === index;
    button.setAttribute("aria-selected", active);
    if (active && scroll) button.scrollIntoView({block: "nearest", inline: "nearest"});
  }
  function offset(role) {
    if (!state.target.structures.native_aligned) return "—";
    const c3 = local[role]?.c3, ref = local.native?.c3;
    return c3 && ref ? format(Math.hypot(...c3.map((value, i) => value - ref[i])), 2) + " Å" : "—";
  }
  $("local-values").textContent = mapping ?
    `标签残基 ${mapping.predicted_label_seq_id ?? "—"} · 实验编号 ${local.native?.author || mapping.native_label_seq_id || "—"} · 叠合视图 C3′ 偏差  精修前 ${offset("input")} / 精修后 ${offset("refined")}` :
    "点击残基或结构中的原子查看对应位置。";
}
function summarize(valid) {
  const count = valid.length;
  const mean = (key) => count ? valid.reduce((sum, entry) => sum + entry[key], 0) / count : null;
  return {before: mean("before"), after: mean("after"), delta: mean("delta"), count,
    counts: [
      valid.filter(entry => entry.delta > 1e-9).length,
      valid.filter(entry => Math.abs(entry.delta) <= 1e-9).length,
      valid.filter(entry => entry.delta < -1e-9).length,
    ]};
}
function drawOverview() {
  if (!state.data) return;
  const split = $("overview-split").value;
  const targets = state.data.targets.filter(target => split === "all" || target.split === split);
  const models = Object.keys(state.data.models);
  $("overview-meta").textContent = `${splits[split]} · ${targets.length} 个 PDB · ${models.length} 套权重 · ${state.data.openstructure_version || ""} · 改善量正值表示变好`;
  $("overview-summary").replaceChildren(...metrics.map(spec => {
    const card = element("section", null, "overview-card");
    card.append(element("h2", spec.label));
    for (const model of models) {
      const result = summarize(targets.map(target => values(target, model, spec)).filter(entry => entry.delta != null));
      const row = element("div", null, "model-summary");
      const nums = element("div", null, "summary-numbers");
      nums.append(element("span", `${format(result.before)} → ${format(result.after)}`, "summary-number"),
                  element("span", sign(result.delta), "summary-number " + deltaClass(result.delta)));
      const bar = element("div", null, "count-bar");
      for (const count of result.counts) {
        const segment = element("span");
        segment.style.width = `${result.count ? 100 * count / result.count : 0}%`;
        bar.append(segment);
      }
      row.append(element("div", modelLabel(model), "summary-name"), nums, bar,
                 element("div", `改善 ${result.counts[0]} · 持平 ${result.counts[1]} · 退化 ${result.counts[2]}  /  ${result.count}`, "summary-caption"));
      card.append(row);
    }
    return card;
  }));
  const spec = metrics.find(item => item.key === $("overview-metric").value) || metrics[0];
  const order = $("overview-order").value;
  const model = $("overview-model").value || state.model || models[0];
  targets.sort((a,b) => {
    const left = values(a, model, spec).delta, right = values(b, model, spec).delta;
    if (order === "id" || (left == null && right == null)) return a.pdb_id.localeCompare(b.pdb_id);
    if (left == null || right == null) return left == null ? 1 : -1;
    return order === "asc" ? left - right : right - left;
  });
  const headings = ["PDB", "数据集", "链长 (nt)", `${spec.label} · 精修前`, ...models.flatMap(key => [modelLabel(key), "改善量"])];
  const thead = element("thead"), header = element("tr");
  header.append(...headings.map(title => element("th", title)));
  thead.append(header);
  const tbody = element("tbody");
  targets.forEach(target => {
    const tr = element("tr"), cell = element("td"), link = element("button", target.pdb_id);
    link.type = "button";
    link.onclick = () => {
      state.model = model;
      $("model-select").value = model;
      showTab("explorer");
      chooseTarget(target);
    };
    cell.append(link);
    tr.append(cell, element("td", splits[target.split] || target.split), element("td", target.length), element("td", format(scores(target, "input", spec.key))));
    for (const key of models) {
      const row = values(target, key, spec);
      tr.append(element("td", format(row.after)), element("td", sign(row.delta), deltaClass(row.delta)));
    }
    tbody.append(tr);
  });
  $("overview-table").replaceChildren(thead, tbody);
}
async function chooseRun(id) {
  if (!id) return;
  const request = ++runRequest;
  sceneStatus("正在读取批次");
  const data = await fetchJson("/api/runs/" + encodeURIComponent(id));
  if (request !== runRequest) return;
  state.runId = id;
  state.data = data;
  state.target = null;
  state.focus = null;
  state.model = setModels(data.models, state.model);
  setOptions($("overview-model"), Object.keys(data.models), modelLabel, state.model);
  const target = data.targets.find(row => row.split === "test" && row.pdb_id === "7WII") ||
    data.targets.find(row => row.split === "test") || data.targets[0];
  if (target) await chooseTarget(target);
  if (state.tab === "overview") drawOverview();
}
function setModels(models, retained) {
  const keys = Object.keys(models);
  setOptions($("model-select"), keys, modelLabel, retained || (keys.includes("abrefine_epoch06") ? "abrefine_epoch06" : keys[0]));
  return $("model-select").value;
}
async function catalog() {
  const response = await fetchJson("/api/runs");
  const runs = response.runs;
  const names = Object.fromEntries(runs.map(run => {
    const tail = run.id.match(/(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$/);
    const name = tail ? `${tail[1]}-${tail[2]}-${tail[3]} ${tail[4]}:${tail[5]} · ${run.models.length} 套权重` : run.id;
    return [run.id, name];
  }));
  setOptions($("run-select"), runs.map(run => run.id), id => names[id], state.runId);
  const box = $("catalog-status");
  const messages = response.issues.map(issue => `${issue.run} · ${issue.reason}`);
  if (!runs.length) messages.push("还没有可浏览的评估批次。请先导入从服务器下载的评估压缩包。");
  box.textContent = messages.join(" ｜ ");
  box.hidden = messages.length === 0;
  if ($("run-select").value && state.runId !== $("run-select").value) await chooseRun($("run-select").value);
}
function presentError(error) {
  const box = $("catalog-status");
  box.hidden = false;
  box.textContent = error.message;
  sceneStatus(error.message);
}
const byId = { "explorer-tab": () => showTab("explorer"), "overview-tab": () => showTab("overview"),
  refresh: () => catalog().catch(presentError), "fit-all": () => viewer?.fit(),
  "focus-selected": () => selectResidue(state.focus),
  "clear-measurement": () => viewer?.clearMeasurements(),
  fullscreen: () => {
    const action = document.fullscreenElement ? document.exitFullscreen() : $("scene").requestFullscreen();
    action.catch(presentError);
  },
  spin: () => {
    const value = $("spin").getAttribute("aria-pressed") !== "true";
    viewer?.stage.setSpin(value);
    $("spin").setAttribute("aria-pressed", value);
  },
  image: async () => {
    if (!viewer || !state.target) return;
    try {
      const result = await viewer.image();
      const url = URL.createObjectURL(result);
      const link = element("a");
      link.href = url; link.download = `${state.target.pdb_id}_${state.model}.png`; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (error) { presentError(error); }
  },
};
for (const [id, callback] of Object.entries(byId)) $(id).addEventListener("click", callback);
$("run-select").onchange = () => chooseRun($("run-select").value).catch(presentError);
$("model-select").onchange = () => {
  state.model = $("model-select").value;
  $("overview-model").value = state.model;
  if (state.target) chooseTarget(state.target, false);
};
$("dataset-filter").onclick = event => {
  if (event.target.dataset.split) { state.split = event.target.dataset.split; renderList(); }
};
$("pdb-search").oninput = renderList;
$("representation").onchange = () => viewer?.setRepresentation($("representation").value);
if ($("color-mode")) $("color-mode").onchange = () => viewer?.setColorMode($("color-mode").value);
$("measurement").onchange = () => { viewer?.setMode($("measurement").value); sceneStatus(""); };
for (const id of ["overview-split", "overview-metric", "overview-model", "overview-order"]) $(id).onchange = drawOverview;
setOptions($("overview-metric"), metrics.map(item => item.key), key => metrics.find(item => item.key === key).label);
createViewer();
fetchJson("/api/phase6-reports").then(data => { state.phase6 = data; if (state.target) renderPhase6Panel(state.target); }).catch(() => {});
catalog().catch(presentError);
