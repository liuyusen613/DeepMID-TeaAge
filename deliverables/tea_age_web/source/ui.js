"use strict";
const $ = id => document.getElementById(id);
const { years, grades } = TeaAge;
const yearLabel = year => `${year.slice(0,-1)} 年`;
let trained = null, imported = null, isTraining = false;
let testRecords = [], plotVisible = false;
const training = [];
const modes = ["test", "train"];

function addOption(select, value, label) {
  const option = document.createElement("option");
  option.value = value;
  option.textContent = label;
  select.append(option);
}
for (const [value, label] of Object.entries(grades)) {
  addOption($("preset-grade"), value, `${label}模型（1、3、7 年）`);
  addOption($("train-grade"), value, label);
}
function mode(name, focus = false) {
  for (const item of modes) {
    const active = item === name, tab = $(`tab-${item}`);
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    $(item).hidden = !active;
    if (active && focus) tab.focus();
  }
  const show = name === "test" && Boolean($("prediction").textContent);
  $("spectrum-panel").hidden = name !== "test" || !plotVisible;
  $("test-results").hidden = !show;
}
for (const item of modes) {
  const tab = $(`tab-${item}`);
  tab.addEventListener("click", () => mode(item));
  tab.addEventListener("keydown", event => {
    if (!["ArrowLeft","ArrowRight","Home","End"].includes(event.key)) return;
    event.preventDefault();
    mode(event.key === "Home" ? "test" : event.key === "End" ? "train" : item === "test" ? "train" : "test", true);
  });
}
function status(id, message, error = false) {
  $(id).textContent = message;
  $(id).classList.toggle("error", error);
}
function download(name, content, mime) {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
function activeModel() {
  const source = $("model-source").value;
  if (source === "file") return imported;
  if (source === "session") return trained;
  if (source === "auto" && AUTO_RULE.name === "tuned") return TUNED_PRESETS[$("preset-grade").value];
  return PRESETS[$("preset-grade").value];
}
function clearPrediction() {
  plotVisible = false;
  $("test-results").hidden = true;
  $("spectrum-panel").hidden = true;
  $("prediction").textContent = "";
}
function updateModel() {
  const source = $("model-source").value;
  $("model-field").hidden = source !== "file";
  $("preset-field").hidden = !["auto", "preset"].includes(source);
  const model = activeModel();
  const description = source === "auto" ?
    "主预设在训练侧交叉验证后确定，使用近龄调参策略。" :
    source === "preset" ?
    "项目预设用重复谱平均作参考，并用位移、噪声增强训练对。" :
    model?.training?.source === "browser" &&
      Number.isInteger(model.training.iterations) && Number.isInteger(model.training.maxIterations) &&
      Number.isFinite(model.training.stepMultiplier) ?
      `浏览器逻辑回归实际迭代 ${model.training.iterations}/${model.training.maxIterations} 次，步长倍率 ${model.training.stepMultiplier}。` :
      "已导入本工具的模型。";
  $("model-note").textContent = model ?
    `${grades[model.grade]}参考库，共 ${model.references.length} 份茶样，覆盖 1 年、3 年和 7 年。${description}` :
    source === "file" ? "请载入本工具导出的 JSON 模型。" : "请先在训练模式建立模型。";
}
$("model-source").addEventListener("change", () => { clearPrediction(); status("test-status", ""); updateModel(); });
$("preset-grade").addEventListener("change", () => { clearPrediction(); status("test-status", ""); updateModel(); });
$("unknown-file").addEventListener("change", () => {
  $("test-directory").value = "";
  $("test-experiment-field").hidden = true;
  testRecords = [];
  clearPrediction();
  status("test-status", "");
});
$("test-directory").addEventListener("change", () => {
  clearPrediction();
  $("unknown-file").value = "";
  $("test-confirm-d2o").checked = false;
  $("test-experiment").replaceChildren();
  $("test-experiment-field").hidden = true;
  const files = $("test-directory").files;
  testRecords = [];
  if (!files.length) return;
  try {
    testRecords = TeaAge.brukerExperiments(files);
    for (const [index, record] of testRecords.entries()) addOption($("test-experiment"), index, record.label);
    $("test-experiment-field").hidden = false;
    status("test-status", `找到 ${testRecords.length} 条 Bruker 一维处理谱。`);
  } catch (error) { status("test-status", error.message, true); }
});
$("test-experiment").addEventListener("change", () => { clearPrediction(); status("test-status", ""); });
$("model-file").addEventListener("change", async () => {
  clearPrediction();
  imported = null;
  try {
    const file = $("model-file").files[0];
    if (!file) { status("test-status", ""); return; }
    if (file.size > 2_000_000) throw Error("模型 JSON 超过 2 MB。");
    imported = TeaAge.validate(JSON.parse(await file.text()));
    status("test-status", `已载入 ${grades[imported.grade]}模型。`);
  } catch (error) { status("test-status", error instanceof SyntaxError ? "文件不是有效的 JSON 模型。" : error.message, true); }
  finally { updateModel(); }
});
async function readSpectrum(file) {
  if (file.size > 12_000_000) throw Error("单个谱图文件不能超过 12 MB。");
  return { ...TeaAge.analyze(await file.text()), label: file.name };
}
function requireD2O(spectrum, confirmed) {
  if (spectrum.solvent === undefined) return;
  if (!spectrum.solvent && !confirmed) throw Error("未读取到采集溶剂。请选择包含 acqus 的目录，或确认这是重水白茶谱。");
  if (spectrum.solvent && !TeaAge.isD2O(spectrum.solvent)) {
    throw Error(`采集记录中的溶剂是 ${spectrum.solvent}。可以预览；年份模型使用重水白茶谱。`);
  }
}
async function readTestInput() {
  const record = testRecords[Number($("test-experiment").value)];
  if (record) return TeaAge.readBruker(record);
  const file = $("unknown-file").files[0];
  if (file) return readSpectrum(file);
  throw Error("请添加光谱文本，或选择 Bruker 实验目录。");
}
function renderTraining() {
  const list = $("training-list");
  list.replaceChildren();
  training.forEach((item, i) => {
    const row = list.insertRow();
    row.insertCell().textContent = item.name;
    const label = document.createElement("select");
    label.setAttribute("aria-label", `${item.name} 年份`);
    addOption(label, "", "选择年份");
    for (const year of years) addOption(label, year, yearLabel(year));
    label.value = item.year;
    label.addEventListener("change", () => { item.year = label.value; updateCounts(); });
    row.insertCell().append(label);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "secondary";
    remove.textContent = "移除";
    remove.setAttribute("aria-label", `移除 ${item.name}`);
    remove.addEventListener("click", () => { training.splice(i, 1); renderTraining(); });
    row.insertCell().append(remove);
  });
  $("training-table").hidden = training.length === 0;
  updateCounts();
}
function updateCounts() {
  const counts = years.map(y => training.filter(item => item.year === y).length);
  $("training-count").textContent = years.map((year, i) => `${yearLabel(year)} ${counts[i]} 份`).join("　");
  $("fit").disabled = isTraining || counts.some(n => n < 2) || training.some(item => !item.year);
}
$("training-files").addEventListener("change", () => {
  let excess = false;
  for (const file of $("training-files").files) {
    if (training.length >= 120) { excess = true; break; }
    if (training.some(item => item.file?.name === file.name && item.file.size === file.size &&
        item.file.lastModified === file.lastModified)) continue;
    training.push({ file, name: file.name, year: file.name.match(/^(1Y|3Y|7Y)[_-]/i)?.[1].toUpperCase() ?? "" });
  }
  $("training-files").value = "";
  status("train-status", excess ? "单个模型最多添加 120 份茶样。" : "", excess);
  renderTraining();
});
$("train-directory").addEventListener("change", () => {
  const files = $("train-directory").files;
  if (!files.length) return;
  try {
    const records = TeaAge.brukerExperiments(files), groups = new Map();
    for (const record of records) {
      const sample = record.label.match(/(?:^|\/)((YZ|MD|SM)_[A-Z]{2}_([137]Y)_[A-Z]{2})(?:_|$)/i);
      const key = sample ? sample[1].toUpperCase() : record.label;
      if (!groups.has(key)) groups.set(key, { name: key, key, records: [],
        grade: sample?.[2].toUpperCase(),
        year: (sample?.[3] || record.label.match(/(?:^|[/_-])([137]Y)(?:[/_-]|$)/i)?.[1] || "").toUpperCase() });
      groups.get(key).records.push(record);
    }
    let added = 0;
    for (const item of groups.values()) {
      if (training.length >= 120) break;
      if (training.some(existing => existing.key === item.key)) continue;
      training.push(item);
      added++;
    }
    status("train-status", `已添加 ${added} 份 Bruker 训练条目。请核对每行的茶类、样品和年份。`);
    renderTraining();
  } catch (error) { status("train-status", error.message, true); }
  finally { $("train-directory").value = ""; }
});
async function readTrainingFeature(item, grade, confirmed) {
  if (item.file) return (await readSpectrum(item.file)).feature;
  if (item.grade && item.grade !== grade) throw Error(`目录标签为 ${grades[item.grade]}，当前训练茶类是 ${grades[grade]}。`);
  const features = [];
  for (const record of item.records) {
    const spectrum = await TeaAge.readBruker(record);
    requireD2O(spectrum, confirmed);
    features.push(spectrum.feature);
  }
  return features[0].map((_, i) => Math.sqrt(features.reduce((sum, f) => sum + f[i] ** 2, 0) / features.length));
}
$("fit").addEventListener("click", async () => {
  if (isTraining) return;
  const selection = training.map(item => ({ ...item }));
  const grade = $("train-grade").value, references = [], seen = new Set();
  const confirmed = $("train-confirm-d2o").checked;
  const iterations = $("max-iterations"), multiplier = $("step-multiplier");
  if (!iterations.value || !multiplier.value || !iterations.checkValidity() || !multiplier.checkValidity()) {
    status("train-status", "请在训练参数中填写 50–2500 次迭代和 0.1–1 的步长倍率。", true);
    $("train-status").scrollIntoView({ block: "nearest" });
    return;
  }
  const options = { maxIterations: Number(iterations.value), stepMultiplier: Number(multiplier.value) };
  isTraining = true;
  $("fit").disabled = true;
  status("train-status", "正在读取谱图并训练。");
  try {
    for (const item of selection) {
      try {
        const feature = await readTrainingFeature(item, grade, confirmed);
        const key = feature.map(x => x.toFixed(10)).join(",");
        if (seen.has(key)) throw Error("谱图特征重复。请为每份独立实物茶样保留一个文件。");
        seen.add(key);
        references.push({ year: item.year, feature });
      } catch (error) { throw Error(`${item.name}：${error.message}`); }
    }
    await new Promise(resolve => setTimeout(resolve, 0));
    trained = TeaAge.train(grade, references, options);
    $("download-model").disabled = false;
    $("model-source").value = "session";
    clearPrediction();
    updateModel();
    status("train-status", `${grades[grade]}模型已训练完成，实际迭代 ${trained.training.iterations} 次。可下载 JSON 或切换到测试模式。`);
  } catch (error) { status("train-status", error.message, true); }
  finally { isTraining = false; updateCounts(); }
});
$("download-model").addEventListener("click", () => {
  if (trained) download(`TeaAge-${trained.grade}-D2O.json`, JSON.stringify(trained), "application/json");
});
function draw(curve) {
  const canvas = $("spectrum"), ctx = canvas.getContext("2d"), left = 50, right = canvas.width - 22, bottom = 212;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#d2e0d6";
  ctx.fillStyle = "#446058";
  ctx.font = '13px "Microsoft YaHei", sans-serif';
  ctx.textAlign = "center";
  for (const ppm of [9, 8, 7, 6, 5, 4, 3, 2, 1]) {
    const x = left + (9.5 - ppm) / 9 * (right - left);
    ctx.beginPath(); ctx.moveTo(x, 17); ctx.lineTo(x, bottom); ctx.stroke();
    ctx.fillText(ppm, x, bottom + 18);
  }
  ctx.fillText("化学位移 ppm", (left+right)/2, 247);
  ctx.strokeStyle = "#14664b";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  for (let i=0;i<curve.length;i++) {
    const x = right - (right-left)*i/(curve.length-1);
    const y = bottom - curve[i]*(bottom-17);
    if (i) ctx.lineTo(x,y);
    else ctx.moveTo(x,y);
  }
  ctx.stroke();
}
function showResults(ranked, curve, model, isAutomatic) {
  $("prediction").textContent = `预测 ${yearLabel(ranked[0].year)}`;
  const scores = $("score-list");
  scores.replaceChildren();
  for (const result of ranked) {
    const row = document.createElement("div"), label = document.createElement("span");
    const track = document.createElement("div"), bar = document.createElement("span"), value = document.createElement("strong");
    row.className = "score"; track.className = "track"; bar.className = "bar";
    label.textContent = yearLabel(result.year);
    label.title = `${result.count} 份参考茶样`;
    bar.style.width = `${result.score * 100}%`; track.setAttribute("aria-hidden", "true");
    value.textContent = result.score.toFixed(3);
    track.append(bar); row.append(label, track, value); scores.append(row);
  }
  const gap = ranked[0].score - ranked[1].score;
  $("score-note").textContent = `${grades[model.grade]}参考库。前两名分差 ${gap.toFixed(3)}。${isAutomatic ? "自动规则" : "当前模型"}的分数用于年份排序。`;
  $("test-results").hidden = false;
  plotVisible = true;
  $("spectrum-panel").hidden = false;
  draw(curve);
}
$("predict").addEventListener("click", async () => {
  clearPrediction();
  const button = $("predict");
  button.disabled = true;
  try {
    const model = activeModel();
    if (!model) throw Error("请先选择或载入模型。");
    status("test-status", "正在比较同茶类参考谱。");
    const spectrum = await readTestInput();
    requireD2O(spectrum, $("test-confirm-d2o").checked);
    const { feature, curve } = spectrum;
    const source = $("model-source").value;
    const ranked = source === "auto" ? TeaAge.combine(PRESETS[model.grade], TUNED_PRESETS[model.grade],
      feature, AUTO_RULE.weights) : TeaAge.rank(model, feature);
    showResults(ranked, curve, model, source === "auto");
    status("test-status", `已分析 ${spectrum.label}。`);
  } catch (error) { status("test-status", error.message, true); }
  finally { button.disabled = false; }
});
$("preview-spectrum").addEventListener("click", async () => {
  clearPrediction();
  try {
    const spectrum = await readTestInput();
    draw(spectrum.curve);
    plotVisible = true;
    $("spectrum-panel").hidden = false;
    const solvent = spectrum.solvent === undefined ? "" : `。采集溶剂 ${spectrum.solvent || "未记录"}`;
    status("test-status", `已读取 ${spectrum.label}${solvent}。`);
  } catch (error) { status("test-status", error.message, true); }
});
$("download-example").addEventListener("click", () => {
  const rows = ["ppm,intensity"];
  for (let i=0;i<=1800;i++) {
    const ppm = 9.5 - i*.005;
    const peak = ppm => .01+Math.exp(-((ppm-3.55)**2)/.003)+.4*Math.exp(-((ppm-7.02)**2)/.0017);
    rows.push(`${ppm.toFixed(3)},${peak(ppm).toFixed(7)}`);
  }
  download("光谱格式示例_模拟数据.csv", rows.join("\r\n"), "text/csv;charset=utf-8");
});
renderTraining();
updateModel();
