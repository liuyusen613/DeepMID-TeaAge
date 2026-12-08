"use strict";
const TeaAge = (() => {
  const years = ["1Y", "3Y", "7Y"];
  const grades = { YZ: "白毫银针", MD: "白牡丹", SM: "寿眉" };
  const bins = 64, points = 8192;
  const format = "deepmid-tea-age-reference-v1";
  const preprocessing = "d2o-grid-baseline-v1";
  const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  function csv(text) {
    const lines = text.replace(/^\uFEFF/, "").trim().split(/\r?\n/).filter(line => line.trim());
    if (lines.length < 129 || lines.length > 200001) throw Error("谱图需要 128 至 200,000 行数据，并包含一行列名。");
    const delimiter = lines[0].includes("\t") ? "\t" : lines[0].includes(";") ? ";" : ",";
    const header = lines.shift().split(delimiter).map(s => s.trim().replace(/^"|"$/g, "").toLowerCase());
    if (header.length !== 2 || header[0] !== "ppm" || header[1] !== "intensity") throw Error("第一行应为 ppm,intensity，且仅有这两列。");
    const rows = lines.map((line, index) => {
      const parts = line.split(delimiter).map(s => s.trim().replace(/^"|"$/g, ""));
      const row = parts.map(Number);
      if (row.length !== 2 || parts.some(s => !s) || !row.every(Number.isFinite)) throw Error(`第 ${index + 2} 行应包含两个有效数字。`);
      return row;
    });
    if (rows[0][0] > rows.at(-1)[0]) rows.reverse();
    if (rows.some((row, i) => i && row[0] <= rows[i - 1][0])) throw Error("ppm 列需要严格升序或降序，且不能重复。");
    if (rows[0][0] > .5 || rows.at(-1)[0] < 9.5) throw Error("ppm 范围必须覆盖 0.5 到 9.5。");
    return rows;
  }
  function lower(sorted, value) {
    let lo = 0, hi = sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (sorted[mid] < value) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
  function analyze(text) { return processRows(csv(text)); }
  function processRows(rows, maskWater = true) {
    const signal = new Float64Array(points + 1);
    let src = 0;
    for (let i = 0; i <= points; i++) {
      const ppm = .5 + 9 * i / points;
      while (rows[src + 1][0] < ppm) src++;
      const [[a, y], [b, z]] = [rows[src], rows[src + 1]];
      signal[i] = y + (z - y) * ((ppm - a) / (b - a));
    }
    const reflect = i => i < 0 ? -i - 1 : i >= signal.length ? 2 * signal.length - 1 - i : i;
    const window = Array.from({ length: 129 }, (_, i) => signal[reflect(i - 64)]).sort((a, b) => a - b);
    const area = new Float64Array(bins), curve = new Float64Array(points);
    let peak = 0, total = 0;
    for (let i = 0; i < points; i++) {
      const ppm = .5 + 9 * i / points;
      const corrected = maskWater && ppm >= 4.5 && ppm <= 5.1 ? 0 : Math.max(0, signal[i] - window[12]);
      curve[i] = corrected;
      area[i >> 7] += corrected;
      peak = Math.max(peak, corrected);
      total += corrected;
      window.splice(lower(window, signal[reflect(i - 64)]), 1);
      const add = signal[reflect(i + 65)];
      window.splice(lower(window, add), 0, add);
    }
    if (!Number.isFinite(total) || total <= 0) throw Error("处理后的谱图没有有效信号，请检查强度列。");
    return { feature: Array.from(area, x => Math.sqrt(x / total)), curve: Array.from(curve, x => x / peak) };
  }
  function brukerParameters(text) {
    const result = {};
    for (const match of text.matchAll(/^##\$(\w+)=[ \t]*([^\r\n]*)/gm)) {
      result[match[1]] = match[2].trim().replace(/^<|>$/g, "");
    }
    return result;
  }
  function brukerExperiments(files) {
    const folders = new Map();
    const acquisition = new Map();
    let fid = 0;
    for (const file of files) {
      const relative = (file.webkitRelativePath || file.name).replace(/\\/g, "/");
      const parts = relative.split("/");
      const name = parts.pop().toLowerCase(), folder = parts.join("/");
      if (name === "acqus") acquisition.set(folder, file);
      if (name === "fid") fid++;
      if (["1r", "procs", "2rr", "proc2s"].includes(name)) {
        if (!folders.has(folder)) folders.set(folder, {});
        folders.get(folder)[name] = file;
      }
    }
    const grouped = new Map();
    for (const [folder, parts] of folders) {
      if (!parts["1r"] || !parts.procs || parts["2rr"] || parts.proc2s) continue;
      const match = folder.match(/^(.*?)(?:\/)?pdata\/(\d+)$/i);
      const path = match ? match[1] : folder;
      const version = match ? Number(match[2]) : 1;
      if (!grouped.has(path)) grouped.set(path, []);
      grouped.get(path).push({ path, label: path || "Bruker 一维光谱", version,
        binary: parts["1r"], procs: parts.procs, acqus: acquisition.get(path) || acquisition.get(folder) });
    }
    const records = [...grouped.values()].map(group =>
      group.find(item => item.version === 1) || group.sort((a, b) => a.version - b.version)[0]
    ).sort((a, b) => a.label.localeCompare(b.label));
    if (!records.length) throw Error(fid ?
      "找到了 FID，但没有找到可用的一维处理谱 pdata/1/1r 和 procs。请先在 TopSpin 中完成傅里叶变换和相位校正，再选择该实验目录。" :
      "所选目录中没有找到同一文件夹内的 Bruker 1r 和 procs。请选择包含 pdata 的实验目录。");
    return records;
  }
  async function readBruker(record) {
    if (record.binary.size > 16_000_000 || record.procs.size > 500_000 ||
        (record.acqus && record.acqus.size > 500_000)) throw Error("Bruker 单谱文件过大。");
    const [raw, header, acquisition] = await Promise.all([
      record.binary.arrayBuffer(), record.procs.text(), record.acqus ? record.acqus.text() : "",
    ]);
    const p = brukerParameters(header), a = brukerParameters(acquisition);
    if (a.PARMODE !== undefined && Number(a.PARMODE) !== 0) throw Error("当前只支持 Bruker 一维谱。");
    if (a.NUC1 && a.NUC1.toUpperCase() !== "1H") throw Error("当前模型读取的是 ¹H 光谱。");
    const size = Number(p.SI), offset = Number(p.OFFSET), width = Number(p.SW_p), frequency = Number(p.SF);
    const kind = Number(p.DTYPP), order = Number(p.BYTORDP);
    const bytes = kind === 0 ? 4 : kind === 2 ? 8 : 0;
    if (!bytes || ![0, 1].includes(order) || !Number.isInteger(size) || size < 128 ||
        ![offset, width, frequency].every(Number.isFinite) || !(width > 0) || !(frequency > 0) ||
        raw.byteLength < size * bytes) {
      throw Error("Bruker 的长度、字节序、数据类型或 ppm 轴参数有误。");
    }
    const increment = width / frequency / size;
    if (offset < 9.5 || offset - (size - 1) * increment > .5) throw Error("Bruker 谱需要覆盖 0.5 至 9.5 ppm。");
    const view = new DataView(raw), rows = new Array(size), little = order === 0;
    for (let i = 0; i < size; i++) {
      const value = kind === 0 ? view.getInt32(i * bytes, little) : view.getFloat64(i * bytes, little);
      if (!Number.isFinite(value)) throw Error("Bruker 强度数据含有无效数值。");
      rows[size - 1 - i] = [offset - i * increment, value];
    }
    return { ...processRows(rows, !a.SOLVENT || isD2O(a.SOLVENT)), solvent: a.SOLVENT || "", label: record.label };
  }
  function isD2O(solvent) { return /(?:^|[^A-Z0-9])D2O(?:$|[^A-Z0-9])/i.test(solvent); }
  function difference(a, b) {
    const diff = a.map((v, i) => Math.abs(v - b[i]));
    return [...diff, diff.reduce((s, v) => s + v, 0), Math.hypot(...diff)];
  }
  function train(grade, references, { maxIterations = 450, stepMultiplier = 1 } = {}) {
    if (!Number.isInteger(maxIterations) || maxIterations < 50 || maxIterations > 2500 ||
        !Number.isFinite(stepMultiplier) || stepMultiplier < .1 || stepMultiplier > 1) {
      throw Error("最大迭代次数需为 50 至 2500 的整数，步长倍率需在 0.1 至 1 之间。");
    }
    const counts = Object.fromEntries(years.map(y => [y, references.filter(r => r.year === y).length]));
    if (years.some(y => counts[y] < 2)) throw Error("每个年份至少需要 2 份不同实物茶样。");
    const vectors = [], target = [];
    for (let i = 0; i < references.length; i++) {
      for (let j = i + 1; j < references.length; j++) {
        vectors.push(difference(references[i].feature, references[j].feature));
        target.push(Number(references[i].year === references[j].year));
      }
    }
    const n = vectors.length, p = bins + 2;
    const center = Array.from({ length: p }, (_, j) => mean(vectors.map(row => row[j])));
    const scale = center.map((x, j) => Math.sqrt(mean(vectors.map(row => (row[j] - x) ** 2))) || 1);
    const data = vectors.map(row => row.map((v, j) => (v - center[j]) / scale[j]));
    const positives = target.reduce((a, b) => a + b, 0);
    const weights = target.map(y => .5 / (y ? positives : n - positives));
    const ridge = 1 / (.03 * n);
    const coef = new Float64Array(p);
    let intercept = 0;
    const step = stepMultiplier / (ridge + .25 * data.reduce((sum, v, i) =>
      sum + weights[i] * (1 + v.reduce((a, b) => a + b * b, 0)), 0));
    let iterations = 0;
    for (; iterations < maxIterations; iterations++) {
      const grad = Float64Array.from(coef, w => ridge * w);
      let bias = 0;
      for (let i = 0; i < n; i++) {
        const row = data[i];
        let score = intercept;
        for (let j = 0; j < p; j++) score += row[j] * coef[j];
        const error = weights[i] * (sigmoid(score) - target[i]);
        bias += error;
        for (let j = 0; j < p; j++) grad[j] += error * row[j];
      }
      if (Math.hypot(bias, ...grad) < 1e-6) break;
      intercept -= step * bias;
      for (let j = 0; j < p; j++) coef[j] -= step * grad[j];
    }
    return validate({ format, preprocessing, solvent: "D2O", grade, center, scale,
      coefficients: Array.from(coef), intercept, references,
      training: { source: "browser", optimizer: "batch_gradient_descent", maxIterations,
        stepMultiplier, iterations, step, pairs: n, regularizationC: .03 } });
  }
  function validate(model) {
    const numeric = (a, length) => Array.isArray(a) && a.length === length && a.every(Number.isFinite);
    if (!model || model.format !== format || model.preprocessing !== preprocessing ||
        model.solvent !== "D2O" || !Object.hasOwn(grades, model.grade) ||
        !["center", "scale", "coefficients"].every(k => numeric(model[k], bins + 2)) ||
        !model.scale.every(x => x > 0) || !Number.isFinite(model.intercept) ||
        !Array.isArray(model.references) || model.references.length > 120 ||
        !model.references.every(r => r && years.includes(r.year) && numeric(r.feature, bins)) ||
        years.some(y => model.references.filter(r => r.year === y).length < 2)) {
      throw Error("模型文件不兼容。请选择本工具导出的重水白茶 JSON 模型。");
    }
    return model;
  }
  function rank(model, feature) {
    const match = model.references.map(ref => {
      const vector = difference(feature, ref.feature);
      const score = model.coefficients.reduce((sum, coef, i) =>
        sum + coef * (vector[i] - model.center[i]) / model.scale[i], model.intercept);
      return { year: ref.year, score: sigmoid(score) };
    });
    return years.map(year => {
      const group = match.filter(ref => ref.year === year);
      return { year, score: mean(group.map(ref => ref.score)), count: group.length };
    }).sort((a, b) => b.score - a.score);
  }
  function rankDistance(model, feature) {
    return years.map(year => {
      const group = model.references.filter(ref => ref.year === year);
      return { year, distance: mean(group.map(ref => Math.hypot(...feature.map((x, i) => x - ref.feature[i])))) };
    }).sort((a, b) => a.distance - b.distance);
  }
  function review(model, feature, alternatives = []) {
    const ranked = rank(model, feature);
    const distance = rankDistance(model, feature);
    const otherYears = alternatives.map(other => rank(other, feature)[0].year);
    const votes = [...new Set([ranked[0].year, distance[0].year, ...otherYears])];
    return { ranked, distance, otherYears, needsReview: votes.length > 1,
      candidates: years.filter(year => votes.includes(year)) };
  }
  function combine(original, tuned, feature, weights) {
    const sources = [rank(original, feature), rank(tuned, feature), rankDistance(original, feature)];
    const scores = sources.map((source, index) => years.map(year => {
      const result = source.find(item => item.year === year);
      return index === 2 ? -result.distance : result.score;
    }));
    const scale = a => {
      const low = Math.min(...a), span = Math.max(Math.max(...a) - low, 1e-12);
      return a.map(x => (x - low) / span);
    };
    const pure = weights.indexOf(1);
    const vectors = pure < 0 ? scores.map(scale) : scores.map((a, i) => i === 2 ? scale(a) : a);
    return years.map((year, i) => ({
      year, score: weights.reduce((sum, w, k) => sum + w * vectors[k][i], 0),
      count: sources[0].find(item => item.year === year).count,
    })).sort((a, b) => b.score - a.score);
  }
  return { years, grades, analyze, train, validate, rank, rankDistance, review, combine, brukerExperiments, readBruker, isD2O };
})();
if (typeof module !== "undefined") module.exports = TeaAge;
