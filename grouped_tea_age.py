"""分组验证白茶年份。运行 python grouped_tea_age.py，结果写入 result/tea_age_grouped。

按送样表 Sheet1 的茶类、品牌、年份与库位唯一匹配送样批次和序号，结合原谱
标题核对。register_match 是目录描述对应的送样记录，只有 included 行进入模型。
相同登记样品的合格谱先分别归一化再平均，每组在一次划分中只占一个位置。
采谱程序取自 acqus。保留含 D2O 的体系，原始溶剂字符串在台账中逐谱列出。

按 procs 的加工谱轴重采样至 0.5–9.5 ppm，用局部分位数扣基线并屏蔽水峰。
效应分解对九个茶类×年份组合等权，以 64 个积分的组间及组内平方偏差计量。
主实验每个组合留两组；迁移实验留出完整茶类。距离阈值仅由训练对确定。
两种 CNN 均复用原双分支 CNN+SPP，从头训练，8192 点、100 步、每步 4 正 4 负。
两者均采用不同样品的同类同年正例，无合成混谱。对照允许跨茶类跨年负例，
改进版仅用同类跨年负例。双方交换输入取平均，以 0.5 判定同年。
"""
import csv
import hashlib
import itertools
import json
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import numpy as np
from scipy.ndimage import percentile_filter
from sklearn.metrics import roc_curve

from DeepMID_TeaAge import build_deepmid, tf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "result" / "tea_age_grouped"
GRID = np.linspace(0.5, 9.5, 8193)
SEED = 42
STEPS = 100


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parameters(path):
    return dict(re.findall(r"^##\$(\w+)=\s*([^\r\n]+)", path.read_text(errors="replace"), re.M))


def spectrum(folder, masked_ranges=((4.5, 5.1),)):
    proc = parameters(folder / "procs")
    size = int(proc["SI"])
    dtype = ("<" if int(proc["BYTORDP"]) == 0 else ">") + {"0": "i4", "2": "f8"}[proc["DTYPP"]]
    signal = np.fromfile(folder / "1r", dtype=dtype, count=size)
    axis = float(proc["OFFSET"]) - np.arange(size) * float(proc["SW_p"]) / float(proc["SF"]) / size
    if len(signal) != size or axis[-1] > GRID[0] or axis[0] < GRID[-1]:
        raise ValueError(f"Incomplete processed spectrum: {folder}")
    x = np.interp(GRID, axis[::-1], signal[::-1])
    x = np.maximum(x - percentile_filter(x, percentile=10, size=129), 0)
    for left, right in masked_ranges:
        x[(GRID >= left) & (GRID <= right)] = 0
    if not np.isfinite(x).all() or x.sum() == 0:
        raise ValueError(f"Empty or invalid signal: {folder}")
    return x / x.sum()


def sample_register():
    from openpyxl import load_workbook

    path = ROOT / "白茶FID-大创" / "白茶样品信息-黄彪0608.xlsx"
    book = load_workbook(path, read_only=True, data_only=True)
    records = {}
    try:
        rows = list(book["Sheet1"].values)
        for row in rows[2:]:
            for col in (0, 4):
                number, description = row[col:col+2]
                if not isinstance(number, int):
                    continue
                site, brand, grade, year = re.fullmatch(
                    r"(福鼎|福州)库(大延|天湖|广福)(白毫银针|白?牡丹|寿眉)(\d+)年", description).groups()
                group = "_".join([{"白毫银针":"YZ", "牡丹":"MD", "白牡丹":"MD", "寿眉":"SM"}[grade],
                                  {"大延":"DY", "天湖":"TH", "广福":"GF"}[brand], year+"Y",
                                  {"福鼎":"FD", "福州":"FZ"}[site]])
                if group in records:
                    raise ValueError(f"Ambiguous sample register match: {group}")
                records[group] = f"{rows[0][col]}-{number:02d}"
    finally:
        book.close()
    return records


def cohort():
    register = sample_register()
    groups = defaultdict(list)
    ledger = []
    digests = {}
    legacy = json.loads((ROOT / "model/tea_age/holdout_dirs.json").read_text())
    for path in sorted((ROOT / "data_processed/D2O_FLAT").iterdir()):
        if not path.is_dir():
            continue
        grade, brand, year, site, solvent, seq, rep, *_ = path.name.split("_")
        folder = path / "pdata/1"
        title = (folder / "title").read_text(errors="replace").strip()
        acq = parameters(path / "acqus")
        pulse, medium = [acq[k].strip("<>") for k in ("PULPROG", "SOLVENT")]
        group = "_".join([grade, brand, year, site])
        simple = f"{grade}{brand}-{site}-{year[:-1]}-{rep[3:]}"
        dated = rf"{grade}{brand}-{year[:-1]}-{rep[3:]}\s+.*\b{site}\b.*"
        if grade not in {"MD", "SM", "YZ"} or year not in {"1Y", "3Y", "7Y"}:
            status = "unknown_label"
        elif group not in register:
            status = "absent_from_register"
        elif title != simple and not re.fullmatch(dated, title):
            status = "unconfirmed_title"
        elif pulse != "noesygppr1d" or "D2O" not in medium.upper():
            status = "other_acquisition"
        elif "noesy1d" in title:
            status = "conflicting_title_sequence"
        else:
            status = "included"
            digest = hashlib.sha256((folder / "1r").read_bytes()).digest()
            if digest in digests:
                if digests[digest] != group:
                    raise ValueError(f"Identical spectrum in different groups: {group}, {digests[digest]}")
                status = "duplicate"
            else:
                digests[digest] = group
                groups[group].append(spectrum(folder))
        ledger.append(dict(directory=path.name, candidate_group=group, register_match=register.get(group, ""), grade=grade,
                           year=year, brand=brand, site=site, rep=rep, folder_sequence=seq,
                           folder_solvent=solvent, instrument_sequence=pulse, instrument_solvent=medium,
                           title=title, status=status, legacy_split=next(
                               (k for k in ("train", "holdout") if path.name in legacy[k]), "")))
    names = sorted(groups)
    return ledger, names, np.array([np.mean(groups[n], axis=0) for n in names])


def effects(x, grades, years):
    # Trapezoidal integration, 64 equal-width regions. Equal weight per grade/year cell.
    bins = ((x[:, :-1] + x[:, 1:]) / 2).reshape(len(x), 64, 128).sum(axis=2) * np.diff(GRID)[0]
    cells = [[bins[(grades == g) & (years == y)] for y in sorted(set(years))] for g in sorted(set(grades))]
    means = np.array([[c.mean(axis=0) for c in row] for row in cells])
    center = means.mean(axis=(0, 1))
    g = means.mean(axis=1, keepdims=True) - center
    y = means.mean(axis=0, keepdims=True) - center
    components = [np.square(g).sum(axis=-1).mean(), np.square(y).sum(axis=-1).mean(),
                  np.square(means - center - g - y).sum(axis=-1).mean(),
                  np.mean([np.square(c - c.mean(axis=0)).sum(axis=1).mean() for row in cells for c in row])]
    save("effects.csv", [dict(effect=k, variance=v, percent=100*v/sum(components))
                         for k, v in zip(("grade", "year", "interaction", "within_cell"), components)])


def pairs(indices, grades, within=True):
    return np.array([(i, j) for i, j in itertools.combinations(indices, 2)
                     if not within or grades[i] == grades[j]], dtype=int)


def distance(x, p):
    return -np.linalg.norm(x[p[:, 0]] - x[p[:, 1]], axis=1)


def fit_checkpoints(x, years, training, test, checkpoints):
    rng = np.random.default_rng(SEED)
    tf.keras.utils.set_random_seed(SEED)
    model = build_deepmid(x.shape[1])
    same = years[training[:, 0]] == years[training[:, 1]]
    pools = [training[~same], training[same]]
    evaluation_batches = np.array_split(test, max(1, int(np.ceil(len(test) / 16))))
    labels = np.repeat([0., 1.], 4)
    for step in range(1, max(checkpoints) + 1):
        batch = np.vstack([pool[rng.integers(len(pool), size=4)] for pool in pools])
        reverse = rng.random(8) < .5
        batch[reverse] = batch[reverse, ::-1]
        model.train_on_batch([x[batch[:, 0]], x[batch[:, 1]]], labels)
        if step in checkpoints:
            scores = []
            for pair_batch in evaluation_batches:
                left, right = x[pair_batch[:, 0]], x[pair_batch[:, 1]]
                forward = model([left, right], training=False)
                backward = model([right, left], training=False)
                scores.extend(((forward + backward) / 2).numpy().ravel())
            yield step, np.asarray(scores)


def fit_predict(x, years, training, test):
    return next(fit_checkpoints(x, years, training, test, (STEPS,)))[1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ledger, names, signals = cohort()
    grades = np.array([n.split("_")[0] for n in names])
    years = np.array([n.split("_")[2] for n in names])
    effects(signals, grades, years)
    # Unit maximum per candidate-group mean for CNN input.
    x = (signals[:, :-1] / signals.max(axis=1, keepdims=True)).astype("float32")[:, :, None]
    rng = np.random.default_rng(SEED)
    main_test = []
    for g, y in sorted(set(zip(grades, years))):
        ids = np.flatnonzero((grades == g) & (years == y))
        if len(ids) < 4:
            raise ValueError(f"Too few groups to split {g}/{y}")
        main_test.extend(rng.choice(ids, size=2, replace=False))
    test_names = {names[i] for i in main_test}
    save("ledger.csv", [dict(row, main_split=("test" if row["candidate_group"] in test_names else "train")
                             if row["status"] == "included" else "") for row in ledger])
    predictions, metrics = [], []
    folds = {"main": sorted(main_test), **{f"transfer_{g}": np.flatnonzero(grades == g) for g in sorted(set(grades))}}
    for fold, held in folds.items():
        train = np.setdiff1d(np.arange(len(names)), held)
        fixed = pairs(held, grades)
        train_pairs = pairs(train, grades)
        truth = years[fixed[:, 0]] == years[fixed[:, 1]]
        train_truth = years[train_pairs[:, 0]] == years[train_pairs[:, 1]]
        fpr, tpr, thresholds = roc_curve(train_truth, distance(signals, train_pairs))
        threshold = thresholds[np.argmax(tpr - fpr)]
        for method in ("distance", "deepmid_mixed_negative", "deepmid_within_grade"):
            print(fold, method, flush=True)
            cutoff = threshold if method == "distance" else .5
            if method == "distance":
                scores = distance(signals, fixed)
            else:
                training = train_pairs
                if method == "deepmid_mixed_negative":
                    all_pairs = pairs(train, grades, within=False)
                    i, j = all_pairs.T
                    training = all_pairs[(years[i] != years[j]) | (grades[i] == grades[j])]
                scores = fit_predict(x, years, training, fixed)
            called = scores >= cutoff
            for (i, j), actual, score, pred in zip(fixed, truth, scores, called):
                predictions.append(dict(fold=fold, method=method, grade=grades[i], left=names[i],
                                        right=names[j], same_year=int(actual), score=score, cutoff=cutoff, call=int(pred)))
            for g in sorted(set(grades[fixed[:, 0]])) + ["ALL"]:
                mask = np.ones(len(truth), dtype=bool) if g == "ALL" else grades[fixed[:, 0]] == g
                pos, neg = mask & truth, mask & ~truth
                tp, tn = called[pos].sum(), (~called[neg]).sum()
                metrics.append(dict(fold=fold, method=method, grade=g, same_correct=tp, same_total=pos.sum(),
                                    same_rate=tp/pos.sum(), cross_correct=tn, cross_total=neg.sum(),
                                    cross_rate=tn/neg.sum(), balanced_accuracy=(tp/pos.sum()+tn/neg.sum())/2))
    save("predictions.csv", predictions)
    save("comparison.csv", metrics)


if __name__ == "__main__":
    main()
