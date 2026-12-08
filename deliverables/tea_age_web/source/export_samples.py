"""Export one compatible D2O CSV per physical sample without mixing the held-out set."""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parents[2]))

from grouped_tea_age import GRID, ROOT, cohort, parameters, spectrum
from run_grouped_training_trend import load_holdout


GRADES = {"YZ": "白毫银针", "MD": "白牡丹", "SM": "寿眉"}


def read_on_web_grid(folder):
    proc = parameters(folder / "procs")
    size = int(proc["SI"])
    dtype = ("<" if int(proc["BYTORDP"]) == 0 else ">") + {"0": "i4", "2": "f8"}[proc["DTYPP"]]
    raw = np.fromfile(folder / "1r", dtype=dtype, count=size)
    axis = float(proc["OFFSET"]) - np.arange(size) * float(proc["SW_p"]) / float(proc["SF"]) / size
    if len(raw) != size or axis[-1] > GRID[0] or axis[0] < GRID[-1] or not np.isfinite(raw).all():
        raise ValueError(f"Invalid or incomplete spectrum: {folder}")
    return np.interp(GRID, axis[::-1], raw[::-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    ledger, names, means = cohort()
    held, _ = load_holdout(names)
    held_ids = {names[i] for i in held}
    scans = defaultdict(list)
    for row in ledger:
        if row["status"] == "included":
            scans[row["candidate_group"]].append(row["directory"])
    output.mkdir(parents=True, exist_ok=False)
    counters, rows = Counter(), []
    for sample, mean in zip(names, means):
        grade, brand, year, site = sample.split("_")
        split = "留出测试" if sample in held_ids else "网站训练"
        counters[split, grade] += 1
        stem = f"{grade}_T{counters[split, grade]:02d}_{year}" if split == "留出测试" else f"{year}_{grade}_{brand}_{site}"
        relative = Path(split) / GRADES[grade] / f"{stem}.csv"
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Pick the measured scan closest to this tea's mean among its eligible replicates.
        candidates = [(directory, ROOT / "data_processed" / "D2O_FLAT" / directory / "pdata/1")
                      for directory in scans[sample]]
        directory, folder = min(candidates, key=lambda pair: np.linalg.norm(spectrum(pair[1]) - mean))
        signal = read_on_web_grid(folder)
        np.savetxt(dest, np.column_stack((GRID[::-1], signal[::-1])), delimiter=",",
                   header="ppm,intensity", comments="", fmt=("%.10f", "%.12g"))
        rows.append(dict(用途=split, 茶类=GRADES[grade], 标称年份=year, 网站文件=relative.as_posix(),
                         样品编号=sample, 来源目录=directory, 合格重复谱条数=len(candidates)))
    with (output / "样本索引与留出答案.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "使用说明.txt").write_text(
        "在网页的训练模式选择茶类，然后多选“网站训练”下同名子目录中的全部 CSV。\n"
        "训练文件名带 1Y、3Y、7Y 前缀，网页会自动填写年份。\n"
        "测试时使用训练完成的模型，从“留出测试”下同名子目录单独选一份 CSV。\n"
        "留出文件名末尾是登记年份，例如 YZ_T01_3Y.csv 为 3 年，可通过“样本索引与留出答案.csv”核对。\n"
        "\n谱图来自已核验的 D₂O 一维白茶数据，每份实物茶样导出一条代表谱。\n"
        "从合格的重复谱中选与样品平均谱最接近的一条，重采样到 0.5–9.5 ppm，共 8,193 点。\n"
        "CSV 保留信号强度，基线校正和溶剂峰处理由网页执行。\n",
        encoding="utf-8-sig",
    )
    for key, count in sorted(counters.items()):
        print(*key, count)


if __name__ == "__main__":
    main()
