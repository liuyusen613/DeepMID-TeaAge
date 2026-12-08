"""Physical-sample splits and D2O spectrum preparation for the dual-route study."""

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import percentile_filter


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "deliverables" / "tea_age_web"
if not WEB.is_dir():
    WEB = ROOT.parent / "deliverables" / "tea_age_web"
WEB_SAMPLES = ROOT / "deliverables" / "tea_age_web_samples"
if not WEB_SAMPLES.is_dir():
    WEB_SAMPLES = ROOT.parent / "deliverables" / "tea_age_web_samples"
PROJECT_INDEX = WEB_SAMPLES / "样本索引与留出答案.csv"
GRADES = {"YZ": "白毫银针", "MD": "白牡丹", "SM": "寿眉"}
YEARS = ("1Y", "3Y", "7Y")
GRID = np.linspace(0.5, 9.5, 8193)
WATER = (GRID[:-1] >= 4.5) & (GRID[:-1] <= 5.1)


@dataclass
class Sample:
    sample_id: str
    grade: str
    year: str
    split: str
    scans: list = field(default_factory=list)


def grade_code(value):
    codes = {name: code for code, name in GRADES.items()}
    codes.update({"银针": "YZ", "牡丹": "MD"})
    code = codes.get(value, value.upper())
    if code not in GRADES:
        raise ValueError(f"Unknown tea grade: {value!r}. Use YZ, MD or SM.")
    return code


def load_samples(path, project=False, seed=42):
    """Group repeat scans before assigning or checking the split."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    samples, used_files = {}, set()
    for row in rows:
        if project:
            split = {"网站训练": "train", "留出测试": "test"}[row["用途"]]
            sample_id, grade, year, name = (row[key] for key in ("样品编号", "茶类", "标称年份", "网站文件"))
        else:
            sample_id, grade, year, split, name = (row[key] for key in ("sample_id", "grade", "year", "split", "path"))
            if "solvent" in row and row["solvent"].strip().upper() != "D2O":
                raise ValueError(f"The D2O dual route requires D2O spectra: {name}")
        sample_id, year, split = sample_id.strip(), year.strip().upper(), split.strip().lower()
        grade = grade_code(grade.strip())
        if not sample_id or not name.strip() or year not in YEARS or split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid manifest row for {sample_id!r}: expected ID, year (1Y/3Y/7Y), split and path.")
        file = (path.parent / name.strip()).resolve()
        if not file.is_file() or file in used_files:
            raise ValueError(f"Spectrum path must refer to a unique file: {file}")
        used_files.add(file)
        sample = samples.setdefault(sample_id, Sample(sample_id, grade, year, split))
        if (sample.grade, sample.year, sample.split) != (grade, year, split):
            raise ValueError(f"Conflicting labels or splits for physical sample {sample_id!r}.")
        sample.scans.append(file)
    if not samples:
        raise ValueError(f"No physical samples in {path}.")
    ordered = sorted(samples.values(), key=lambda sample: sample.sample_id)
    if project:
        held = [sample for sample in ordered if sample.split == "test"]
        rng = np.random.default_rng(seed)
        for grade in GRADES:
            for year in YEARS:
                candidates = [s for s in ordered if (s.grade, s.year, s.split) == (grade, year, "train")]
                if len(candidates) < 3 or sum((s.grade, s.year) == (grade, year) for s in held) != 2:
                    raise ValueError(f"Unexpected project cohort size for {grade} {year}.")
                rng.choice(candidates).split = "validation"
    return ordered


def scan_hashes(samples):
    hashes, owners = {}, {}
    for sample in samples:
        hashes[sample.sample_id] = []
        for file in sample.scans:
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if digest in owners:
                raise ValueError(f"Duplicate spectrum for {owners[digest]!r} and {sample.sample_id!r}: {file}")
            owners[digest] = sample.sample_id
            hashes[sample.sample_id].append(digest)
    return hashes


def spectrum(file):
    """Apply the same grid, baseline, solvent mask and peak scaling as the webpage."""
    if file.name == "1r":
        from tea_age_metadata import read_1r

        ppm, intensity = read_1r(file)
        return _prepare_spectrum(ppm, intensity, file)
    with file.open(encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
        delimiter = next((token for token in ("\t", ";", ",") if token in header), ",")
        columns = next(csv.reader([header], delimiter=delimiter, skipinitialspace=True))
        if [name.strip().lower() for name in columns] != ["ppm", "intensity"]:
            raise ValueError(f"Expected two columns ppm,intensity: {file}")
        records = [row for row in csv.reader(handle, delimiter=delimiter, skipinitialspace=True) if row]
    if not 128 <= len(records) <= 200000 or any(len(row) != 2 for row in records):
        raise ValueError(f"Expected 128–200,000 finite ppm/intensity rows: {file}")
    rows = np.asarray(records, dtype=float)
    if not np.isfinite(rows).all():
        raise ValueError(f"Expected 128–200,000 finite ppm/intensity rows: {file}")
    if rows[0, 0] > rows[-1, 0]:
        rows = rows[::-1]
    ppm, intensity = rows.T
    return _prepare_spectrum(ppm, intensity, file)


def _prepare_spectrum(ppm, intensity, file):
    if np.any(np.diff(ppm) <= 0) or ppm[0] > GRID[0] or ppm[-1] < GRID[-1]:
        raise ValueError(f"ppm must be strictly ordered and cover 0.5–9.5: {file}")
    signal = np.interp(GRID, ppm, intensity)
    corrected = np.maximum(signal[:-1] - percentile_filter(signal, percentile=10, size=129)[:-1], 0)
    corrected[WATER] = 0
    peak = corrected.max()
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f"No valid signal after preprocessing: {file}")
    return corrected / peak


def representative(scans):
    """Give each physical tea one reference or query, regardless of scan count."""
    curve = np.mean(scans, axis=0)
    return curve / curve.max()


def web_feature(curve):
    area = curve.reshape(64, 128).sum(axis=1)
    return np.sqrt(area / area.sum()).tolist()
