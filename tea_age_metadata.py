"""Read-only identity and spectral-file inspection for the TeaAge audit."""

import csv
import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "白茶FID-大创"
REGISTER = RAW / "白茶样品信息-黄彪0608.xlsx"
WEB = ROOT / "deliverables" / "tea_age_web_samples"
if not WEB.is_dir():
    WEB = ROOT.parent / "deliverables" / "tea_age_web_samples"
TEAS = {"白毫银针": "YZ", "银针": "YZ", "白牡丹": "MD", "牡丹": "MD", "寿眉": "SM"}
BRANDS = {"广福": "GF", "大延": "DY", "天湖": "TH"}
SITES = {"福鼎": "FD", "福州": "FZ"}
YEARS = (1, 3, 7)
PRIMARY_DATES = ("20221013", "20221024")
DMSO_DATES = ("20220904", "20220918", "20220922", "20220929")
EARLY_DATES = {"20220701": "reference_or_preparation", "20220708": "extraction_or_reference"}
RAW_COMPONENTS = ("fid", "ser")
PROCESSED_COMPONENTS = ("1r", "1i", "2rr", "2ri", "2ir", "2ii")
NATIVE_FILES = {"acqus", "procs", "proc2s", "title", *RAW_COMPONENTS, *PROCESSED_COMPONENTS}
CORE = r"(?P<tea>YZ|MD|SM)[\s_-]*(?P<brand>GF|DY|TH)"
SEP = r"[\s_-]+"
AGE = r"(?P<age>[137])"
SITE = r"(?P<site>FD|FZ)"
REP = r"(?P<rep>[12])"
MEDIUM = r"(?P<solvent>DMSO|D2O|重水)"
TAIL = r"[\w.]+"
TEMPLATES = (
    ("compact_age_site_solvent", CORE + r"[\s_-]*" + AGE + SEP + SITE + SEP + MEDIUM + "(?:" + SEP + REP + ")?"),
    ("site_age_replicate", CORE + SEP + SITE + SEP + AGE + SEP + REP + "(?:" + SEP + MEDIUM + ")?"),
    ("compact_age_method", CORE + r"[\s_-]*" + AGE + SEP + MEDIUM + SEP + TAIL),
    ("age_replicate_site_solvent", CORE + SEP + AGE + SEP + REP + SEP + SITE + SEP + MEDIUM + SEP + TAIL),
    ("age_replicate_solvent_method", CORE + SEP + AGE + SEP + REP + SEP + MEDIUM + "(?:" + SEP + SITE + ")?" + SEP + TAIL),
    ("chinese_acquisition", rf"(?P<tea>{'|'.join(TEAS)})\s*(?P<brand>{'|'.join(BRANDS)})\s*{AGE}\s*年"
     rf"{SEP}(?P<site>福鼎|福州)(?:库)?{SEP}{MEDIUM}(?:{SEP}{REP})?"),
)
METHOD_TITLE = {"NOESY1D": "noesy1d", "NOESYGPPR1D": "noesygppr1d"}


def relative(path):
    return Path(os.path.abspath(path)).relative_to(ROOT.parent).as_posix()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(out, name, rows, keys=None):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def joined(values):
    return " | ".join(sorted({str(v) for v in values if v not in ("", None)}))


def read_text(path):
    if not path.is_file():
        return ""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        return raw.decode("gb18030", errors="replace").strip()


def parameters(path):
    return dict(re.findall(r"^##\$(\w+)=[ \t]*([^\r\n]*)", read_text(path), re.M))


def digest(path):
    if not path or not path.is_file() or not path.stat().st_size:
        return ""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parse_name(value):
    name = unicodedata.normalize("NFKC", value).strip().upper()
    name = re.sub("[‐‑‒–—−]", "-", name)
    name = re.sub(r"^\d+\s*[-_]\s*[\w.]+\s*[-_]\s*", "", name)
    for rule, expression in TEMPLATES:
        match = re.fullmatch(expression, name, flags=re.I)
        if match:
            fields = {k: v for k, v in match.groupdict().items() if v is not None}
            for key, table in (("tea", TEAS), ("brand", BRANDS), ("site", SITES)):
                if key in fields:
                    fields[key] = table.get(fields[key], fields[key])
            if fields.get("solvent") == "重水":
                fields["solvent"] = "D2O"
            return rule, fields
    return "", {}


@dataclass(frozen=True)
class Identity:
    sample_id: str
    tea_type: str
    brand: str
    age_year: int
    storage_location: str
    shipment_batch: str
    register_number: int
    label_source: str
    register_name: str


def read_register():
    book = load_workbook(REGISTER, read_only=True, data_only=True)
    identities = {}
    try:
        rows = list(book["Sheet1"].iter_rows(min_row=1, max_col=6, values_only=False))
        for number_col, label_col in ((0, 1), (4, 5)):
            batch = rows[0][number_col].value
            for cells in rows[2:]:
                number = cells[number_col]
                if not isinstance(number.value, int):
                    continue
                cell = cells[label_col]
                site, brand, tea, year = re.fullmatch(
                    r"(福鼎|福州)库(大延|天湖|广福)(白毫银针|白?牡丹|寿眉)([137])年", cell.value
                ).groups()
                tea, brand, site = TEAS[tea], BRANDS[brand], SITES[site]
                sample_id = f"{tea}_{brand}_{year}Y_{site}"
                if sample_id in identities:
                    raise ValueError(f"Repeated register identity {sample_id}")
                identities[sample_id] = Identity(
                    sample_id, tea, brand, int(year), site, batch, number.value,
                    f"{REGISTER.name}#Sheet1!{number.coordinate}:{cell.coordinate}", cell.value
                )
        return identities
    finally:
        book.close()


def read_1r(file):
    proc = parameters(file.with_name("procs"))
    size = int(proc["SI"])
    endian = {"0": "<", "1": ">"}[proc["BYTORDP"]]
    dtype = np.dtype(endian + {"0": "i4", "2": "f8"}[proc["DTYPP"]])
    if size < 128 or file.stat().st_size < size * dtype.itemsize:
        raise ValueError("truncated or short 1r")
    offset = float(proc["OFFSET"])
    width = float(proc["SW_p"]) / float(proc["SF"])
    signal = np.fromfile(file, dtype=dtype, count=size)
    if not np.isfinite([offset, width]).all() or width <= 0:
        raise ValueError("invalid ppm axis")
    if not np.isfinite(signal).all() or np.min(signal) == np.max(signal):
        raise ValueError("constant or non-finite 1r")
    ppm = offset - np.arange(size) * width / size
    return ppm[::-1], signal[::-1]


def acquisition_dirs(root):
    found = set()
    for name, _, filenames in os.walk(root):
        if NATIVE_FILES.isdisjoint(filenames):
            continue
        folder = Path(name)
        if folder.name.isdecimal() and folder.parent.name == "pdata":
            found.add(folder.parents[1])
        elif not {"acqus", "fid", "ser"}.isdisjoint(filenames):
            found.add(folder)
    return sorted(found)


def native_files(folder):
    files = [folder / name for name in ("acqus", *RAW_COMPONENTS)]
    for proc in sorted((folder / "pdata").glob("*")):
        if proc.is_dir():
            files.extend(proc / name for name in (*PROCESSED_COMPONENTS, "procs", "proc2s", "title"))
    return [f for f in files if f.is_file()]


def instrument_key(text):
    match = re.search(r"/(20\d{6})/(\d+)/acqus\b", text.replace("\\", "/"))
    return "/".join(match.groups()) if match else ""


def identity_key(fields):
    if {"tea", "brand", "age", "site"} <= fields.keys():
        return "{tea}_{brand}_{age}Y_{site}".format(**fields)
    return ""


def experiment_kind(pulse, nucleus):
    known = {
        "1h_noesy_1d": {"noesygppr1d", "noesy1d", "noesypr1d"},
        "1h_zg30_1d": {"zg30"},
        "1h_zgpr_1d": {"zgpr"},
        "13c_direct_1d": {"zgpg30"},
        "13c_dept135_1d": {"deptsp135"},
        "hsqc_2d": {"hsqcedetgpsp.3", "hsqcedetgpsp"},
        "cosy_2d": {"cosygpmfppqf"},
        "noesy_2d": {"noesygpphpp"},
        "hmbc_2d": {"hmbclpndqf", "hmbcgplpndqf"},
        "tocsy_2d": {"mlevphpr.2", "mlevgpph19"},
    }
    for kind, pulses in known.items():
        if pulse in pulses:
            if kind.startswith("1h") and nucleus not in {"", "1H"}:
                return "UNKNOWN"
            return kind
    return "UNKNOWN"


def solvent_code(raw):
    value = raw.upper()
    if re.search(r"\bDMSO\b", value):
        return "DMSO"
    if re.search(r"\bD2O\b|\bD2O_", value):
        return "D2O"
    return ""


def document_label(date, number):
    """Screenshot transcription for ambiguous rows and image locators for the rest."""
    screens = {
        "20220904": [(1, 12, 3), (13, 25, 4), (26, 27, 5)],
        "20220918": [(1, 3, 6)],
        "20220922": [(1, 28, 7), (29, 368, 8)],
        "20220929": [(1, 2, 9)],
        "20221013": [(1, 28, 10), (29, 54, 11)],
        "20221024": [(1, 26, 12), (27, 52, 13)],
        "20230410": [(1, 26, 14)],
    }
    image_no = next((image for low, high, image in screens.get(date, []) if low <= number <= high), None)
    if date == "20220922" and number in {7, 8, 13} or date == "20221013" and number in {23, 24, 25}:
        image_no = None
    transcribed = {
        "20220922": {17: "YZTH3-FZ-dmso-2", 18: "YZTH7-FZ-dmso-2", 19: "SMTH1-FZ-dmso-2",
                     20: "SMTH3-FZ-dmso-2", 32: "YZDY3-FZ-dmso-2", 33: "YZDY7-FZ-dmso-2",
                     34: "MDDY1-FZ-dmso-2", 35: "MDDY3-FZ-dmso-2", 36: "MDGF7-FZ-dmso-2",
                     37: "SMDY1-FZ-dmso-2", 38: "SMDY3-FZ-dmso-2"},
        "20221024": {11: "MDDY-FD-7-1", 26: "MDGF-FD-7-2", 30: "MDGF-FD-1-2"},
    }
    documented = transcribed.get(date, {}).get(number, "")
    if not image_no:
        return "", ""
    return f"谱图样品信息.docx#截图{image_no}/实验{number}", documented
