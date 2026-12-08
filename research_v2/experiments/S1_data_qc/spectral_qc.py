"""Measure and plot label-blinded NMR QC signals for the frozen S1 cohort."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import percentile_filter
from scipy.signal import find_peaks, peak_widths

from freeze_inputs import OUT, ROOT, PROVENANCE, read_csv, write_csv, write_json, parameters, digest, verify
from tea_age_metadata import read_1r

GRID = np.linspace(.5, 9.5, 8193)
WATER = (GRID >= 4.5) & (GRID <= 5.1)
NOISE = (9.15, 9.45)
ANCHORS = {"a326": (3.262, .035, .014), "a353": (3.532, .035, .016), "a692": (6.919, .047, .025)}
ACQ_KEYS = "DATE BF1 PULPROG SOLVENT NUC1 TD AQ_mod BYTORDA DTYPA NC NS DS RG TE SW SW_h O1 GRPDLY DECIM DSPFVS".split()
PROC_KEYS = "PHC0 PHC1 SW_p SI SF OFFSET WDW FT_mod LB GB SSB BC_mod BYTORDP DTYPP NC_proc ME_mod XDIM".split()
FIG = OUT / "figures"


@dataclass
class Spectrum:
    blind_id: str
    domain: str
    ppm: np.ndarray
    real: np.ndarray
    imag: np.ndarray | None
    acq: dict
    proc: dict
    fid_check: dict


def median_sigma(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def area(x, y):
    return float(np.trapezoid(y, x))


def region(x, ends):
    return (x >= ends[0]) & (x <= ends[1])


def value(x):
    return float(x) if x is not None and np.isfinite(x) else None


def read_fid(file, acq):
    dtype = np.dtype({"0": "<", "1": ">"}[acq["BYTORDA"]] + {"0": "i4", "2": "f8"}[acq["DTYPA"]])
    td = int(acq["TD"])
    raw = np.fromfile(file, dtype=dtype, count=td)
    verify(len(raw) == td and td % 2 == 0 and np.isfinite(raw).all() and np.any(raw) and acq["AQ_mod"] == "3",
           "FID incompatible with acquisition parameters")
    pair = raw.astype(float).reshape(-1, 2)
    amplitude = np.hypot(pair[:, 0], pair[:, 1])
    early = float(np.sqrt(np.mean(amplitude[:1024] ** 2)))
    late = float(np.sqrt(np.mean(amplitude[-1024:] ** 2)))
    extrema = np.iinfo(dtype) if dtype.kind == "i" else None
    clipped = int(np.sum((raw == extrema.min) | (raw == extrema.max))) if extrema else None
    return dict(fid_td=td, fid_bytes=file.stat().st_size, fid_complex_points=len(amplitude),
                fid_late_early_rms_ratio=late / early if early else None, fid_integer_extrema=clipped)


def load_blind_spectra():
    """The identity key is used for routing only. Measurements receive no identity fields."""
    key = read_csv(PROVENANCE / "blind_id_key.csv")
    trace = {r["experiment_id"]: r for r in read_csv(PROVENANCE / "source_trace.csv")}
    spectra, params = [], []
    for row in key:
        eid, blind = row["experiment_id"], row["blind_id"]
        source = trace[eid]
        path = ROOT.parent / source["processed_path"]
        file = ROOT.parent / source["raw_path"]
        acq = parameters(ROOT.parent / source["acqus"])
        proc = parameters(path.with_name("procs"))
        verify(digest(path) == row["sha256"] and digest(file) == row["raw_sha256"]
               and digest(path.with_name("procs")) == row["proc_sha256"], f"{blind}: input changed after freeze")
        check = read_fid(file, acq)
        ppm, real = read_1r(path)
        iv = path.with_name("1i")
        imag = None
        if iv.is_file():
            verify(digest(iv) == source["imaginary_sha256"], f"{blind}: 1i changed after freeze")
            try:
                _, imag = read_1r(iv)
            except (ValueError, KeyError, OSError):
                pass
        domain = eid.split("/")[0]
        spectra.append(Spectrum(blind, domain, ppm, real.astype(float), imag, acq, proc, check))
        params.append(dict(blind_id=blind, domain=domain, **{f"acqus_{k}": acq.get(k, "") for k in ACQ_KEYS},
                           **{f"procs_{k}": proc.get(k, "") for k in PROC_KEYS}))
    return spectra, params


def measure_anchor(x, y, im, noise, center, half_search, half_area):
    indices = np.flatnonzero(region(x, (center - half_search, center + half_search)))
    local = y[indices]
    cutoff = max(noise * 5, .002 * float(np.max(y)))
    peaks, props = find_peaks(local, prominence=cutoff)
    if not len(peaks):
        return {}
    p = int(peaks[np.argmax(props["prominences"])])
    idx = int(indices[p])
    ppm = float(x[idx])
    prominence = float(props["prominences"][np.argmax(props["prominences"])])
    widths, _, left, right = peak_widths(local, [p], rel_height=.5)
    fwhm = float(widths[0] * (x[1] - x[0])) if left[0] > 0 and right[0] < len(local) - 1 and widths[0] >= 1 else None
    window = region(x, (center - half_area, center + half_area))
    wing = region(x, (ppm - .010, ppm + .010))
    yw, xw = y[wing], x[wing]
    positive = area(xw, np.maximum(yw, 0))
    negative = area(xw, np.maximum(-yw, 0))
    imag_ratio = None
    if im is not None and np.any(wing) and prominence > 0:
        imag_ratio = float(abs(im[idx] - np.mean([im[wing][0], im[wing][-1]])) / prominence)
    return dict(ppm=ppm, drift_ppm=ppm - center, prominence=prominence, snr=prominence / noise,
                fwhm_ppm=fwhm, area=value(area(x[window], np.maximum(y[window], 0))),
                negative_lobe_ratio=negative / positive if positive else None, imaginary_apex_ratio=imag_ratio)


def process(spectrum):
    q = spectrum
    verify(q.ppm[0] <= GRID[0] and q.ppm[-1] >= GRID[-1], f"{q.blind_id}: incomplete axis")
    scale = 2.0 ** int(q.proc["NC_proc"])
    raw = np.interp(GRID, q.ppm, q.real * scale)
    imag = np.interp(GRID, q.ppm, q.imag * scale) if q.imag is not None else None
    baseline = percentile_filter(raw, percentile=10, size=129)
    corrected = raw - baseline
    reference_scale = float(np.max(corrected[~WATER]))
    if not np.isfinite(reference_scale) or reference_scale <= 0:
        raise ValueError(f"{q.blind_id}: invalid non-water scale")
    origin = region(GRID, NOISE)
    # Raw and processed noise are both measured on the native grid, without clipping.
    noise_x = q.ppm[region(q.ppm, NOISE)]
    noise_y = q.real[region(q.ppm, NOISE)] * scale
    noise_fit = np.polyval(np.polyfit(noise_x, noise_y, 1), noise_x)
    noise = median_sigma(noise_y - noise_fit)
    verify(noise > 0, f"{q.blind_id}: degenerate noise estimate")
    native_corrected = q.real * scale - np.interp(q.ppm, GRID, baseline)
    native_imag = q.imag * scale if q.imag is not None else None
    peaks = {key: measure_anchor(q.ppm, native_corrected, native_imag, noise, *settings)
             for key, settings in ANCHORS.items()}
    primary = peaks["a326"]
    drift = [abs(a["drift_ppm"]) for a in peaks.values() if a.get("snr", 0) >= 10]
    norm = np.maximum(corrected, 0) / reference_scale
    norm[WATER] = 0
    raw_centered = (raw - np.median(raw[origin])) / reference_scale
    neg = area(GRID, np.maximum(-corrected / reference_scale, 0) * ~WATER)
    pos = area(GRID, norm)
    broad = region(GRID, (3.3, 4.4)) | region(GRID, (6.1, 8.5))
    broad_before = area(GRID, np.maximum(raw_centered, 0) * broad)
    broad_after = area(GRID, norm * broad)
    maxwater = float(np.max(np.abs(raw_centered[WATER])))
    row = dict(blind_id=q.blind_id, domain=q.domain,
               ppm_native_min=float(q.ppm[0]), ppm_native_max=float(q.ppm[-1]), ppm_native_step=float(q.ppm[1]-q.ppm[0]),
               ppm_grid_start=float(GRID[0]), ppm_grid_end=float(GRID[-1]), ppm_grid_points=len(GRID),
               phase_phc0_deg=float(q.proc["PHC0"]), phase_phc1_deg=float(q.proc["PHC1"]),
               reference_status="relative_landmarks_only_no_verified_standard", imaginary_status="readable" if imag is not None else "unavailable",
               anchor_count=len(drift), max_anchor_abs_drift_ppm=max(drift, default=None),
               primary_snr=primary.get("snr"), noise_sigma_scaled_units=noise,
               primary_fwhm_hz=value(primary.get("fwhm_ppm") * float(q.proc["SF"]) if primary.get("fwhm_ppm") is not None else None),
               residual_water_peak_ratio=maxwater,
               residual_water_abs_area=float(area(GRID, np.abs(raw_centered) * WATER)),
               baseline_span_rel_peak=float(np.ptp(np.percentile(baseline[~WATER], [5, 95])) / reference_scale),
               negative_to_positive_ratio=neg / pos if pos else None,
               intensity_peak_before_scaling=reference_scale,
               procs_nc_proc=int(q.proc["NC_proc"]),
               positive_area_post_base_pre_water=float(area(GRID, np.maximum(corrected, 0))),
               positive_area_post_base_post_water=float(pos * reference_scale),
               normalized_area=pos, broad_region_area_ratio=broad_after / broad_before if broad_before else None,
               normalization_factor=1 / reference_scale, **q.fid_check)
    for anchor, data in peaks.items():
        for name in ("ppm", "drift_ppm", "snr", "fwhm_ppm", "area", "negative_lobe_ratio", "imaginary_apex_ratio"):
            row[f"{anchor}_{name}"] = data.get(name)
        row[f"{anchor}_norm_area"] = data["area"] / reference_scale if data.get("area") is not None else None
    curves = dict(raw=raw, centered=raw_centered, signed=corrected / reference_scale, norm=norm,
                  imaginary=imag, applied_baseline=baseline)
    return row, curves


def domain_bounds(rows, fields):
    bounds = {}
    for domain in sorted({r["domain"] for r in rows}):
        for field in fields:
            observed = np.array([r[field] for r in rows if r["domain"] == domain and r[field] is not None])
            n = len(observed)
            center = float(np.median(observed)) if n else None
            scale = median_sigma(observed) if n else None
            bounds[domain, field] = (center, scale, n)
    return bounds


def robust_flags(row, fields, bounds):
    flags = []
    for field in fields:
        center, scale, _ = bounds[row["domain"], field]
        observed = row[field]
        if observed is not None and scale and abs(observed - center) > 3 * scale:
            flags.append(field)
    return flags


def score_spectra(rows):
    fields = ("primary_fwhm_hz", "residual_water_peak_ratio", "baseline_span_rel_peak")
    bounds = domain_bounds(rows, (*fields, "procs_nc_proc"))
    for r in rows:
        flags = robust_flags(r, fields, bounds)
        if r["primary_snr"] is None:
            flags.append("primary_anchor_unresolved")
        elif r["primary_snr"] < 10:
            flags.append("snr_below_10")
        if r["primary_fwhm_hz"] is None:
            flags.append("fwhm_unresolved")
        if r["anchor_count"] < 2:
            flags.append("fewer_than_two_anchors_above_snr10")
        if r["max_anchor_abs_drift_ppm"] is not None and r["max_anchor_abs_drift_ppm"] > .02:
            flags.append("anchor_drift_gt_0.02_ppm")
        phase = [r[f"{a}_imaginary_apex_ratio"] for a in ANCHORS if r[f"{a}_imaginary_apex_ratio"] is not None]
        lobes = [r[f"{a}_negative_lobe_ratio"] for a in ANCHORS if r[f"{a}_negative_lobe_ratio"] is not None]
        if sum(v > .25 for v in phase) >= 2 or sum(v > .15 for v in lobes) >= 2:
            flags.append("phase_lineshape_proxy")
        if r["fid_integer_extrema"]:
            flags.append("fid_integer_extrema")
        center, sigma, _ = bounds[r["domain"], "procs_nc_proc"]
        if abs(r["procs_nc_proc"]-center) > max(8, 3*sigma):
            flags.append("processing_scale_exponent_outlier")
        r["qc_flags"] = ";".join(flags)
        r["status"] = "review_flagged" if flags else "screened_no_flags"
    return [dict(domain=d, metric=f, median=m, robust_sd=s, n=n) for (d, f), (m, s, n) in bounds.items()]


def pair_rows(rows, curves):
    by_id = {r["blind_id"]: r for r in rows}
    groups = defaultdict(list)
    for row in read_csv(PROVENANCE / "blind_id_key.csv"):
        groups[row["sample_id"]].append(row)
    pairs = []
    ordered = [sorted((r["replicate_id"], r["blind_id"]) for r in vv) for vv in groups.values() if len(vv) == 2]
    for i, pair in enumerate(sorted(ordered), 1):
        verify([t[0] for t in pair] == ["1", "2"], "Unknown repeat pairing")
        ida, idb = [t[1] for t in pair]
        ra, rb = by_id[ida], by_id[idb]
        verify(ra["domain"] == rb["domain"], "Cross-domain pair in primary cohort")
        aa, bb = (curves[k]["norm"] for k in (ida, idb))
        a, b = aa[~WATER], bb[~WATER]
        dot = float(np.dot(a, b))
        norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
        shifts, cvs = [], []
        max_lag = math.floor(.020 / (GRID[1] - GRID[0]))
        fixed = np.ones(len(GRID), dtype=bool)
        fixed[:max_lag] = fixed[-max_lag:] = False
        for lag in range(-max_lag, max_lag+1):
            fixed &= ~np.roll(WATER, lag)
        x = aa[fixed]
        shifted = [(float(np.corrcoef(x, np.roll(bb, lag)[fixed])[0,1]), lag) for lag in range(-max_lag,max_lag+1)]
        best, lag = max(shifted, key=lambda x: (x[0], -abs(x[1])))
        rec = dict(pair_id=f"P{i:02d}", blind_rep1=ida, blind_rep2=idb, domain=ra["domain"],
                   pearson=float(np.corrcoef(a, b)[0, 1]), cosine=dot / (norm_a * norm_b),
                   pearson_guarded_no_shift=float(np.corrcoef(x, bb[fixed])[0,1]),
                   pearson_best_diagnostic_lag=best, best_diagnostic_shift_rep2_ppm=float(lag*(GRID[1]-GRID[0])),
                   rmse_norm=float(np.sqrt(np.mean((a-b)**2))),
                   distance_unit_l2=float(np.linalg.norm(a / norm_a - b / norm_b)),
                   normalized_total_area_rep1=ra["normalized_area"], normalized_total_area_rep2=rb["normalized_area"],
                   normalized_total_area_abs_diff=abs(ra["normalized_area"]-rb["normalized_area"]),
                   normalized_total_area_rel_diff=abs(ra["normalized_area"]-rb["normalized_area"]) /
                   ((ra["normalized_area"]+rb["normalized_area"])/2))
        for anchor, (center, _, width) in ANCHORS.items():
            left_ppm, right_ppm = ra[f"{anchor}_ppm"], rb[f"{anchor}_ppm"]
            xa, xb = ra[f"{anchor}_norm_area"], rb[f"{anchor}_norm_area"]
            reliable = (left_ppm is not None and right_ppm is not None and min(ra[f"{anchor}_snr"], rb[f"{anchor}_snr"]) >= 10
                        and max(abs(left_ppm-center), abs(right_ppm-center)) < width - .002 and (xa+xb) > 0)
            shift = abs(left_ppm-right_ppm) if left_ppm is not None and right_ppm is not None else None
            cv = (math.sqrt(2) * abs(xa-xb)/(xa+xb)) if reliable else None
            rec.update({f"{anchor}_peak_abs_delta_ppm":shift, f"{anchor}_int_area_rep1":xa, f"{anchor}_int_area_rep2":xb,
                        f"{anchor}_paired_cv":cv, f"{anchor}_integration_reliable":reliable})
            if reliable:
                shifts.append(shift)
                cvs.append(cv)
        rec.update(max_reliable_peak_delta_ppm=max(shifts, default=None),
                   paired_window_cv_median=float(np.median(cvs)) if cvs else None, reliable_windows=len(cvs))
        pairs.append(rec)
    verify(len(pairs) == 48, "Expected 48 validated replicate pairs")
    fields = ("pearson", "cosine", "rmse_norm", "max_reliable_peak_delta_ppm", "normalized_total_area_rel_diff", "paired_window_cv_median")
    bounds = domain_bounds(pairs, fields)
    for p in pairs:
        flags = robust_flags(p, fields, bounds)
        # Low error or high similarity is welcome and is not a pair anomaly.
        flags = [f for f in flags if (p[f] < bounds[p["domain"], f][0]) == (f in {"pearson", "cosine"})]
        if not p["reliable_windows"]:
            flags.append("no_reliable_integration_windows")
        if p["pearson"] < .50:
            flags.append("pearson_below_0.50_descriptive_review")
        p["pair_review_flags"] = ";".join(flags)
    return pairs


def draw_spectra(rows, curves):
    files = []
    for start in range(0, len(rows), 10):
        fig, axes = plt.subplots(5, 2, figsize=(12.5, 12), sharex=True, layout="constrained")
        for i, (ax, row) in enumerate(zip(axes.flat, rows[start:start+10])):
            c = curves[row["blind_id"]]
            ax.plot(GRID, c["centered"], color="#646E7E", linewidth=.55, label="Native 1r (resampled)")
            ax.plot(GRID, c["norm"], color="#075989", linewidth=.65, label="QC display after baseline/mask")
            ax.axvspan(4.5, 5.1, color="#BAC3CD", alpha=.25)
            ax.axhline(0, color="#8A9199", linewidth=.5)
            ax.set(xlim=(9.5, .5), ylim=(-.22, 1.1), title=row["blind_id"] + ("  *" if row["qc_flags"] else ""))
            if i == 0:
                ax.legend(loc="upper left", fontsize=7)
        fig.suptitle(f"Blinded S1 spectra {start+1}–{min(start+10,len(rows))} of {len(rows)} (* review flag)")
        fig.supxlabel("Chemical shift (ppm)")
        fig.supylabel("Intensity relative to non-water peak (water may exceed display scale)")
        p = FIG / f"blind_spectra_{start//10+1:02d}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        files.append(p)
    return files


def draw_pairs(pairs, curves):
    for start in range(0, len(pairs), 12):
        fig, axes = plt.subplots(4, 3, figsize=(14, 10.5), sharex=True, layout="constrained")
        for idx, (ax, p) in enumerate(zip(axes.flat, pairs[start:start+12])):
            for key, color, label in (("blind_rep1", "#006A87", "Repeat 1"), ("blind_rep2", "#BC5116", "Repeat 2")):
                ax.plot(GRID, curves[p[key]]["norm"], color=color, linewidth=.72, alpha=.83, label=label)
            ax.axvspan(4.5, 5.1, color="#C5CDD5", alpha=.25)
            ax.set(xlim=(9.5, .5), ylim=(-.015, 1.05),
                   title=f'{p["pair_id"]}  r={p["pearson"]:.3f}' + ("  *" if p["pair_review_flags"] else ""))
            if idx == 0:
                ax.legend(loc="upper left", fontsize=8)
        fig.suptitle(f"S1 technical replicates {start+1}–{start+12} of {len(pairs)} (* review flag)")
        fig.supxlabel("Chemical shift (ppm)")
        fig.supylabel("Peak-normalized intensity (arb. units)")
        fig.savefig(FIG / f"technical_pairs_{start//12+1:02d}.png", dpi=160)
        plt.close(fig)
    domains = sorted({p["domain"] for p in pairs})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    fields = (("pearson", "Pearson r", 1), ("cosine", "Cosine similarity", 1),
              ("rmse_norm", "RMSE (relative intensity)", 1),
              ("max_reliable_peak_delta_ppm", "Maximum reliable landmark shift (ppm)", 1),
              ("normalized_total_area_rel_diff", "Whole-spectrum area difference (%)", 100),
              ("paired_window_cv_median", "Median paired window CV (%)", 100))
    rng = np.random.default_rng(42)
    for ax, (field, label, multiplier) in zip(axes.flat, fields):
        ticks = []
        for i, d in enumerate(domains):
            obs = [p[field] * multiplier for p in pairs if p["domain"] == d and p[field] is not None]
            ticks.append(f"{d[:4]}-{d[4:6]}-{d[6:]}\nn={len(obs)}")
            if obs:
                ax.boxplot(obs, positions=[i], widths=.5, showfliers=False)
                ax.scatter(i + rng.uniform(-.16, .16, len(obs)), obs, s=15, alpha=.65, color=["#006A87", "#BC5116"][i])
        ax.set(xticks=range(len(domains)), xticklabels=ticks, ylabel=label)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("S1 replicate agreement by acquisition domain (48 physical pairs)")
    fig.savefig(FIG / "replicate_domain_distributions.png", dpi=200)
    plt.close(fig)


def draw_detailed(rows, curves):
    flagged = [r for r in rows if r["qc_flags"]]
    for start in range(0, len(flagged), 10):
        fig, axes = plt.subplots(5, 2, figsize=(12.5, 12), sharex=True, layout="constrained")
        for idx, ax in enumerate(axes.flat):
            if start+idx >= len(flagged):
                ax.axis("off")
                continue
            row = flagged[start+idx]
            c = curves[row["blind_id"]]
            ax.plot(GRID, c["signed"], color="#075989", linewidth=.75, label="Signed real after baseline")
            if c["imaginary"] is not None:
                ax.plot(GRID, c["imaginary"] / row["intensity_peak_before_scaling"], color="#AB5417", linewidth=.55,
                        alpha=.65, label="Native imaginary component")
            ax.axhline(0, color="#8A9199", linewidth=.5)
            ax.set(xlim=(3.6, 3.15), ylim=(-.35, 1.05), title=row["blind_id"])
            if idx == 0:
                ax.legend(loc="upper left", fontsize=7)
        fig.suptitle(f"Blinded flagged spectra {start+1}–{min(start+10,len(flagged))} of {len(flagged)} — phase/peak detail")
        fig.supxlabel("Chemical shift (ppm)")
        fig.supylabel("Intensity relative to non-water peak")
        fig.savefig(FIG / f"flagged_phase_detail_{start//10+1:02d}.png", dpi=160)
        plt.close(fig)


def main():
    verify((OUT / "data_snapshot.json").is_file(), "Freeze inputs first")
    FIG.mkdir(exist_ok=True)
    spectra, params = load_blind_spectra()
    rows, curves = [], {}
    pilots = defaultdict(list)
    for record in spectra:
        if len(pilots[record.domain]) < 6:
            pilots[record.domain].append(record.blind_id)
        row, trace = process(record)
        curves[row["blind_id"]] = trace
        rows.append(row)
    bounds = score_spectra(rows)
    pairs = pair_rows(rows, curves)
    write_csv(OUT, "qc_spectra.csv", rows)
    write_csv(OUT, "qc_pairs.csv", pairs)
    write_csv(OUT, "flagged_pairs.csv", [p for p in pairs if p["pair_review_flags"]], list(pairs[0]))
    write_csv(OUT, "acquisition_processing_parameters.csv", params)
    write_csv(OUT, "qc_domain_thresholds.csv", bounds)
    write_json(OUT / "qc_protocol.json", dict(
        pilot_ids=pilots, noise_window_ppm=NOISE, water_window_ppm=[4.5,5.1], native_landmarks=ANCHORS,
        review_thresholds=dict(snr=10, drift_abs_ppm=.02, domain_robust_sd=3,
                               phase_imaginary_apex_ratio=.25, phase_negative_lobe_ratio=.15, phase_affected_anchors=2,
                               processing_exponent_min_abs_delta=8),
        supplemental_pair_review=dict(pearson_descriptive=.50, max_uniform_lag_ppm=.020,
                                      selected_after_first_blind_screen=True, changes_prepared_data=False),
        label_inputs_to_measurement=[], analysis_ppm=[.5,9.5], baseline_quantile=10, baseline_window_points=129,
    ))
    np.savez_compressed(OUT / "blind_qc_curves.npz", ppm=GRID, blind_id=np.array(list(curves)),
                        **{name: np.stack([np.full(len(GRID), np.nan) if c[name] is None else c[name] for c in curves.values()]).astype("float32")
                           for name in ("raw", "imaginary", "applied_baseline", "signed", "norm")})
    draw_spectra(rows, curves)
    draw_detailed(rows, curves)
    draw_pairs(pairs, curves)
    print("S1 spectral alerts", Counter(flag for r in rows for flag in r["qc_flags"].split(";") if flag))
    print("S1 flagged spectra", sum(bool(r["qc_flags"]) for r in rows), "flagged pairs", sum(bool(p["pair_review_flags"]) for p in pairs))


if __name__ == "__main__":
    main()
