"""Read-only access to the frozen A/B experiment and shared C reports."""

from collections import Counter
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
AB = OUT.parent / "A_B_baseline"
sys.path.insert(0, str(AB))
from prepare_dataset import hash_file, read_csv, read_json, require, write_csv, write_json
from run_baseline import BASELINES, GRADES, SEEDS, YEARS, load_development, summarize

NAMES = {"YZ": "白毫银针", "MD": "白牡丹", "SM": "寿眉"}
DIRECTIONS = [("1Y","3Y"),("3Y","1Y"),("3Y","7Y"),("7Y","3Y"),("1Y","7Y"),("7Y","1Y")]


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(x).replace("|", "\\|") for x in cells) + " |"
    return "\n".join([line(headers), line(["---"]*len(headers)), *(line(row) for row in rows)])


def write_md(name, sections):
    (OUT / name).write_text("\n\n".join(sections)+"\n", encoding="utf8")


def score_rows(rows):
    result = []
    for grade in ("ALL", *GRADES):
        group=[r for r in rows if grade=="ALL" or r["grade"]==grade]
        counts=Counter((r["true_year"],r["predicted_year"]) for r in group)
        result.append(dict(grade=grade,**summarize(group),
                           **{f"pred_{y}":sum(counts[a,y] for a in YEARS) for y in YEARS},
                           **{f"recall_{y}":counts[y,y]/sum(counts[y,b] for b in YEARS) for y in YEARS},
                           **{f"{a}_to_{b}":counts[a,b] for a,b in DIRECTIONS}))
    return result


def audit_frozen_sources():
    frozen=read_json(AB/"result_integrity.json")
    for f,h in frozen["outputs"].items():
        require(hash_file(AB/f)==h,f"Changed B artifact: {f}")
    version=read_json(AB/"data_version.json")
    for f,h in version["code_hashes"].items():
        require(hash_file(ROOT/f)==h,f"Changed approved source: {f}")
    for f,key in (("development_manifest.csv","development_manifest_sha256"),
                  ("development_curves.npz","development_cache_sha256"),
                  ("dataset_manifest.csv","dataset_manifest_sha256")):
        require(hash_file(AB/f)==version[key],f"Changed frozen data: {f}")
    registry={r["experiment_id"]:r for r in read_csv(AB/"experiment_registry.csv")}
    expected={f"{m}_seed{s}" for m in BASELINES for s in (SEEDS if m in ("B4","B5") else (42,))}
    require(set(registry)==expected,"Missing or extra baseline runs")
    runs, source_files={},{}
    dev_truth={r["sample_id"]:(r["grade"],r["year"]) for r in read_csv(AB/"development_manifest.csv") if r["split"]=="validation"}
    for key,row in registry.items():
        require(row["status"]=="completed_validation" and row["historical_test_evaluated"]=="0",key)
        f,c,log=(AB/row[col] for col in ("results","config","training_log"))
        run=read_json(f)
        cfg=read_json(c)
        require(hash_file(c)==run["config_sha256"]==row["config_sha256"],f"Config hash mismatch {key}")
        require(run["seed"]==cfg["random_seed"]==int(row["random_seed"]) and cfg["run_key"]==key==run["run_key"],key)
        require(cfg["train_ids"]==version["fixed_membership"]["train"] and
                cfg["validation_ids"]==version["fixed_membership"]["validation"] and
                cfg["development_manifest_sha256"]==version["development_manifest_sha256"],f"Wrong cohort {key}")
        require(log.is_file() and "correct" in log.read_text(encoding="utf8"),f"Missing training log {key}")
        predictions=run["predictions"]
        require(len(predictions)==9 and {r["sample_id"] for r in predictions}==set(dev_truth)
                and all(r["split"]=="validation" and (r["grade"],r["true_year"])==dev_truth[r["sample_id"]]
                        and r["correct"]==(r["true_year"]==r["predicted_year"]) for r in predictions),key)
        require(summarize(predictions)==run["metrics"],f"Metrics disagree {key}")
        runs[key]=run
        for p in (f,c,log):
            source_files[p.relative_to(AB).as_posix()]=hash_file(p)
        for model in cfg["grade_models"].values():
            wf=AB/model["saved_model"]
            require(hash_file(wf)==model["model_sha256"],f"Changed B model: {wf}")
            source_files[model["saved_model"]]=model["model_sha256"]
            if row["method"]=="B5":
                refs=wf.with_name(wf.name.split(".")[0]+".references.npy")
                require(hash_file(refs)==model["reference_sha256"],f"Changed B5 references: {refs}")
                source_files[refs.relative_to(AB).as_posix()]=model["reference_sha256"]
        if row["method"]=="B5":
            for suffix in ("pair_pool","validation_pairs","match_scores"):
                path=AB/"training_logs"/f"{key}_{suffix}.csv"
                source_files[path.relative_to(AB).as_posix()]=hash_file(path)
    exported=read_csv(AB/"predictions_by_sample.csv")+read_csv(AB/"predictions_additional_seeds.csv")
    check={(r["method"],int(r["seed"]),r["sample_id"]):r for r in exported}
    require(len(exported)==len(check)==81,"Exported baseline predictions incomplete")
    for run in runs.values():
        for r in run["predictions"]:
            v=check[run["method"],run["seed"],r["sample_id"]]
            require(all(str(r[k])==v[k] for k in ("true_year","predicted_year","correct","grade")),f"Export mismatch {r['sample_id']}")
    return version,runs,source_files


def trace_config(experiment, data, scripts, details):
    return dict(experiment_id=experiment, source_commit=data["worktree_commit"],
                dataset_manifest_sha256=data["dataset_manifest_sha256"],
                development_manifest_sha256=data["development_manifest_sha256"],
                development_cache_sha256=data["development_cache_sha256"],
                train_ids=data["fixed_membership"]["train"],
                validation_ids=data["fixed_membership"]["validation"] if details.get("uses_validation") else [],
                historical_test_accessed=False,
                code_sha256={p.name:hash_file(p) for p in scripts},**details)
