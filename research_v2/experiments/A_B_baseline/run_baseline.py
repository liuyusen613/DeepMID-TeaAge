"""Train one approved A/B baseline and score only the nine validation identities."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import importlib.metadata as packages
from pathlib import Path
import platform
import sys
from time import perf_counter

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from prepare_dataset import OUT, ROOT, hash_file, read_csv, read_json, require, write_csv, write_json
from tea_age_cohort import GRADES, YEARS, load_samples, web_feature

BASELINES = {
    "B1": ("64 段线性 SVM", 64),
    "B4": ("64 段 Random Forest", 64),
    "B5": ("原结构 DeepMID", 8192),
    "B2": ("8192 点全谱线性 SVM", 8192),
    "B3": ("全谱 PCA-SVM", 8192),
}
MAIN_SEED = 42
SEEDS = (42, 137, 2026)
CONFIG_DIR = OUT / "model_configs"
LOG_DIR = OUT / "training_logs"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def load_development():
    data = read_json(OUT / "data_version.json")
    manifest = OUT / "development_manifest.csv"
    cache = OUT / "development_curves.npz"
    require(hash_file(manifest)==data["development_manifest_sha256"] and
            hash_file(cache)==data["development_cache_sha256"], "A stage files changed")
    rows = read_csv(manifest)
    samples = load_samples(manifest)
    expected = data["fixed_membership"]
    require({s.sample_id for s in samples if s.split=="train"}==set(expected["train"]) and
            {s.sample_id for s in samples if s.split=="validation"}==set(expected["validation"]) and
            len(samples)==34 and all(r["split"] in {"train","validation"} for r in rows),
            "Unexpected or missing development identity")
    with np.load(cache,allow_pickle=False) as npz:
        reps={str(k):v for k,v in zip(npz["sample_ids"],npz["representatives"],strict=True)}
        views={str(k):v for k,v in zip(npz["experiment_ids"],npz["views"],strict=True)}
    require(set(reps)=={s.sample_id for s in samples} and set(views)=={r["experiment_id"] for r in rows}
            and not (set(reps) & set(expected["test"])), "Historic ID present in training payload")
    grouped = {s.sample_id:[views[r["experiment_id"]] for r in rows if r["sample_id"]==s.sample_id] for s in samples}
    return data, samples, reps, grouped


def as_groups(samples, grade):
    train = [s for s in samples if s.grade==grade and s.split=="train"]
    valid = [s for s in samples if s.grade==grade and s.split=="validation"]
    require(set(s.year for s in train)==set(s.year for s in valid)==set(YEARS) and len(valid)==3,
            f"Wrong year coverage for {grade}")
    return train,valid


def model_for(baseline, seed):
    if baseline=="B4":
        return RandomForestClassifier(n_estimators=200,max_depth=3,min_samples_leaf=2,max_features="sqrt",
                                      random_state=seed,n_jobs=1)
    steps = [("variance",VarianceThreshold(0))]
    if baseline=="B3":
        steps.append(("pca",PCA(n_components=5,svd_solver="full")))
    return Pipeline(steps + [("scale",StandardScaler()),("svc",SVC(kernel="linear",C=1,
                    decision_function_shape="ovr",random_state=seed))])


def summarize(rows):
    y=[r["true_year"] for r in rows]
    p=[r["predicted_year"] for r in rows]
    return dict(n=len(rows),correct=sum(a==b for a,b in zip(y,p,strict=True)),accuracy=float(accuracy_score(y,p)),
                macro_f1=float(f1_score(y,p,labels=list(YEARS),average="macro",zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(y,p)))


def predict_row(sample, predicted, values, kind):
    require(predicted in YEARS and set(values)==set(YEARS) and np.isfinite(list(values.values())).all(),
            f"Invalid prediction for {sample.sample_id}")
    ranked=sorted(values.values(),reverse=True)
    return dict(sample_id=sample.sample_id,grade=sample.grade,split="validation",true_year=sample.year,
                predicted_year=predicted,correct=predicted==sample.year,views=len(sample.scans),
                score_kind=kind, top_gap=float(ranked[0]-ranked[1]), **{f"score_{y}":float(values[y]) for y in YEARS})


def fit_classical(baseline, seed, samples, reps, artifact):
    features={i:np.array(web_feature(curve)) if baseline in {"B1","B4"} else curve for i,curve in reps.items()}
    rows, grade_cfg = [], {}
    for grade in GRADES:
        train,valid=as_groups(samples,grade)
        x=np.stack([features[s.sample_id] for s in train])
        y=np.array([s.year for s in train])
        t=np.stack([features[s.sample_id] for s in valid])
        fit=model_for(baseline,seed).fit(x,y)
        pred=fit.predict(t)
        scores=fit.predict_proba(t) if baseline=="B4" else fit.decision_function(t)
        score_type="class_probability" if baseline=="B4" else "SVM_ovr_decision_score"
        check_again=None
        if baseline!="B4":
            repeat=model_for(baseline,seed).fit(x,y)
            check_again=bool(np.array_equal(repeat.predict(t),pred) and
                             np.allclose(repeat.decision_function(t),scores,atol=1e-12,rtol=1e-12))
            require(check_again, f"{baseline} failed deterministic repeat for {grade}")
        rows.extend(predict_row(s,str(prediction),dict(zip(fit.classes_,scores_i,strict=True)),score_type)
                    for s,prediction,scores_i in zip(valid,pred,scores,strict=True))
        path=artifact/f"{grade}.joblib"
        joblib.dump(fit,path)
        require(np.array_equal(joblib.load(path).predict(t),pred), f"Saving changed predictions for {grade}")
        kept=x.shape[1] if baseline=="B4" else int(fit.named_steps["variance"].get_support().sum())
        effective=5 if baseline=="B3" else kept
        grade_cfg[grade]=dict(train_ids=[s.sample_id for s in train], validation_ids=[s.sample_id for s in valid],
                              input_features=x.shape[1],features_after_constant_filter=kept,model_features=effective,
                              fit_parameter_details={k:v for k,v in fit.get_params().items()
                                                     if isinstance(v,(str,int,float,bool,type(None)))},
                              fixed_seed_repeat_verified=check_again,saved_model=path.relative_to(OUT).as_posix(),
                              model_sha256=hash_file(path))
        if baseline=="B3":
            pca=fit.named_steps["pca"]
            grade_cfg[grade]["pca_explained_variance_ratio"]=pca.explained_variance_ratio_.tolist()
        print(f"{grade} train={len(train)} val={len(valid)} input={x.shape[1]} model_features={effective} "
              f"correct={sum(a==b.year for a,b in zip(pred,valid,strict=True))}/{len(valid)}",flush=True)
    return rows,grade_cfg,{}


def fit_deepmid(seed, samples, reps, views, artifact, run_key):
    from tea_age_dual import fit_grade, pair_pools, rank_cnn
    from DeepMID_TeaAge import build_deepmid, tf
    from run_augmented_grouped import predict

    rows, grade_cfg, eligible_rows, val_metrics, scores_rows = [], {}, [], [], []
    for grade in GRADES:
        train,valid=as_groups(samples,grade)
        pools=pair_pools(train)
        require(all(pools),f"Empty DeepMID pair pool for {grade}")
        for n,pool in enumerate(pools):
            for a,b in pool:
                left,right=train[a],train[b]
                require(left.sample_id!=right.sample_id and left.split==right.split=="train" and
                        (left.year==right.year)==(n<3),f"Invalid B5 pair for {grade}")
                eligible_rows.append(dict(grade=grade,left_sample_id=left.sample_id,right_sample_id=right.sample_id,
                                          left_year=left.year,right_year=right.year,same_year=n<3))
        refs=[dict(sample_id=s.sample_id,year=s.year) for s in train]
        print(f"{grade} train={len(train)} val={len(valid)} eligible_positive={sum(map(len,pools[:3]))} "
              f"eligible_negative={sum(map(len,pools[3:]))} steps=300 seed={seed}",flush=True)
        start=perf_counter()
        step,metrics=fit_grade(grade,train,valid,refs,reps,views,[300],seed,True,artifact)
        val_metrics.extend(metrics)
        require(step==300,"Unexpected DeepMID checkpoint")
        model=build_deepmid(8192)
        path=artifact/f"{grade}.weights.h5"
        model.load_weights(str(path))
        reference_curves=np.load(artifact/f"{grade}.references.npy",allow_pickle=False)
        query=np.stack([reps[s.sample_id] for s in valid])
        prediction,pair_scores=rank_cnn(model,reference_curves,refs,query,predict)
        rows.extend(predict_row(s,p["predicted_year"],p["scores"],"DeepMID_mean_match_score")
                    for s,p in zip(valid,prediction,strict=True))
        for q,score in zip(valid,pair_scores,strict=True):
            scores_rows.extend(dict(grade=grade,query_sample_id=q.sample_id,query_year=q.year,
                                    reference_sample_id=ref["sample_id"],reference_year=ref["year"],score=float(v))
                               for ref,v in zip(refs,score,strict=True))
        grade_cfg[grade]=dict(train_ids=[s.sample_id for s in train],validation_ids=[s.sample_id for s in valid],
                              references=refs,input_features=8192,model_features=8192,parameter_count=model.count_params(),
                              same_year_candidate_pairs=[len(pool) for pool in pools[:3]],
                              different_year_candidate_pairs=[len(pool) for pool in pools[3:]],
                              steps=step,saved_model=path.relative_to(OUT).as_posix(),model_sha256=hash_file(path),
                              reference_sha256=hash_file(artifact/f"{grade}.references.npy"))
        print(f"{grade} training and inference took {perf_counter()-start:.2f}s",flush=True)
    write_csv(LOG_DIR,f"{run_key}_pair_pool.csv",eligible_rows)
    write_csv(LOG_DIR,f"{run_key}_validation_pairs.csv",val_metrics)
    write_csv(LOG_DIR,f"{run_key}_match_scores.csv",scores_rows)
    details=dict(tensorflow=tf.__version__,visible_devices=[x.name for x in tf.config.get_visible_devices()])
    return rows,grade_cfg,details


def run(baseline,seed):
    data,samples,reps,views = load_development()
    name,input_dim=BASELINES[baseline]
    run_key=f"{baseline}_seed{seed}"
    measures=OUT/"run_results"
    artifact=OUT/"model_artifacts"/run_key
    for path in (CONFIG_DIR,LOG_DIR,measures):
        path.mkdir(exist_ok=True)
    completed=measures/f"{run_key}.json"
    require(not completed.exists(),f"Run already completed: {run_key}")
    artifact.mkdir(parents=True,exist_ok=False)
    print(f"Start {run_key}",flush=True)
    stamp=now()
    start=perf_counter()
    with (LOG_DIR/f"{run_key}.log").open("x",encoding="utf8") as log,redirect_stdout(log):
        print(f"{stamp} {run_key} manifest={data['development_manifest_sha256']}",flush=True)
        if baseline=="B5":
            rows,by_grade,details=fit_deepmid(seed,samples,reps,views,artifact,run_key)
        else:
            rows,by_grade,details=fit_classical(baseline,seed,samples,reps,artifact)
        require({r["sample_id"] for r in rows}==set(data["fixed_membership"]["validation"]) and len(rows)==9,
                "Validation rows differ from the approved nine independent identities")
        overall=summarize(rows)
        print(overall,flush=True)
    desc={
        "B1":"positive bin areas / sum, square-root, variance and standardization fitted on training tea",
        "B2":"full normalized 8192 vector, variance and standardization fitted on training tea",
        "B3":"full normalized 8192 vector, training nonconstant columns, centered PCA 5, training component scaling",
        "B4":"positive bin areas / sum, square-root, no fitted scaler",
        "B5":"full normalized 8192 vector, train-only repeat views plus fixed jitter/noise; validation representatives",
    }
    common_versions={k:packages.version(k) for k in ("numpy","scipy","scikit-learn","joblib")}
    cfg=dict(run_key=run_key,method=baseline,title=name,random_seed=seed,primary_seed=MAIN_SEED,
             dataset_manifest_sha256=data["dataset_manifest_sha256"],development_manifest_sha256=data["development_manifest_sha256"],
             development_cache_sha256=data["development_cache_sha256"],data_version_sha256=hash_file(OUT/"data_version.json"),
             source_commit=data["worktree_commit"],source_files=data["code_hashes"],runner_sha256=hash_file(Path(__file__).resolve()),
             train_ids=data["fixed_membership"]["train"],validation_ids=data["fixed_membership"]["validation"],
             feature_representation=desc[baseline],input_features=input_dim,grade_models=by_grade,
             training_spec=dict(architecture="original build_deepmid, dual Conv1D + SPP",optimizer="Adam",lr=1e-4,
                                loss="binary_crossentropy",dropout=.2,steps=300,batch_pairs=6,
                                positive_and_negative_pairs_per_step=[3,3],random_swap=True,
                                augmentation=dict(shift_points=[-8,8],gaussian_noise_sigma=[.0003,.0012]),
                                inference="mean of both input orders, then unweighted mean over references by true year")
                           if baseline=="B5" else {"validation_used_to_tune":False},
             versions=dict(python=sys.version.split()[0],platform=platform.platform(),**common_versions,**details),
             command=sys.argv,started_at=stamp,finished_at=now(),duration_seconds=round(perf_counter()-start,6))
    config_file=CONFIG_DIR/f"{run_key}.json"
    write_json(config_file,cfg)
    write_json(completed,dict(run_key=run_key,method=baseline,seed=seed,config_sha256=hash_file(config_file),
                             metrics=overall,predictions=rows))
    print(f"Completed {run_key}: {overall}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=BASELINES)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=MAIN_SEED)
    arg=parser.parse_args()
    require(arg.seed==MAIN_SEED or arg.method in {"B4","B5"},"Only stochastic baselines use additional seeds")
    run(arg.method,arg.seed)


if __name__=="__main__":
    main()
