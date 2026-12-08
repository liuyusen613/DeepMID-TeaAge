"""Change the contiguous feature bin count and keep the B1 pipeline frozen."""

import platform

import joblib
import numpy as np
import sklearn
from sklearn.metrics import confusion_matrix

from common import AB, OUT, DIRECTIONS, GRADES, NAMES, YEARS, hash_file, load_development
from common import read_json, require, score_rows, table, trace_config, write_csv, write_json, write_md
from run_baseline import as_groups, model_for, predict_row
from tea_age_cohort import web_feature

RUN = "C1_svm128_seed42"


def bins_feature(curve, bins):
    area = curve.reshape(bins, 8192 // bins).sum(axis=1)
    return np.sqrt(area / area.sum())


def main():
    data, samples, reps, _ = load_development()
    baseline = read_json(AB / "run_results/B1_seed42.json")
    previous = {r["sample_id"]:r for r in baseline["predictions"]}
    models = OUT / "c1_models"
    models.mkdir(exist_ok=True)
    features64 = {sid:bins_feature(curve, 64) for sid,curve in reps.items()}
    features128 = {sid:bins_feature(curve, 128) for sid,curve in reps.items()}
    require(all(np.array_equal(features64[sid], web_feature(curve)) for sid,curve in reps.items()),
            "Generalized 64-bin implementation differs from production")
    predictions, changes, confusion, configurations = [], [], [], {}
    for grade in GRADES:
        train, val = as_groups(samples, grade)
        labels = [s.year for s in train]
        train_x = [features64[s.sample_id] for s in train]
        val_x = [features64[s.sample_id] for s in val]
        original = model_for("B1",42).fit(train_x,labels)
        control_scores = original.decision_function(val_x)
        archived_scores = np.array([[previous[s.sample_id][f"score_{y}"] for y in original.classes_] for s in val])
        require(np.allclose(control_scores, archived_scores, rtol=1e-12,atol=1e-12) and
                original.predict(val_x).tolist()==[previous[s.sample_id]["predicted_year"] for s in val],
                f"B1 negative control failed {grade}")
        train_x = [features128[s.sample_id] for s in train]
        val_x = [features128[s.sample_id] for s in val]
        fit = model_for("B1",42).fit(train_x,labels)
        path = models / f"{grade}.joblib"
        joblib.dump(fit,path)
        pred = fit.predict(val_x)
        scores = fit.decision_function(val_x)
        persisted = joblib.load(path)
        require(np.array_equal(persisted.predict(val_x),pred) and
                np.array_equal(persisted.decision_function(val_x),scores), "Persisted C1 prediction changed")
        require(np.array_equal(model_for("B1",42).fit(train_x,labels).decision_function(val_x), scores),
                "Repeated C1 fit changed")
        for s,p,v in zip(val,pred,scores,strict=True):
            r = predict_row(s,str(p),dict(zip(fit.classes_,v,strict=True)),"SVM_ovr_decision_score")
            predictions.append(dict(experiment_id=RUN,seed=42,**r))
            before = previous[s.sample_id]
            changes.append(dict(sample_id=s.sample_id,grade=grade,true_year=s.year,
                                prediction_64=before["predicted_year"],prediction_128=str(p),
                                correct_64=before["correct"],correct_128=r["correct"],
                                changed=before["predicted_year"]!=str(p)))
        for model, guess in (("B1_seed42",[previous[s.sample_id]["predicted_year"] for s in val]),(RUN,pred)):
            matrix = confusion_matrix([s.year for s in val],guess,labels=YEARS)
            confusion.extend(dict(experiment_id=model,grade=grade,true_year=y,
                                  **{f"pred_{t}":int(matrix[i,j]) for j,t in enumerate(YEARS)})
                             for i,y in enumerate(YEARS))
        configurations[grade] = dict(training=[s.sample_id for s in train],validation=[s.sample_id for s in val],
                                     input_dim=len(train_x[0]),output_dim=int(fit.named_steps["variance"].get_support().sum()),
                                     b1_max_decision_score_delta=float(np.max(np.abs(control_scores-archived_scores))),
                                     model_sha256=hash_file(path))
    config = trace_config(RUN,data,[OUT/"run_c1.py", OUT/"common.py", AB/"run_baseline.py"],
        dict(uses_validation=True,random_seed=42,baseline_archive_sha256=hash_file(AB/"run_results/B1_seed42.json"),
             bins=128,input_points=8192,points_per_bin=64,
             features="sqrt(sum in contiguous bin / sum across all bins) on unchanged development representative",
             model=dict(kernel="linear",C=1,decision_function_shape="ovr",train_only=["VarianceThreshold(0)","StandardScaler"]),
             python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,grades=configurations))
    write_json(OUT/"c1_config.json",config)
    write_csv(OUT,"c1_predictions.csv",predictions)
    write_csv(OUT,"c1_prediction_changes.csv",changes)
    write_csv(OUT,"c1_confusion_matrices.csv",confusion)
    metrics = [dict(experiment_id=k,bins=b,**m) for k,b,p in (("B1_seed42",64,baseline["predictions"]),
                 (RUN,128,predictions)) for m in score_rows(p)]
    write_csv(OUT,"c1_metrics.csv",metrics)
    gained = [r["sample_id"] for r in changes if not r["correct_64"] and r["correct_128"]]
    lost = [r["sample_id"] for r in changes if r["correct_64"] and not r["correct_128"]]
    sections = ["# C1 64 段与 128 段线性 SVM",
        "每茶类独立训练 1、3、7 年三分类。固定 25 个训练实物和 9 个验证实物，Seed 42。使用相同的平均代表谱、全谱相对积分开平方、训练集内常量过滤与标准化，以及参数相同的线性 SVM。128 段每段 64 点，64 段每段 128 点。64 段复算逐实物预测和分数均通过归档一致性核验。",
        "## 指标与九格 Recall",
        table(["实验","范围","命中","Accuracy","Macro-F1","Balanced Accuracy","1 年","3 年","7 年"],
              ([r["experiment_id"],r["grade"],f"{r['correct']}/{r['n']}",
                 *(f"{r[x]:.3f}" for x in ("accuracy","macro_f1","balanced_accuracy","recall_1Y","recall_3Y","recall_7Y"))]
               for r in metrics)),
        "总 Recall 按年份汇总三个茶类。三个茶类行分别给出九格 Recall。每格验证只有一个实物。",
        "## 逐实物预测变化",
        table(["茶类","实物","真实","64 段","128 段","变化"],
              ([NAMES[r["grade"]],r["sample_id"],r["true_year"],r["prediction_64"],r["prediction_128"],
                "改对" if not r["correct_64"] and r["correct_128"] else "改错" if r["correct_64"] and not r["correct_128"]
                else "错判方向改变" if r["changed"] else "一致"] for r in changes)),
        "## 混淆矩阵",
        "每行是真实年份，三个整数分别是预测 1、3、7 年的数量。",
        table(["实验","茶类","真实年份","预测 1 年","预测 3 年","预测 7 年"],
              ([r["experiment_id"],r["grade"],r["true_year"],*(r[f"pred_{y}"] for y in YEARS)] for r in confusion)),
        "## 结论",
        f"改对 {len(gained)} 条（{'、'.join(gained) or '无'}），改错 {len(lost)} 条（{'、'.join(lost) or '无'}）。"
        "银针预测全部相同。寿眉的 3→7 错判仍在，寿眉和白牡丹各新增一个 7→3。"
        "Accuracy、Macro-F1 和 Balanced Accuracy 均下降，现有固定验证下保留 64 段。"
        "每格仅一个验证实物，结果适用于本次探索性对照。",
        "复现文件：[配置](c1_config.json)、[逐实物预测](c1_predictions.csv)、[混淆矩阵](c1_confusion_matrices.csv)、[指标和错判方向](c1_metrics.csv)。"]
    write_md("C1_64_vs_128_REPORT.md",sections)
    print([(r["experiment_id"],r["grade"],r["correct"]) for r in metrics],flush=True)


if __name__ == "__main__":
    main()
