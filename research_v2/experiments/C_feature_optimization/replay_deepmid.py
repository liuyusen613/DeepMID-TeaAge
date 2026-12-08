"""Record losses in the unmodified B5 training loop and verify against its archive."""

import itertools
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from common import AB, OUT, ROOT, GRADES, SEEDS, YEARS, load_development
from common import hash_file, read_csv, read_json, require, trace_config, write_csv, write_json
from run_baseline import as_groups, now, predict_row


def replay(seed, grade, train, valid, reps, views, archived, folder):
    import grouped_tea_age as original
    from run_augmented_grouped import predict
    from tea_age_dual import fit_grade, pair_pools, rank_cnn

    refs = [dict(sample_id=s.sample_id, year=s.year) for s in train]
    id_to_sample = {s.sample_id: s for s in train}
    pools = pair_pools(train)
    expected_pairs = {(train[a].sample_id, train[b].sample_id) for p in pools for a, b in p}
    pool_rows = [r for r in read_csv(AB / "training_logs" / f"B5_seed{seed}_pair_pool.csv")
                 if r["grade"] == grade]
    require(len(pool_rows) == len(expected_pairs) and
            {(r["left_sample_id"], r["right_sample_id"]) for r in pool_rows} == expected_pairs and
            all(r["left_sample_id"] != r["right_sample_id"] and
                r["left_year"] == id_to_sample[r["left_sample_id"]].year and
                r["right_year"] == id_to_sample[r["right_sample_id"]].year and
                (r["same_year"] == "True") == (r["left_year"] == r["right_year"]) for r in pool_rows),
            "Original pair pool differs from the replay cohort")
    original_builder = original.build_deepmid
    losses, built = [], []

    def monitored_builder(*args, **kwargs):
        model = original_builder(*args, **kwargs)
        built.append(model)
        train_on_batch = model.train_on_batch
        previous_total, previous_count = 0.0, 0.0

        def monitored_batch(*batch_args, **batch_kwargs):
            nonlocal previous_total, previous_count
            result = train_on_batch(*batch_args, **batch_kwargs)
            reported = float(np.asarray(result).reshape(-1)[0])
            tracker = model._loss_tracker
            total = float(tracker.total.numpy())
            count = float(tracker.count.numpy())
            require(count > 0, "Missing Keras loss tracker")
            if count == previous_count:
                batch_loss = float(tracker.result().numpy())
            else:
                batch_loss = (total - previous_total) / (count - previous_count)
            losses.append(dict(seed=seed, grade=grade, step=len(losses) + 1,
                               keras_reported_loss=reported, batch_loss_from_tracker=batch_loss,
                               loss_tracker_count=count))
            previous_total, previous_count = total, count
            return result

        model.train_on_batch = monitored_batch
        return model

    with patch.object(original, "build_deepmid", side_effect=monitored_builder):
        step, checkpoint = fit_grade(grade, train, valid, refs, reps, views, [300], seed, True, folder)
    require(step == len(losses) == 300 and len(built) == 1, "Unexpected replay length")
    require(np.isfinite([r["batch_loss_from_tracker"] for r in losses]).all(), "Invalid loss")
    model = built[0]
    train_curves = np.load(folder / f"{grade}.references.npy", allow_pickle=False)
    queries = np.stack([reps[s.sample_id] for s in valid])
    replay_prediction, replay_scores = rank_cnn(model, train_curves, refs, queries, predict)
    rows = [predict_row(s, p["predicted_year"], p["scores"], "DeepMID_mean_match_score")
            for s, p in zip(valid, replay_prediction, strict=True)]
    baseline_result, baseline_config = archived
    original_predictions = {r["sample_id"]: r for r in baseline_result["predictions"] if r["grade"] == grade}
    original_pairs = {(r["query_sample_id"], r["reference_sample_id"]): r
                      for r in read_csv(AB / "training_logs" / f"B5_seed{seed}_match_scores.csv") if r["grade"] == grade}
    require(set(original_pairs) == set(itertools.product((s.sample_id for s in valid), (s.sample_id for s in train))),
            "Original validation pair coverage mismatch")
    for (q, t), row in original_pairs.items():
        require(original_predictions[q]["true_year"] == row["query_year"] and
                id_to_sample[t].year == row["reference_year"], "Archived match score labels mismatch")
    original_matrix = np.array([[float(original_pairs[q.sample_id, t.sample_id]["score"])
                                for t in train] for q in valid])
    require(np.isfinite(original_matrix).all(), "Non-finite archived scores")
    for i, sample in enumerate(valid):
        for y in YEARS:
            original_mean = np.asarray(original_matrix[i, [s.year == y for s in train]], dtype=np.float32).mean()
            require(abs(float(original_mean) - original_predictions[sample.sample_id][f"score_{y}"]) < 1e-7,
                    "Archived pair mean mismatch")
    difference = float(np.max(np.abs(replay_scores - original_matrix)))
    identical = sum(r["predicted_year"] == original_predictions[r["sample_id"]]["predicted_year"] for r in rows)
    archived_weight = AB / baseline_config["grade_models"][grade]["saved_model"]
    ref_path = archived_weight.with_name(f"{grade}.references.npy")
    require(np.array_equal(np.load(ref_path, allow_pickle=False), train_curves)
            and refs == baseline_config["grade_models"][grade]["references"], "Mismatched reference ordering")
    model.load_weights(str(archived_weight), skip_mismatch=False)
    combinations = list(itertools.combinations(range(len(train)), 2))
    scores = predict(model, train_curves, np.array(combinations))
    pair_rows = [dict(seed=seed, grade=grade, scope="training_reference_pairs", left_id=train[a].sample_id,
                      right_id=train[b].sample_id, left_year=train[a].year, right_year=train[b].year,
                      same_year=int(train[a].year == train[b].year), score=float(value))
                 for (a,b),value in zip(combinations, scores, strict=True)]
    pair_rows.extend(dict(seed=seed, grade=grade, scope="validation_to_reference", left_id=r["query_sample_id"],
                          right_id=r["reference_sample_id"], left_year=r["query_year"], right_year=r["reference_year"],
                          same_year=int(r["query_year"] == r["reference_year"]), score=float(r["score"]))
                     for r in original_pairs.values())
    model_path = folder / f"{grade}.weights.h5"
    verification = dict(seed=seed, grade=grade, same_predictions=identical,
                        max_abs_validation_pair_delta=difference,
                        max_abs_validation_class_mean_delta=max(abs(r[f"score_{y}"] -
                                original_predictions[r["sample_id"]][f"score_{y}"]) for r in rows for y in YEARS),
                        source_weights_sha256=hash_file(archived_weight), replay_model= model_path.relative_to(OUT).as_posix(),
                        replay_weights_sha256=hash_file(model_path), replay_reference_sha256=hash_file(folder/f"{grade}.references.npy"),
                        max_optimizer_steps=300)
    write_csv(folder, f"{grade}_loss.csv", losses)
    write_csv(folder, f"{grade}_replay_predictions.csv", rows)
    write_csv(folder, f"{grade}_checkpoint.csv", checkpoint)
    write_csv(folder, f"{grade}_pair_scores.csv", pair_rows)
    write_json(folder / f"{grade}_verification.json", verification)
    print(f"seed={seed} grade={grade} replay agreement={identical}/3 max pair delta={difference:.8g}", flush=True)


def main():
    import grouped_tea_age as original

    data, samples, reps, views = load_development()
    base = OUT / "deepmid_replays"
    base.mkdir(exist_ok=True)
    audit = OUT / "baseline_source_audit.json"
    verified_b = read_json(audit)
    write_json(base / "config.json", trace_config("C3_B5_loss_replay", data,
        [Path(__file__), OUT/"common.py", ROOT/"tea_age_dual.py", ROOT/"run_augmented_grouped.py",
         ROOT/"grouped_tea_age.py", ROOT/"DeepMID_TeaAge.py"],
        dict(uses_validation=True, seeds=list(SEEDS), steps=[300], source_B="B5",
             pair_perturbation=True, tensorflow=original.tf.__version__,
             visible_devices=[x.name for x in original.tf.config.get_visible_devices()],
             environment={k:os.environ.get(k, "") for k in ("TF_NUM_INTRAOP_THREADS",
                 "TF_NUM_INTEROP_THREADS", "TF_DETERMINISTIC_OPS", "TF_ENABLE_ONEDNN_OPTS")},
             audit_sha256=hash_file(audit))))
    require(verified_b, "B audit required")
    for seed in SEEDS:
        folder = base / f"seed{seed}"
        folder.mkdir(exist_ok=True)
        archived = (read_json(AB/"run_results"/f"B5_seed{seed}.json"),
                    read_json(AB/"model_configs"/f"B5_seed{seed}.json"))
        for grade in GRADES:
            if (folder/f"{grade}_verification.json").is_file():
                continue
            original.tf.keras.backend.clear_session()
            print(f"{now()} replay B5 seed={seed} grade={grade}", flush=True)
            replay(seed, grade, *as_groups(samples, grade), reps, views, archived, folder)


if __name__ == "__main__":
    main()
