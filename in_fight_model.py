"""Pose-based in-fight winner prediction, with bout-grouped chronological testing.

Each supervised example is a reviewed clip prefix. Metadata and final outcomes are
excluded from model inputs. All clips of a bout share an event-date split. Mirror
augmentation balances fighter ordering within training data, with equal total
weight per bout. It does not increase the count of independent fights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline

MODEL_VERSION = 4

MEASURES = [f"{side}_{measure}" for side in ("lead", "rear")
            for measure in ("wrist_speed", "ankle_speed", "elbow_angle", "knee_angle", "hand_head_distance")]
MEASURES += ["hip_speed", "torso_inclination"]
SUMMARIES = [f"{measure}_{summary}" for measure in MEASURES for summary in ("median", "p90")]
MODEL_FEATURES = [f"difference_{column}" for column in SUMMARIES]
CLIP_COLUMNS = ["video_id", "bout_id", "event_date", "fighter_a", "fighter_b", "winner",
                "cutoff_s", "playback_speed", "cutoff_verified", "timing_verified"]
OBSERVATION_COLUMNS = ["video_id", "frame", "time_s", "fighter", "stance", "segment_id", "track_id"] + MEASURES


def validate_clips(clips, *, require_winner=True):
    """Validate labels and reviewer-confirmed timing, without inferring identities."""
    missing = set(CLIP_COLUMNS) - set(clips.columns)
    if missing:
        raise ValueError(f"Clip labels are missing columns {sorted(missing)}")
    clips = clips[CLIP_COLUMNS].copy()
    for column in ["video_id", "bout_id", "fighter_a", "fighter_b"]:
        if clips[column].isna().any() or clips[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Every clip requires {column}.")
        clips[column] = clips[column].astype(str).str.strip()
    clips["winner"] = clips.winner.fillna("").astype(str).str.strip()
    if require_winner and clips.winner.eq("").any():
        raise ValueError("Every training clip needs its eventual winner label.")
    if clips.video_id.duplicated().any():
        raise ValueError("Each video_id needs exactly one clip-label row.")
    clips["event_date"] = pd.to_datetime(clips.event_date, errors="raise").dt.normalize()
    if clips.event_date.isna().any():
        raise ValueError("Every clip requires an event date.")
    for column in ["cutoff_s", "playback_speed"]:
        clips[column] = pd.to_numeric(clips[column], errors="raise")
        if not np.isfinite(clips[column]).all() or clips[column].le(0).any():
            raise ValueError(f"{column} must contain positive finite numbers.")
    for column in ["cutoff_verified", "timing_verified"]:
        # Accept CSV strings explicitly. The string 'False' must never become true.
        flags = clips[column].astype(str).str.strip().str.lower()
        if not flags.eq("true").all():
            raise ValueError("Review the pre-outcome cutoff and playback timing for every clip, then set both verification fields to True.")
        clips[column] = True
    if clips.fighter_a.eq(clips.fighter_b).any():
        raise ValueError("Fighter A and Fighter B must differ.")
    if not (clips.winner.eq("") | clips.winner.eq(clips.fighter_a) | clips.winner.eq(clips.fighter_b)).all():
        raise ValueError("The winner must match one of the two fighter names exactly.")
    # One natural bout key must map to one bout ID, even when fighter order reverses.
    clips["_pair"] = [tuple(sorted(pair)) for pair in zip(clips.fighter_a, clips.fighter_b)]
    if clips.groupby(["event_date", "_pair"]).bout_id.nunique().gt(1).any():
        raise ValueError("Clips of the same date/fighter pair must share one bout_id.")
    for _, group in clips.groupby("bout_id"):
        if group.event_date.nunique() != 1 or group._pair.nunique() != 1 or group.loc[group.winner.ne(""), "winner"].nunique() > 1:
            raise ValueError("A bout_id must have one event date, fighter pair, and winner.")
    return clips.drop(columns="_pair")


def build_examples(observations, clips, *, observation_seconds=5.0, min_samples=3):
    """Aggregate each fighter's last N real seconds before a verified clip cutoff.

    playback_speed is fight seconds per input-video second. Speeds from the pose
    extractor are divided by this value. cutoff_s remains input-video time. The
    cutoff must precede the outcome and edited/replayed footage requires review.
    """
    clips = validate_clips(clips, require_winner=False)
    missing = set(OBSERVATION_COLUMNS) - set(observations.columns)
    if missing:
        raise ValueError(f"Per-sample features are missing columns {sorted(missing)}")
    if not np.isfinite(observation_seconds) or observation_seconds <= 0 or min_samples < 2:
        raise ValueError("Use a positive observation duration and at least two samples per fighter.")
    observations = observations.copy().reset_index(drop=True)
    for column in ["time_s"] + MEASURES:
        observations[column] = pd.to_numeric(observations[column], errors="raise")
    if not np.isfinite(observations.time_s).all() or observations.time_s.lt(0).any():
        raise ValueError("Feature timestamps must be finite and nonnegative.")
    if np.isinf(observations[MEASURES].to_numpy(dtype=float)).any():
        raise ValueError("Feature values must be finite or missing.")
    examples = []
    for _, clip in clips.iterrows():
        data = observations.loc[observations.video_id.eq(clip.video_id)]
        if data.empty:
            raise ValueError(f"No feature observations for {clip.video_id}.")
        # A timestamp beyond the observations would silently use a much earlier state.
        if clip.cutoff_s > data.time_s.max() + 0.5:
            raise ValueError(f"{clip.video_id}: cutoff extends beyond the available observations.")
        lower = max(0, clip.cutoff_s - observation_seconds / clip.playback_speed)
        selected = data.loc[data.time_s.ge(lower) & data.time_s.lt(clip.cutoff_s)].copy()
        if selected.segment_id.isna().any() or selected.segment_id.astype(str).eq("unreviewed").any():
            raise ValueError(f"{clip.video_id}: assign reviewed fighter segments before training.")
        if selected.fighter.isna().any() or not selected.fighter.isin([clip.fighter_a, clip.fighter_b]).all():
            raise ValueError(f"{clip.video_id}: reviewed features must contain only the two named fighters.")
        if selected.track_id.isna().any() or selected.duplicated(["frame", "fighter"]).any():
            raise ValueError(f"{clip.video_id}: ambiguous track assignments for a fighter/frame.")
        # Annotations can split inside a shot. Reset speeds at the selected prefix
        # and at every segment/track boundary so no derivative reaches outside it.
        first_indices = selected.sort_values("time_s").groupby(["fighter", "segment_id", "track_id"]).head(1).index
        speed_columns = [column for column in MEASURES if column.endswith("_speed")]
        selected.loc[first_indices, speed_columns] = np.nan
        selected.loc[:, speed_columns] = selected[speed_columns] / clip.playback_speed
        summaries = {}
        counts = {}
        for fighter in [clip.fighter_a, clip.fighter_b]:
            fighter_data = selected.loc[selected.fighter.eq(fighter)]
            counts[fighter] = len(fighter_data)
            if len(fighter_data) < min_samples:
                raise ValueError(f"{clip.video_id}: {fighter} needs at least {min_samples} reviewed samples before the cutoff.")
            if not fighter_data[MEASURES].notna().any().any():
                raise ValueError(f"{clip.video_id}: {fighter} has no usable measurements before the cutoff.")
            summaries[fighter] = {
                f"{column}_{statistic}": fighter_data[column].dropna().quantile(quantile)
                for column in MEASURES for statistic, quantile in [("median", .5), ("p90", .9)]
            }
        row = clip.to_dict()
        row.update(target=int(clip.winner == clip.fighter_a) if clip.winner else np.nan, observation_seconds=observation_seconds,
                   window_start_s=lower, samples_a=counts[clip.fighter_a], samples_b=counts[clip.fighter_b])
        row.update({f"difference_{column}": summaries[clip.fighter_a][column] - summaries[clip.fighter_b][column]
                    for column in SUMMARIES})
        examples.append(row)
    return pd.DataFrame(examples)



def join_historical_features(examples, fighter_table, base_features, clean_name):
    """Join the group's existing lagged CSV features by date and fighter pair.

    The fighter table is load_artifacts()['fighter'] from modeling.py. Its
    *_difference fields already describe this fighter minus the opponent using
    information preceding the bout. Same-bout totals never enter the model matrix.
    """
    differences = [f"{feature}_difference" for feature in base_features]
    required = {"event_date", "fighter", "opponent", "won_fight", *differences}
    if not required.issubset(fighter_table.columns):
        raise ValueError(f"Historical fighter table lacks {sorted(required - set(fighter_table.columns))}")
    table = fighter_table.copy()
    table["_date"] = pd.to_datetime(table.event_date).dt.normalize()
    table["_fighter"] = table.fighter.map(clean_name)
    table["_opponent"] = table.opponent.map(clean_name)
    output = examples.copy().reset_index(drop=True)
    for index, row in output.iterrows():
        matches = table.loc[
            table._date.eq(pd.Timestamp(row.event_date).normalize())
            & table._fighter.eq(clean_name(row.fighter_a))
            & table._opponent.eq(clean_name(row.fighter_b))
        ]
        if len(matches) != 1:
            raise ValueError(f"{row.video_id}: expected one historical CSV match by date and both fighters, found {len(matches)}.")
        match = matches.iloc[0]
        if match.won_fight not in (0, 1):
            raise ValueError(f"{row.video_id}: historical row has no binary W/L result.")
        csv_winner = row.fighter_a if match.won_fight == 1 else row.fighter_b
        if row.winner and row.winner != csv_winner:
            raise ValueError(f"{row.video_id}: reviewed winner disagrees with the CSV result ({csv_winner}).")
        output.loc[index, "csv_winner"] = csv_winner
        output.loc[index, "csv_match"] = "Matched date and fighter pair"
        for column in differences:
            value = pd.to_numeric(match[column], errors="raise")
            if pd.notna(value) and not np.isfinite(value):
                raise ValueError(f"{row.video_id}: {column} must be finite or missing.")
            output.loc[index, f"historical_{column}"] = value
    return output


def predict_examples(artifact, examples):
    """Return order-symmetric winner probabilities using the held-out model fits."""
    if not examples.observation_seconds.eq(artifact["observation_seconds"]).all():
        raise ValueError("Use the observation duration used during training.")
    output = examples[["video_id", "bout_id", "fighter_a", "fighter_b", "cutoff_s"]].copy()
    for name, model in artifact["models"].items():
        columns = artifact.get("model_feature_columns", {}).get(name, artifact["feature_columns"])
        if not set(columns).issubset(examples.columns):
            raise ValueError("Prediction examples lack features used during training.")
        if not examples[columns].notna().any(axis=1).all():
            raise ValueError(f"An example has no observed values for inputs used by {name}.")
        forward = model.predict_proba(examples[columns])[:, 1]
        reverse = model.predict_proba(-examples[columns])[:, 1]
        output[name] = (forward + 1 - reverse) / 2
    return output


def train_in_fight_models(examples, *, test_fraction=.25, pipeline_factory=None):
    """Compare pose, historical, and combined inputs on identical held-out bouts.

    When historical columns are absent, only pose models are fitted. An optional
    factory reuses modeling.py pipelines; its min_samples_leaf is set to one for
    this five-clip demonstration. All other group pipeline settings are retained.

    The returned estimators stay fitted on the training dates only. Evaluation
    averages clip probabilities within each held-out bout after reconciling fighter
    ordering, and gives each bout one vote. No full-data refit occurs here.
    """
    if examples.empty:
        raise ValueError("Add reviewed clips before training.")
    validate_clips(examples)
    if examples.observation_seconds.nunique() != 1:
        raise ValueError("Use one observation duration for this experiment.")
    if examples.video_id.duplicated().any() or not set(MODEL_FEATURES).issubset(examples.columns):
        raise ValueError("Training requires one built example per video and all model feature columns.")
    expected_target = examples.winner.eq(examples.fighter_a).astype(int)
    if not examples.target.eq(expected_target).all():
        raise ValueError("Targets disagree with the recorded winner.")
    if not 0 < test_fraction < 1:
        raise ValueError("Test fraction must lie between zero and one.")
    examples = examples.copy()
    examples["event_date"] = pd.to_datetime(examples.event_date).dt.normalize()
    dates = sorted(examples.event_date.unique())
    if len(dates) < 2:
        raise ValueError("Chronological evaluation needs reviewed bouts from at least two event dates.")
    boundary = max(1, min(len(dates) - 1, int(len(dates) * (1 - test_fraction))))
    cutoff = pd.Timestamp(dates[boundary])
    train = examples.loc[examples.event_date.lt(cutoff)].copy()
    test = examples.loc[examples.event_date.ge(cutoff)].copy()
    historical_columns = [column for column in examples if column.startswith("historical_") and column.endswith("_difference")]
    feature_sets = {"Pose": MODEL_FEATURES}
    if historical_columns:
        feature_sets = {"Historical": historical_columns, "Pose": MODEL_FEATURES,
                        "Historical + pose": historical_columns + MODEL_FEATURES}
    targets = pd.concat([train.target, 1 - train.target], ignore_index=True)
    bout_counts = train.groupby("bout_id").video_id.transform("size")
    weights = np.tile(1 / (2 * bout_counts.to_numpy()), 2)
    models, feature_columns, model_sources, importance = {}, {}, {}, []
    for source, requested_columns in feature_sets.items():
        columns = [column for column in requested_columns if train[column].notna().any()]
        if not columns:
            raise ValueError(f"Training bouts have no usable {source.lower()} features.")
        inputs = pd.concat([train[columns], -train[columns]], ignore_index=True)
        for estimator_name, kind in [("Random forest", "forest"), ("Gradient boosting", "tree")]:
            if pipeline_factory is None:
                estimator = (RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=1,
                                                     random_state=42, n_jobs=-1) if kind == "forest" else
                             GradientBoostingClassifier(n_estimators=100, learning_rate=.05,
                                                        max_depth=2, random_state=42))
                model = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("model", estimator)])
            else:
                model = pipeline_factory(columns, kind)
                model.set_params(model__min_samples_leaf=1)
            name = estimator_name if len(feature_sets) == 1 else f"{source} / {estimator_name}"
            model.fit(inputs, targets, model__sample_weight=weights)
            models[name] = model
            feature_columns[name] = columns
            model_sources[name] = source
            transformed_names = model[:-1].get_feature_names_out(columns)
            importance.extend({"Model": name, "Feature": feature, "Training importance": value}
                              for feature, value in zip(transformed_names, model.named_steps["model"].feature_importances_))
    all_columns = list(dict.fromkeys(column for columns in feature_columns.values() for column in columns))
    artifact = {"models": models, "feature_importance": pd.DataFrame(importance), "feature_columns": all_columns,
                "model_feature_columns": feature_columns, "model_sources": model_sources, "cutoff": cutoff,
                "pipeline_origin": "Group modeling.py factory" if pipeline_factory is not None else "Standalone in-fight pipeline",
                "train_bouts": sorted(train.bout_id.unique()), "test_bouts": sorted(test.bout_id.unique()),
                "observation_seconds": float(examples.observation_seconds.iloc[0])}
    clip_predictions = predict_examples(artifact, test)
    clip_predictions["winner"] = test.winner.to_numpy()
    records = []
    for bout_id, group in clip_predictions.groupby("bout_id", sort=False):
        first = group.iloc[0]
        row = {"bout_id": bout_id, "fighter_a": first.fighter_a, "fighter_b": first.fighter_b,
               "winner": first.winner, "target": int(first.winner == first.fighter_a), "clips": len(group)}
        for name in models:
            probabilities = np.where(group.fighter_a.eq(first.fighter_a), group[name], 1 - group[name])
            row[name] = probabilities.mean()
        records.append(row)
    predictions = pd.DataFrame(records)
    scores = []
    # Fighter-order symmetry gives a 0.5 prior for an otherwise unspecified fighter A.
    for name in ["0.5 baseline", *models]:
        probability = np.full(len(predictions), .5) if name == "0.5 baseline" else predictions[name].to_numpy()
        target = predictions.target.to_numpy()
        scores.append({"Model": name, "Inputs": model_sources.get(name, "Equal probability"), "Test bouts": len(predictions),
                       "Accuracy": accuracy_score(target, probability > .5),
                       "Brier score": brier_score_loss(target, probability),
                       "Log loss": log_loss(target, probability, labels=[0, 1]),
                       "ROC AUC": roc_auc_score(target, probability) if len(np.unique(target)) == 2 else np.nan})
    artifact.update(scores=pd.DataFrame(scores), predictions=predictions, clip_predictions=clip_predictions,
                    train_examples=train, test_examples=test)
    return artifact
