"""Streamlit workflow for reviewing video observations and fitting in-fight models."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO, StringIO
import json
from uuid import uuid4
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from in_fight_model import build_examples, predict_examples, train_in_fight_models, join_historical_features, MODEL_VERSION
from video_analysis import analyze_fight_video, compute_pose_features


def _saved_segments(entries):
    """Retain original assignments, including reviews made before segment export."""
    parts = []
    for video_id, entry in entries.items():
        if "segments" in entry:
            parts.append(entry["segments"])
            continue
        features = entry["features"]
        columns = ["video_id", "segment_id", "track_id", "fighter", "stance"]
        if features.empty or not set(columns).issubset(features.columns):
            continue
        derived = features.groupby(columns, as_index=False).agg(start_s=("time_s", "min"), end_s=("time_s", "max"))
        # Include the last observed sample while keeping the interval half-open.
        derived["end_s"] += 0.000001
        parts.append(derived.drop(columns="segment_id"))
    columns = ["video_id", "track_id", "start_s", "end_s", "fighter", "stance"]
    return pd.concat(parts, ignore_index=True)[columns] if parts else pd.DataFrame(columns=columns)


def _dataset_archive(features, clips, entries=None, settings=None):
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("data/in_fight/features.csv", features.to_csv(index=False))
        archive.writestr("data/in_fight/clips.csv", clips.to_csv(index=False))
        if entries is not None:
            archive.writestr("data/in_fight/segments.csv", _saved_segments(entries).to_csv(index=False))
        if settings is not None:
            archive.writestr("data/in_fight/settings.json", json.dumps(settings, indent=2))
    return buffer.getvalue()


def _clean_review_rows(review, track_ids):
    """Ignore unused editor rows and give actionable errors for incomplete rows."""
    review = review.copy()
    required = ["track_id", "start_s", "end_s", "fighter", "stance"]
    if not set(required).issubset(review.columns):
        raise ValueError("The assignment table needs track_id, start_s, end_s, fighter, and stance.")
    review = review.replace(r"^\s*$", np.nan, regex=True)
    empty_row = review[["track_id", "start_s", "end_s", "fighter"]].isna().all(axis=1)
    empty_row &= review.stance.isna() | review.stance.eq("unknown")
    review = review.loc[~empty_row].copy()
    if review.empty:
        raise ValueError("Add fighter assignment rows and select their track IDs from the overlay.")
    for index, row in review.iterrows():
        label = f"Assignment row {index + 1}"
        if pd.isna(row.track_id):
            raise ValueError(f"{label}: select a track ID from the dropdown.")
        if row.track_id not in track_ids:
            raise ValueError(f"{label}: choose a track ID detected in this clip.")
        if pd.isna(row.fighter):
            raise ValueError(f"{label}: select the fighter belonging to this track.")
        if pd.isna(row.start_s) or pd.isna(row.end_s):
            raise ValueError(f"{label}: enter start and end times in input-video seconds.")
    review["stance"] = review.stance.fillna("unknown")
    return review.reset_index(drop=True)


def _choose_analysis(cases, root):
    analyses = st.session_state.setdefault("in_fight_analyses", {})
    previous = st.session_state.get("pose")
    if previous is not None and "poses" in previous:
        analyses.setdefault(previous["video_id"], previous)
    choices = {label: Path(case["video_path"]).stem for label, case in cases.items()}
    known_ids = set(choices.values())
    choices.update({f"Analyzed upload — {video_id}": video_id for video_id in analyses if video_id not in known_ids})
    choices["Upload another clip"] = None
    labels = list(choices)
    previous_id = previous.get("video_id") if previous is not None else None
    default = next((index for index, label in enumerate(labels) if choices[label] == previous_id), 0)
    selected = st.selectbox("Clip to analyze and review", labels, index=default, key="in_fight_source")
    video_id = choices[selected]
    source_path, upload = None, None
    if video_id is None:
        upload = st.file_uploader("Upload a fight clip", type=["mp4", "mov", "avi", "mkv"], key="in_fight_video_upload")
        if upload is None:
            st.info("Choose one of the five featured clips above, or upload a clip here.")
            return None
        video_id = Path(upload.name).stem
    elif selected in cases:
        source_path = Path(root) / cases[selected]["video_path"]
    result = analyses.get(video_id)
    upload_digest = sha256(upload.getvalue()).hexdigest() if upload is not None else None
    if upload is not None and result is not None and result.get("source_sha256") != upload_digest:
        result = None
    with st.expander("Pose extraction settings", expanded=result is None):
        left, right = st.columns(2)
        start = left.number_input("Start at input-video second", min_value=0.0, value=0.0, key="in_fight_extract_start")
        duration = right.select_slider("Maximum seconds to process", options=[5, 10, 15, 30, 60, 120], value=15, key="in_fight_extract_duration")
        sample = left.select_slider("Saved pose samples per second", options=[5, 10, 15, 30], value=15, key="in_fight_extract_fps")
        confidence = right.select_slider("Person detection confidence", options=[.3, .4, .5, .6], value=.5, key="in_fight_extract_confidence")
    readable = upload is not None or (source_path is not None and source_path.exists())
    if st.button("Analyze selected clip" if result is None else "Reanalyze selected clip", disabled=not readable):
        try:
            video_bytes = upload.getvalue() if upload is not None else source_path.read_bytes()
            suffix = Path(upload.name).suffix if upload is not None else source_path.suffix
            with st.spinner("Extracting poses for the selected clip..."):
                result = analyze_fight_video(video_bytes, suffix, sample, duration, confidence,
                                             start_seconds=start, video_id=video_id)
            result["review_revision"] = uuid4().hex
            result["source_sha256"] = upload_digest
            analyses[video_id] = result
            st.session_state["pose"] = result
        except Exception as error:
            st.error(f"Clip analysis failed: {error}")
    if result is None and source_path is not None and source_path.exists():
        with st.expander("Preview original clip", expanded=False):
            preview, _ = st.columns([2, 1])
            preview.video(str(source_path))
    if result is None:
        if source_path is not None and not source_path.exists():
            st.info(f"Add the clip at {source_path.relative_to(root)} or use the upload option.")
        else:
            st.info("Analyze the selected clip to show its overlay and fighter assignment table.")
    return result


def _review_current_clip(cases, result=None):
    result = result if result is not None else st.session_state.get("pose")
    if result is None or "poses" not in result:
        return
    if result["poses"].empty:
        st.info("This clip has no detected poses to review.")
        return
    video_id = result["video_id"]
    st.write(f"Reviewing {video_id}")
    overlay, tracks = st.columns([3, 2])
    overlay.video(result["video"], format="video/mp4")
    tracks.dataframe(result["subjects"], height=240, hide_index=True, use_container_width=True)
    case = next((value for value in cases.values() if Path(value["video_path"]).stem == video_id), {})
    saved = st.session_state["in_fight_clips"].get(video_id, {})
    drafts = st.session_state.setdefault("in_fight_drafts", {})
    draft = drafts.get(video_id, {})
    metadata = draft.get("metadata", saved["labels"].iloc[0].to_dict() if "labels" in saved else {})
    start = float(result["start_seconds"])
    end = start + float(result["duration"])
    initial = draft.get("segments")
    if initial is None and saved:
        initial = _saved_segments({video_id: saved}).drop(columns="video_id")
    if initial is None:
        initial = pd.DataFrame({"track_id": pd.Series(dtype=float), "start_s": pd.Series(dtype=float),
                                "end_s": pd.Series(dtype=float), "fighter": pd.Series(dtype=str), "stance": pd.Series(dtype=str)})
    track_ids = sorted(result["poses"].track_id.dropna().astype(int).unique().tolist())
    revision = result.setdefault("review_revision", uuid4().hex)
    with st.form(f"review_{video_id}_{revision}"):
        left, right = st.columns(2)
        a = left.text_input("Fighter A", value=metadata.get("fighter_a", case.get("fighter_a", "")))
        b = right.text_input("Fighter B", value=metadata.get("fighter_b", case.get("fighter_b", "")))
        event_date = left.date_input("Bout date", value=pd.Timestamp(metadata.get("event_date", case.get("event_date", pd.Timestamp.today().date()))).date())
        winner = right.text_input("Eventual winner, or leave blank for an ongoing bout", value=metadata.get("winner", case.get("ground_truth", {}).get("Winner", "")))
        default_cutoff = min(end, max(start, float(metadata.get("cutoff_s", start + (end - start) / 2))))
        cutoff = left.number_input("Predict using footage strictly before input-video second", min_value=start,
                                   max_value=end, value=default_cutoff, format="%.3f")
        speed = right.number_input("Fight seconds per input-video second", min_value=.01, value=float(metadata.get("playback_speed", 1.0)), step=.1,
                                   help="Use 1 for original-speed footage or 2 for footage sped up 2x. Check a continuous section against the broadcast clock.")
        st.write(f"Add a row for each verified fighter/track interval. Available source times run from {start:.3f} to {end:.3f} seconds. Use a new row after each cut, identity error, or stance change.")
        review = st.data_editor(initial, num_rows="dynamic", hide_index=True, use_container_width=True,
            key=f"assignments_{video_id}_{revision}", column_config={
                "track_id": st.column_config.SelectboxColumn("Track ID", options=track_ids, required=True),
                "fighter": (st.column_config.SelectboxColumn("Fighter", options=list(dict.fromkeys([a.strip(), b.strip()])), required=True) if a.strip() and b.strip() else st.column_config.TextColumn("Fighter", required=True)),
                "start_s": st.column_config.NumberColumn("Start (s)", min_value=start, max_value=end, required=True),
                "end_s": st.column_config.NumberColumn("End (s)", min_value=start, max_value=end, required=True),
                "stance": st.column_config.SelectboxColumn("Stance", options=["orthodox", "southpaw", "unknown"]),
            })
        verified = st.checkbox("I verified fighter assignments, playback timing, and that the cutoff precedes the fight outcome.")
        submitted = st.form_submit_button("Add reviewed clip to in-fight dataset")
        save_draft = st.form_submit_button("Save review draft")
    if submitted or save_draft:
        bout_id = f"{event_date.isoformat()}__{'__'.join(sorted([a.strip(), b.strip()]))}"
        metadata = dict(video_id=video_id, bout_id=bout_id, event_date=str(event_date), fighter_a=a.strip(),
                        fighter_b=b.strip(), winner=winner.strip(), cutoff_s=cutoff, playback_speed=speed,
                        cutoff_verified=bool(verified), timing_verified=bool(verified))
        drafts[video_id] = {"metadata": metadata, "segments": review.copy()}
        if save_draft:
            st.success("Draft saved. You can switch clips and return to it.")
            return
        if not verified:
            st.error("Review the identities, timing, and cutoff before adding this clip.")
            return
        try:
            segments = _clean_review_rows(review, track_ids)
            segments["video_id"] = video_id
            labels = pd.DataFrame([metadata])
            features = compute_pose_features(result["poses"], segments, max_gap_s=1.5 / result["sample_fps"])
            build_examples(features, labels)
        except (ValueError, TypeError, KeyError) as error:
            st.error(f"Review could not be added: {error}")
            return
        st.session_state["in_fight_clips"][video_id] = {"features": features, "labels": labels, "segments": segments}
        drafts[video_id]["segments"] = segments.drop(columns="video_id")
        st.success(f"{video_id} added. Choose the next clip using the selector above. Previously added clips stay in the dataset.")


@st.cache_resource(show_spinner=False)
def _fit_prepared_dataset(examples_csv, test_fraction, model_version):
    # model_version is part of the cache key when the workflow changes.
    from modeling import _make_pipeline
    examples = pd.read_csv(StringIO(examples_csv))
    return train_in_fight_models(examples, test_fraction=test_fraction,
                                pipeline_factory=lambda columns, kind: _make_pipeline(columns, [], kind))



def _restore_reviewed_data(features, labels, segments=None):
    """Validate a prepared bundle before changing the current reviewed dataset."""
    build_examples(features, labels)
    restored = {}
    for video_id, group in labels.groupby("video_id"):
        entry = {"features": features.loc[features.video_id.eq(video_id)].copy(), "labels": group.copy()}
        if segments is not None:
            required = {"video_id", "track_id", "start_s", "end_s", "fighter", "stance"}
            if not required.issubset(segments.columns):
                raise ValueError("Saved segments need video_id, track_id, start_s, end_s, fighter, and stance.")
            selected = segments.loc[segments.video_id.eq(video_id)].copy()
            if not selected.empty:
                entry["segments"] = selected
        restored[video_id] = entry
    st.session_state["in_fight_clips"].update(restored)


def render_in_fight_page(cases, root, historical_loader=None):
    st.title("In-fight winner prediction")
    st.write("Five-clip demonstration of eventual-winner prediction from reviewed movement observed during a fight. Compare pose, historical CSV features, and both together using Random Forest and gradient boosting.")
    st.caption("This experiment reuses the model definitions and pre-bout feature calculations from modeling.py, then fits dedicated in-fight estimators. The matchup predictor remains available for its historical-statistics predictions.")
    from modeling import BASE_FEATURES, clean_name, load_artifacts
    st.subheader("Five-clip study plan")
    plan = [{"Video": Path(case["video_path"]).stem, "Date": case["event_date"], "Fighter A": case["fighter_a"], "Fighter B": case["fighter_b"]} for case in cases.values()]
    st.table(pd.DataFrame(plan).style.hide(axis="index"))
    st.caption("The default chronological split trains on Kasanganay–Buckley and Adesanya–Pereira, then predicts the three Maddalena–Holland clips. The three test clips share one bout and contribute one bout-level score.")
    settings = st.session_state.setdefault("in_fight_settings", {"observation_seconds": 5, "test_fraction": .25, "join_history": True})
    if "in_fight_clips" not in st.session_state:
        st.session_state["in_fight_clips"] = {}
        directory = Path(root) / "data/in_fight"
        if (directory / "features.csv").exists() and (directory / "clips.csv").exists():
            try:
                features = pd.read_csv(directory / "features.csv")
                labels = pd.read_csv(directory / "clips.csv")
                segments = pd.read_csv(directory / "segments.csv") if (directory / "segments.csv").exists() else None
                _restore_reviewed_data(features, labels, segments)
                if (directory / "settings.json").exists():
                    saved_settings = json.loads((directory / "settings.json").read_text())
                    if isinstance(saved_settings, dict):
                        settings.update(saved_settings)
            except (ValueError, KeyError, TypeError) as error:
                st.error(f"Saved in-fight dataset could not be loaded: {error}")
    known_ids = {Path(case["video_path"]).stem for case in cases.values()}
    prepared = bool(known_ids) and known_ids.issubset(st.session_state["in_fight_clips"])
    presentation = st.checkbox("Presentation mode — load prepared data and run predictions automatically", value=prepared, key="in_fight_presentation")
    if not presentation:
        with st.expander("Load a previously exported reviewed dataset"):
            archive_file = st.file_uploader("Reviewed dataset ZIP", type=["zip"], key="in_fight_archive")
            if st.button("Load reviewed dataset", disabled=archive_file is None):
                try:
                    with ZipFile(BytesIO(archive_file.getvalue())) as archive:
                        features = pd.read_csv(archive.open("data/in_fight/features.csv"))
                        labels = pd.read_csv(archive.open("data/in_fight/clips.csv"))
                        segments = pd.read_csv(archive.open("data/in_fight/segments.csv")) if "data/in_fight/segments.csv" in archive.namelist() else None
                        loaded_settings = json.loads(archive.read("data/in_fight/settings.json")) if "data/in_fight/settings.json" in archive.namelist() else {}
                    _restore_reviewed_data(features, labels, segments)
                    if isinstance(loaded_settings, dict):
                        settings.update(loaded_settings)
                    st.success("Dataset loaded, including saved assignments where available.")
                except Exception as error:
                    st.error(f"Dataset could not be loaded: {error}")
        with st.expander("Model settings"):
            join_history = st.checkbox("Join pre-fight statistics from the project CSVs", value=bool(settings.get("join_history", True)))
            observation_seconds = st.select_slider("Real fight seconds of movement before each cutoff", options=[1, 2, 3, 5, 10], value=settings.get("observation_seconds", 5))
            test_fraction = st.select_slider("Fraction of event dates reserved for testing", options=[.2, .25, .33, .5], value=settings.get("test_fraction", .25))
            settings.update(observation_seconds=observation_seconds, test_fraction=test_fraction, join_history=join_history)
        review_tab, training_tab, prediction_tab = st.tabs(["Review and dataset", "Train and evaluate", "Predictions"])
    else:
        observation_seconds = settings.get("observation_seconds", 5)
        test_fraction = settings.get("test_fraction", .25)
        join_history = bool(settings.get("join_history", True))
        prediction_tab, training_tab, review_tab = st.tabs(["Predictions", "Model details", "Saved dataset"])
    with review_tab:
        if not presentation:
            result = _choose_analysis(cases, root)
            if result is not None:
                _review_current_clip(cases, result)
            st.caption("Choose the next clip above to continue. Analyzed clips and submitted reviews remain available in this session. Save a draft before switching away from an unfinished review.")
        else:
            st.write("The prepared dataset supplies fighter assignments and pre-cutoff features for the predictions. Its saved assignments are shown below.")
    entries = st.session_state["in_fight_clips"]
    if not entries:
        if presentation:
            prediction_tab.info("Prepare the clips once, export the reviewed dataset, and put its data/in_fight files in the project to enable automatic presentation predictions.")
        return
    features = pd.concat([value["features"] for value in entries.values()], ignore_index=True)
    clips = pd.concat([value["labels"] for value in entries.values()], ignore_index=True)
    with review_tab:
        st.subheader("Reviewed clips")
        st.dataframe(clips, hide_index=True, use_container_width=True)
        st.download_button("Download reviewed dataset", _dataset_archive(features, clips, entries, settings), "in_fight_dataset.zip", "application/zip")
        st.caption("For presentation, export this dataset and put its data/in_fight directory in the project. On startup the saved fighter assignments, features, labels, and settings are loaded automatically. When all five featured clips are present, Presentation mode is selected by default.")
        st.dataframe(_saved_segments(entries), hide_index=True, use_container_width=True)
        if not presentation:
            remove_id = st.selectbox("Remove a reviewed clip", list(entries))
            if st.button("Remove selected clip"):
                del entries[remove_id]
                st.rerun()
    with training_tab:
        try:
            examples = build_examples(features, clips, observation_seconds=observation_seconds)
            if join_history:
                with st.spinner("Matching the clips to the existing pre-fight feature table..."):
                    historical = (historical_loader or load_artifacts)()
                    examples = join_historical_features(examples, historical["fighter"], BASE_FEATURES, clean_name)
        except (ValueError, TypeError, KeyError, FileNotFoundError) as error:
            st.error(f"Dataset needs attention: {error}")
            return
        labeled = examples.loc[examples.target.notna()].copy()
        labeled["target"] = labeled.target.astype(int)
        count_a, count_b, count_c = st.columns(3)
        count_a.metric("Reviewed clips", len(examples))
        count_b.metric("Labeled bouts", labeled.bout_id.nunique())
        count_c.metric("Event dates", labeled.event_date.nunique())
        st.write("Each training example compares the two fighters over the chosen pre-cutoff interval. Inputs are Fighter A minus Fighter B for median and upper-percentile lead/rear limb movement, joint angles, hand position, hip movement, and torso inclination.")
        st.caption("The eventual winner supplies the training label. Names, outcomes, track IDs, dates, cutoffs, and quality fields are excluded from the feature matrix. Historical statistics are matched by date and both fighters using modeling.py calculations from merged_stats_n_scorecards.csv and fighters_raw.csv.")
        if join_history:
            st.write("The historical inputs include differences in prior win rate, striking, takedowns, experience, age, reach, and the other BASE_FEATURES fields. These describe information before the bout. The video inputs describe movement before the reviewed in-fight cutoff.")
            st.dataframe(examples[["video_id", "fighter_a", "fighter_b", "event_date", "csv_match", "csv_winner"]], hide_index=True, use_container_width=True)
        st.dataframe(examples, hide_index=True, use_container_width=True)
        st.download_button("Download training examples", examples.to_csv(index=False), "in_fight_examples.csv", "text/csv")
        fingerprint = sha256((labeled.to_csv(index=False) + str(test_fraction) + str(MODEL_VERSION)).encode()).hexdigest()
        fit = st.session_state.get("in_fight_fit")
        stale = fit is None or fit["fingerprint"] != fingerprint
        train_clicked = st.button("Train Random Forest and gradient boosting", type="primary") if not presentation else False
        if train_clicked or (presentation and stale):
            try:
                with st.spinner("Preparing in-fight model predictions..."):
                    artifact = _fit_prepared_dataset(labeled.to_csv(index=False), test_fraction, MODEL_VERSION)
                    st.session_state["in_fight_fit"] = {"fingerprint": fingerprint, "artifact": artifact}
            except (ValueError, TypeError, KeyError) as error:
                st.error(str(error))
        fit = st.session_state.get("in_fight_fit")
        if fit is None:
            st.info("Add labeled bouts from at least two event dates, then train to generate model results.")
            prediction_tab.info("Train the models to display in-fight predictions here.")
            return
        if fit["fingerprint"] != fingerprint:
            st.info("The labeled dataset or experiment settings changed. Train again to update the results.")
            prediction_tab.info("Retrain on the updated labeled dataset to display predictions.")
            return
        artifact = fit["artifact"]
        st.write(f"Training uses {len(artifact['train_bouts'])} bouts before {artifact['cutoff']:%Y-%m-%d}. Testing uses {len(artifact['test_bouts'])} later bouts. Every clip from a bout stays in that bout's split.")
        st.info("Five-clip feasibility study. Interpret the scores using the train/test bout counts above. Mirroring fighter order balances its presentation during training and keeps the same total weight per bout. Each model uses min_samples_leaf=1 so it can learn from this small demonstration; the remaining model and preprocessing settings come from modeling.py.")
        st.dataframe(artifact["scores"], hide_index=True, use_container_width=True)
        st.caption("Accuracy is the fraction of held-out bouts classified correctly. Brier score and log loss assess probability error, with lower values better. ROC AUC is shown only when the held-out labels contain both classes. The 0.5 baseline gives equal win probability to both fighters.")
        with st.expander("Which measurements did the models use?"):
            st.write("Every input is Fighter A minus Fighter B. Pose models use pre-cutoff movement summaries, historical models use the matched pre-fight CSV differences, and combined models use both. A positive lead_wrist_speed_median difference means Fighter A had higher median lead-hand movement. Unknown stance leaves lead/rear measurements missing.")
            st.dataframe(artifact["feature_importance"].sort_values(["Model", "Training importance"], ascending=[True, False]), hide_index=True, use_container_width=True)
            st.caption("Training importance measures how much each feature contributed to tree splits. Missing-indicator features describe missing observations. These values do not establish causation or explain the direction of an individual prediction, and correlated features can share importance.")
        st.write("Missing features are imputed using training data. Columns entirely absent during training are excluded. The fitted estimators stay trained on the earlier bouts for the predictions shown here.")
        buffer = BytesIO()
        joblib.dump(artifact, buffer)
        st.download_button("Download trained in-fight models", buffer.getvalue(), "in_fight_models.joblib", "application/octet-stream")
    with prediction_tab:
        st.subheader("Held-out bout predictions")
        st.write("Probabilities below use pose measurements from before each reviewed cutoff. Multiple clips from one test bout are averaged for the bout-level score.")
        model_columns=[name for name in artifact["models"] if name in artifact["predictions"].columns]
        bout_facts=artifact["predictions"][[column for column in ["fighter_a","fighter_b","winner","clips"] if column in artifact["predictions"].columns]].rename(columns={"fighter_a":"Fighter A","fighter_b":"Fighter B","winner":"Actual winner","clips":"Clips"})
        st.table(bout_facts.style.hide(axis="index"))
        bout_probabilities=artifact["predictions"].melt(id_vars=[column for column in ["fighter_a","fighter_b"] if column in artifact["predictions"].columns], value_vars=model_columns, var_name="Model", value_name="P(Fighter A wins)")
        bout_probabilities["Matchup"]=bout_probabilities["fighter_a"]+" vs. "+bout_probabilities["fighter_b"]
        bout_probabilities["P(Fighter A wins)"]=bout_probabilities["P(Fighter A wins)"].map(lambda value:f"{value:.1%}")
        st.table(bout_probabilities[["Matchup","Model","P(Fighter A wins)"]].style.hide(axis="index"))
        st.subheader("Predictions on each new test clip")
        clip_probabilities=artifact["clip_predictions"].melt(id_vars=[column for column in ["video_id","cutoff_s"] if column in artifact["clip_predictions"].columns], value_vars=model_columns, var_name="Model", value_name="P(Fighter A wins)")
        clip_probabilities=clip_probabilities.rename(columns={"video_id":"Clip","cutoff_s":"Cutoff (s)"})
        clip_probabilities["P(Fighter A wins)"]=clip_probabilities["P(Fighter A wins)"].map(lambda value:f"{value:.1%}")
        st.table(clip_probabilities.style.hide(axis="index"))
        st.download_button("Download held-out predictions", artifact["clip_predictions"].to_csv(index=False), "in_fight_test_predictions.csv", "text/csv")
        st.subheader("Inspect a reviewed clip")
        video_id = st.selectbox("Prediction clip", examples.video_id.tolist())
        example = examples.loc[examples.video_id.eq(video_id)]
        row = example.iloc[0]
        try:
            prediction = predict_examples(artifact, example).iloc[0]
        except ValueError as error:
            st.error(str(error))
            return
        if row.bout_id in artifact["train_bouts"]:
            st.info("This bout was used in training. This prediction is a training-data illustration.")
        else:
            st.info("This bout was excluded from training.")
        st.write(f"{row.fighter_a} vs. {row.fighter_b}, using observations before input-video second {row.cutoff_s:.3f}.")
        estimator = st.radio("In-fight prediction model", ["Random forest", "Gradient boosting"], horizontal=True)
        selected_models = [name for name in artifact["models"] if name.endswith(estimator)]
        panels = st.columns(len(selected_models))
        for panel, name in zip(panels, selected_models):
            probability = prediction[name]
            panel.caption(artifact["model_sources"][name])
            panel.metric(f"{row.fighter_a} win probability", f"{probability:.1%}")
            panel.metric(f"{row.fighter_b} win probability", f"{1 - probability:.1%}")
        st.caption("Compare the Pose and Historical + pose estimates to see predictions that use the new in-fight movement. Historical-only estimates use the same CSV-derived feature set for every clip of a bout; video-derived inputs can vary between its clips.")
        st.caption("These experimental probabilities have not been calibrated. Correlations in a small set of clips cannot establish which movements cause winning.")
