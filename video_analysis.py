"""Shared pose extraction and exploratory 2D movement features.

Times refer to the original input video. Reviewed segments use half-open intervals
[start_s, end_s), and each segment must stay within one camera shot and stance.
Distances use pixels before division by torso length. Speeds use torso lengths/s.
"""
from __future__ import annotations

import tempfile
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

SIDES = {"left": (5, 7, 9, 11, 13, 15), "right": (6, 8, 10, 12, 14, 16)}
SIDE_FEATURES = ("wrist_speed", "ankle_speed", "elbow_angle", "knee_angle", "hand_head_distance")
FEATURE_COLUMNS = [f"{side}_{feature}" for side in ("left", "right", "lead", "rear") for feature in SIDE_FEATURES]
FEATURE_COLUMNS += ["hip_speed", "torso_inclination"]
POSE_COLUMNS = ["video_id", "frame", "time_s", "track_id", "image_width", "image_height", "cx", "cy", "box_w", "box_h"]
POSE_COLUMNS += [f"kp_{joint}_{axis}" for joint in range(17) for axis in ("x", "y", "conf")]


FEATURE_GUIDE = [
    {"Measurement": "Wrist speed", "Units": "Torso lengths / input-video second",
     "Calculation": "Change in the wrist-to-same-side-shoulder vector, divided by torso length in each frame, then divided by elapsed video time.",
     "Interpretation": "Higher values indicate faster relative arm movement. A punch attempt or landed strike requires video review."},
    {"Measurement": "Ankle speed", "Units": "Torso lengths / input-video second",
     "Calculation": "Change in the ankle-to-same-side-hip vector, scaled by torso length, divided by elapsed video time.",
     "Interpretation": "Higher values can accompany kicks, steps, or stance changes. Review the action to distinguish them."},
    {"Measurement": "Elbow / knee angle", "Units": "Degrees",
     "Calculation": "Elbow uses shoulder-elbow-wrist; knee uses hip-knee-ankle. Calculated in the 2D image plane.",
     "Interpretation": "About 180 degrees means a straight joint in the image. Smaller angles mean greater apparent bend."},
    {"Measurement": "Hand-to-head distance", "Units": "Torso lengths",
     "Calculation": "Distance from each wrist to the nose, divided by torso length.",
     "Interpretation": "Larger values place the hand farther from this head reference. Assess guard changes in the footage."},
    {"Measurement": "Hip speed", "Units": "Torso lengths / input-video second",
     "Calculation": "Hip-midpoint displacement divided by the average torso length in two adjacent samples and elapsed video time.",
     "Interpretation": "Measures screen-space body displacement. Camera pan and zoom affect it. Defensive effectiveness requires separate evidence."},
    {"Measurement": "Torso inclination", "Units": "Degrees from image vertical",
     "Calculation": "Direction from the hip midpoint to the shoulder midpoint; 0 is upward, 90 is horizontal, and 180 is downward.",
     "Interpretation": "Describes apparent lean or body orientation in the image. Viewpoint changes affect the value."},
]


def angle(a, b, c):
    """Angle at b, in degrees, with missing or degenerate points left missing."""
    ba, bc = a - b, c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if not np.isfinite(denominator) or denominator <= 0:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denominator, -1, 1))))


def _reviewed_rows(poses, segments):
    """Assign reviewed identity/stance intervals; reject ambiguous assignments."""
    if segments is None:
        result = poses.copy()
        result["segment_id"] = "unreviewed"
        result["fighter"] = "Unknown"
        result["stance"] = "unknown"
        return result
    required = {"video_id", "track_id", "start_s", "end_s", "fighter", "stance"}
    if not required.issubset(segments.columns):
        raise ValueError(f"Segment CSV requires {sorted(required)}")
    segments = segments.copy()
    for column in ["track_id", "start_s", "end_s"]:
        segments[column] = pd.to_numeric(segments[column], errors="raise")
        if not np.isfinite(segments[column]).all():
            raise ValueError(f"Segment {column} must be finite.")
    if ((segments.start_s < 0) | (segments.end_s <= segments.start_s)).any():
        raise ValueError("Segments require 0 <= start_s < end_s.")
    if (segments.track_id % 1 != 0).any():
        raise ValueError("Segment track IDs must be integers.")
    if segments.fighter.isna().any() or segments.fighter.astype(str).str.strip().eq("").any():
        raise ValueError("Every reviewed segment needs a fighter name.")
    segments["stance"] = segments.stance.astype(str).str.strip().str.lower()
    if not segments.stance.isin(["orthodox", "southpaw", "unknown"]).all():
        raise ValueError("Stance must be orthodox, southpaw, or unknown.")
    # Overlapping assignments of one track or one fighter would double-count samples.
    for identity in ["track_id", "fighter"]:
        for _, group in segments.groupby(["video_id", identity]):
            ordered = group.sort_values("start_s")
            if (ordered.start_s.to_numpy()[1:] < ordered.end_s.cummax().to_numpy()[:-1]).any():
                raise ValueError(f"Overlapping segments for the same {identity}.")
    parts = []
    for segment_id, segment in segments.reset_index(drop=True).iterrows():
        selected = poses.loc[
            poses.video_id.eq(segment.video_id) & poses.track_id.eq(segment.track_id)
            & poses.time_s.ge(segment.start_s) & poses.time_s.lt(segment.end_s)
        ].copy()
        selected["segment_id"] = str(segment_id)
        selected["fighter"] = segment.fighter
        selected["stance"] = segment.stance
        parts.append(selected)
    if not parts:
        return _reviewed_rows(poses.iloc[:0], None)
    return pd.concat(parts, ignore_index=True)


def compute_pose_features(poses, segments=None, *, keypoint_confidence=0.35, max_gap_s=0.2):
    """Compute per-sample left/right and reviewed lead/rear features.

    Unreviewed tracks retain anonymous left/right features for inspection. For
    analysis, supply verified intervals split at every cut, ID swap, and stance
    change. Legacy CSVs must be re-exported to obtain confidence and image size.
    """
    required = set(POSE_COLUMNS)
    if not required.issubset(poses.columns):
        raise ValueError(f"Pose CSV is missing {sorted(required - set(poses.columns))}. Re-export with the shared extractor.")
    if not 0 <= keypoint_confidence <= 1 or not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("Use a confidence in [0, 1] and a positive finite max_gap_s.")
    poses = poses.copy()
    poses = poses.dropna(subset=["track_id"])
    if poses.duplicated(["video_id", "frame", "track_id"]).any():
        raise ValueError("Duplicate video/frame/track rows.")
    selected = _reviewed_rows(poses, segments)
    rows = []
    groups = ["video_id", "segment_id", "track_id"]
    for _, track in selected.groupby(groups, sort=False):
        previous = None
        for _, row in track.sort_values("time_s").iterrows():
            points = np.array([[row[f"kp_{i}_x"], row[f"kp_{i}_y"]] for i in range(17)], dtype=float)
            confidence = np.array([row[f"kp_{i}_conf"] for i in range(17)], dtype=float)
            usable = np.isfinite(points).all(axis=1) & np.isfinite(confidence) & (confidence >= keypoint_confidence)
            points *= [row.image_width, row.image_height]
            points[~usable] = np.nan
            shoulders = (points[5] + points[6]) / 2
            hips = (points[11] + points[12]) / 2
            torso = shoulders - hips
            scale = np.linalg.norm(torso)
            if not np.isfinite(scale) or scale < 1:
                scale = np.nan
            values = {column: np.nan for column in FEATURE_COLUMNS}
            vectors = {"hip": hips}
            for side, (shoulder, elbow, wrist, hip, knee, ankle) in SIDES.items():
                values[f"{side}_elbow_angle"] = angle(points[shoulder], points[elbow], points[wrist])
                values[f"{side}_knee_angle"] = angle(points[hip], points[knee], points[ankle])
                values[f"{side}_hand_head_distance"] = np.linalg.norm(points[wrist] - points[0]) / scale
                vectors[f"{side}_wrist"] = (points[wrist] - points[shoulder]) / scale
                vectors[f"{side}_ankle"] = (points[ankle] - points[hip]) / scale
            if np.isfinite(scale):
                values["torso_inclination"] = float(np.degrees(np.arctan2(abs(torso[0]), -torso[1])))
            if previous is not None:
                old_time, old_vectors, old_scale = previous
                elapsed = row.time_s - old_time
                if 0 < elapsed <= max_gap_s:
                    values["hip_speed"] = np.linalg.norm(hips - old_vectors["hip"]) / ((scale + old_scale) / 2) / elapsed
                    for side in SIDES:
                        for limb in ["wrist", "ankle"]:
                            key = f"{side}_{limb}"
                            values[f"{key}_speed"] = np.linalg.norm(vectors[key] - old_vectors[key]) / elapsed
            previous = (row.time_s, vectors, scale)
            if row.stance in ("orthodox", "southpaw"):
                lead, rear = ("left", "right") if row.stance == "orthodox" else ("right", "left")
                for role, side in [("lead", lead), ("rear", rear)]:
                    for feature in SIDE_FEATURES:
                        values[f"{role}_{feature}"] = values[f"{side}_{feature}"]
            rows.append({
                **{column: row[column] for column in groups + ["frame", "time_s", "fighter", "stance"]},
                "valid_joint_fraction": float(usable.mean()), **values,
            })
    columns = groups + ["frame", "time_s", "fighter", "stance", "valid_joint_fraction"] + FEATURE_COLUMNS
    return pd.DataFrame(rows, columns=columns)


def summarize_windows(features, window_s=1.0):
    """One row per track/verified segment/window, preserving missing features."""
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("window_s must be positive and finite.")
    rows = []
    features = features.copy()
    features["window_start_s"] = np.floor(features.time_s / window_s) * window_s
    keys = ["video_id", "segment_id", "track_id", "fighter", "stance", "window_start_s"]
    for key, group in features.groupby(keys, sort=False):
        summary = dict(zip(keys, key))
        summary.update(window_end_s=summary["window_start_s"] + window_s,
                       sample_start_s=group.time_s.min(), sample_end_s=group.time_s.max(),
                       samples=len(group), valid_joint_fraction=group.valid_joint_fraction.mean())
        for column in FEATURE_COLUMNS:
            valid = group[column].dropna()
            summary[f"{column}_median"] = valid.median()
            summary[f"{column}_p90"] = valid.quantile(0.9)
            summary[f"{column}_valid_samples"] = len(valid)
        rows.append(summary)
    columns = keys + ["window_end_s", "sample_start_s", "sample_end_s", "samples", "valid_joint_fraction"]
    columns += [f"{column}_{stat}" for column in FEATURE_COLUMNS for stat in ("median", "p90", "valid_samples")]
    return pd.DataFrame(rows, columns=columns)




def _ffmpeg_executable():
    """Prefer the executable packaged with the Python dependency."""
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError, OSError):
        executable = shutil.which("ffmpeg")
        if executable is not None:
            return executable
        raise RuntimeError(
            "The app's video encoder dependency is unavailable. Add imageio-ffmpeg "
            "to the app's requirements.txt and rebuild the app environment."
        ) from None


def encode_browser_video(source, destination):
    """Encode a finished overlay as H.264/yuv420p MP4 for browser playback.

    Uses the executable supplied by imageio-ffmpeg, with system FFmpeg as fallback.
    The MP4 index is placed first for progressive playback. Audio is omitted
    because the pose overlay writer produces video frames only.
    """
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("The browser output needs a different path from its input.")
    executable = _ffmpeg_executable()
    command = [
        executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(source), "-map", "0:v:0", "-an",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-tag:v", "avc1", "-movflags", "+faststart",
        str(destination),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Browser video encoding exceeded five minutes. Try a shorter excerpt.") from error
    if completed.returncode:
        raise RuntimeError(f"FFmpeg could not encode the browser video: {completed.stderr[-1200:]}")
    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError("FFmpeg produced an empty browser video.")
    return destination.read_bytes()


def analyze_fight_video(video_bytes, suffix, sample_fps=15, max_seconds=60, confidence=.5,
                       *, start_seconds=0, video_id="clip", track_fps=None, progress=None):
    """Track decoded frames; save poses and overlays at the requested rate.

    By default every decoded frame is tracked. ``track_fps`` (e.g. 10) tracks a
    subset of frames instead, always including every sampled frame, which cuts
    YOLO inference time for 30 fps footage. ``progress`` is an optional callable
    receiving the completed fraction of the excerpt. Uses a fresh tracker per
    call. Missing tracker IDs stay missing. The annotated output covers the
    selected excerpt; CSV timestamps remain source-video times.
    """
    _ffmpeg_executable()
    import cv2
    from ultralytics import YOLO

    numeric = [sample_fps, max_seconds, confidence, start_seconds]
    if not np.isfinite(numeric).all() or sample_fps <= 0 or max_seconds <= 0 or start_seconds < 0 or not 0 <= confidence <= 1:
        raise ValueError("Use positive sample rate/duration, nonnegative start, and confidence in [0, 1].")
    if suffix.lower() not in (".mp4", ".mov", ".avi", ".mkv"):
        raise ValueError("Use MP4, MOV, AVI, or MKV.")
    with tempfile.TemporaryDirectory(prefix="octagon_pose_") as directory:
        source = Path(directory) / f"input{suffix}"
        destination = Path(directory) / "pose_overlay.mp4"
        source.write_bytes(video_bytes)
        capture = cv2.VideoCapture(str(source))
        writer = None
        try:
            if not capture.isOpened():
                raise ValueError("The video could not be opened.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not np.isfinite(fps) or fps <= 0 or min(width, height) <= 0:
                raise ValueError("The video needs readable dimensions and frame rate.")
            step = max(1, round(fps / sample_fps))
            track_step = 1 if track_fps is None else max(1, round(fps / track_fps))
            first = int(start_seconds * fps)
            last = int((start_seconds + max_seconds) * fps)
            # Sequential decoding gives an exact frame origin for CSV timestamps.
            for _ in range(first):
                ok, _ = capture.read()
                if not ok:
                    raise ValueError("Start time is beyond the readable video.")
            writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (width, height))
            if not writer.isOpened():
                raise RuntimeError("Could not create the annotated video.")
            model = YOLO("yolo26n-pose.pt")
            rows, sampled, detected, decoded = [], 0, 0, 0
            for frame_index in range(first, last):
                ok, image = capture.read()
                if not ok:
                    break
                decoded += 1
                if progress is not None and decoded % 15 == 0:
                    progress(min(1.0, decoded / max(1, last - first)))
                if (frame_index - first) % step and (frame_index - first) % track_step:
                    continue
                output = model.track(image, persist=True, tracker="bytetrack.yaml", classes=[0], conf=confidence, verbose=False)[0]
                if (frame_index - first) % step:
                    continue
                sampled += 1
                overlay = output.plot()
                cv2.putText(overlay, f"Source time {frame_index / fps:.2f}s", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(overlay)
                if output.keypoints is None or not len(output.keypoints):
                    continue
                detected += 1
                points = output.keypoints.xyn.cpu().numpy()
                joint_confidence = output.keypoints.conf
                scores = np.full(points.shape[:2], np.nan) if joint_confidence is None else joint_confidence.cpu().numpy()
                ids = np.full(len(points), np.nan) if output.boxes.id is None else output.boxes.id.int().cpu().numpy()
                boxes = output.boxes.xywhn.cpu().numpy()
                for track_id, box, skeleton, certainty in zip(ids, boxes, points, scores):
                    row = dict(video_id=video_id, frame=frame_index, time_s=frame_index / fps, track_id=track_id,
                               image_width=width, image_height=height)
                    row.update(zip(["cx", "cy", "box_w", "box_h"], box))
                    for joint in range(17):
                        row[f"kp_{joint}_x"], row[f"kp_{joint}_y"] = skeleton[joint]
                        row[f"kp_{joint}_conf"] = certainty[joint]
                    rows.append(row)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if not sampled:
            raise ValueError("No readable frames in the selected excerpt.")
        poses = pd.DataFrame(rows, columns=POSE_COLUMNS)
        subjects = poses.groupby("track_id", as_index=False).agg(
            **{"Pose samples": ("frame", "size"), "Start (s)": ("time_s", "min"), "End (s)": ("time_s", "max")}
        )
        return {"video": encode_browser_video(destination, Path(directory) / "browser_overlay.mp4"),
                "video_encoding": "h264-yuv420p-faststart-v1", "subjects": subjects, "poses": poses,
                "sampled": sampled, "detection_rate": detected / sampled,
                "people_per_sample": len(poses) / sampled, "duration": decoded / fps,
                "source_fps": fps, "sample_fps": fps / step,
                "track_fps": fps / track_step,
                "start_seconds": first / fps, "video_id": video_id}