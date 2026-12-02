"""Run a native, same-statue ablation on one reviewed source-audit preview."""
import json
import os
import secrets
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from audit_statue_sources import WINDOW, numbered, prepare
from evaluate_joint_following import limb_pck, pixel_coordinates
from run_10002_same_subject import CHECKPOINT, SIZE, detect, generate


MODES = ("pose_only", "global_only", "on")


def read_selection(preview):
    report = json.loads((preview.parent / "audit.json").read_text(encoding="utf-8"))
    selected = [(r, w) for r in report["sources"] for w in r.get("windows", [])
                if w.get("preview") == preview.name]
    if not preview.is_file() or len(selected) != 1:
        raise ValueError(f"Select an arm_XX.jpg or knee_XX.jpg listed in {preview.parent / 'audit.json'}")
    row, window = selected[0]
    driver = Path(row["path"])
    # Reject stale frame numbering, motion tracks or reference selection.
    fresh = next((w for w in prepare(driver) if w["joint"] == window["joint"]), {})
    if not fresh or any(window.get(k) != v for k, v in fresh.items()):
        raise ValueError("Source or window changed. Rerun the source audit before comparing.")
    paths = numbered(driver / "images")
    keys = sorted(paths)
    start, end = window["start"], window["end_exclusive"]
    if end-start != WINDOW or start <= window["reference_index"] < end:
        raise ValueError("Invalid evaluation interval or overlapping reference")
    frames = [paths[n] for n in keys[start:end]]
    pose = np.load(driver / "poses_dense133.npy", allow_pickle=False)[start:end]
    return row, window, frames, pixel_coordinates(pose, WINDOW, SIZE, SIZE)


def blind_frames(root, rgb, modes, start):
    # The reviewer can use pixel coordinates on these 512px panels if DWPose misses the statue.
    folder = root / "blind_frames"
    folder.mkdir(exist_ok=True)
    key = root / "blind_key.json"
    if key.is_file():
        labels = json.loads(key.read_text(encoding="utf-8"))
    else:
        order = list(MODES)
        secrets.SystemRandom().shuffle(order)
        labels = dict(zip("ABC", order))
        key.write_text(json.dumps(labels), encoding="utf-8")
    if set(labels) != set("ABC") or set(labels.values()) != set(MODES):
        raise ValueError("Invalid blind_key.json")
    for i, target in enumerate(rgb):
        canvas = Image.new("RGB", (4*SIZE, SIZE+24), "#20242a")
        draw = ImageDraw.Draw(canvas)
        panels = {"Source": target, **{letter: modes[labels[letter]][i] for letter in "ABC"}}
        for col, (name, path) in enumerate(panels.items()):
            with Image.open(path) as im:
                canvas.paste(im.convert("RGB").resize((SIZE, SIZE)), (col*SIZE, 24))
            draw.text((col*SIZE+4, 4), f"{name} | frame {start+i}", fill="white")
        canvas.save(folder / f"frame_{start+i:05d}.jpg", quality=90)


def paired_scores(target, observed):
    scores = {name: limb_pck(target, points, SIZE, SIZE)["groups"] for name, points in observed.items()}
    paired = {}
    for name, indices in (("wrists", [4, 7]), ("knees", [9, 12])):
        distances = {mode: np.linalg.norm((observed[mode]-target)[:, indices], axis=-1) for mode in MODES}
        common = np.logical_and.reduce([np.isfinite(v) for v in distances.values()])
        means = {mode: float(v[common].mean()) if common.any() else None for mode, v in distances.items()}
        paired[name] = dict(common_joint_observations=int(common.sum()), mean_px=means)
    return scores, paired


def compare(project, preview, check_only):
    os.chdir(project)
    row, window, rgb, target = read_selection(preview)
    driver, reference = Path(row["path"]), Path(window["reference_image"])
    start, end = window["start"], window["end_exclusive"]
    print(f"Source: {driver} | {row['manifest_status']} | {window['joint']} | [{start}..{end-1}]", flush=True)
    print(f"Reference: {reference}. Checkpoint: {CHECKPOINT}/checkpoint-1000", flush=True)
    if check_only:
        return
    import fcntl
    from DWPose.dwpose_utils.wholebody import Wholebody

    # These comparisons always use v2 and have a verified dense pose file.
    renderer = os.environ.get("POSE_RENDER_MODE") or "auto"
    if renderer == "auto":
        renderer = "training"
    if renderer not in {"training", "legacy"}:
        raise ValueError("POSE_RENDER_MODE must be auto, training or legacy")
    suffix = "_training" if renderer == "training" else ""
    root = preview.parent / f"compare_{preview.stem}{suffix}"
    root.mkdir(exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another comparison is running in {root}")
        detector = Wholebody(providers=["CPUExecutionProvider"], require_person_box=True)
        observed = {"source_rgb": detect(rgb, detector, source=True)}
        frames, configs = {}, {}
        for mode in MODES:
            frames[mode], configs[mode] = generate(root, mode, driver=driver, reference=reference, start=start, end=end)
            if configs[mode].setdefault("pose_render_mode", "legacy") != renderer:
                raise ValueError(f"{mode}: expected PoseNet renderer {renderer}, see inference_settings.json")
        base = configs["global_only"]
        for mode in MODES:
            allowed = {"output_dir", "ipi_joint_mode", "ipi_joint_active"}
            if mode == "pose_only":
                allowed.update(("no_ipi", "ipi_mode", "ipi_gate_tanh", "ipi_joint_readout_rms"))
                if configs[mode]["ipi_gate_tanh"] or configs[mode]["ipi_joint_readout_rms"]:
                    raise ValueError("IPI unexpectedly active in PoseNet-only run")
            differences = [k for k in (base.keys() | configs[mode].keys()) - allowed if base.get(k) != configs[mode].get(k)]
            if differences:
                raise ValueError(f"{mode} differs from global_only on {differences}")
        blind_frames(root, rgb, frames, start)
        for mode in MODES:
            observed[mode] = detect(frames[mode], detector, source=False)
        scores, paired = paired_scores(target, observed)
        report = dict(source=str(driver), manifest_status=row["manifest_status"], window=window, pose_render_mode=renderer,
                      checkpoint=str(CHECKPOINT / "checkpoint-1000"), seed=23123134, threshold_px=.05*np.hypot(SIZE, SIZE),
                      scores=scores, paired_errors=paired, runs={k: v["output_dir"] for k,v in configs.items()})
        np.savez_compressed(root / "tracks_512px.npz", target=target, **observed)
        (root / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        for group in ("wrists", "knees"):
            calib = scores["source_rgb"][group]
            print(f"{group} source RGB within threshold: {calib['correct']}/{calib['target_visible']}; "
                  f"common generated joint observations and errors: {paired[group]}")
        print("Results:", root)
