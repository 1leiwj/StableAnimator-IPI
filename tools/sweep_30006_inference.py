"""Replay the verified 18500 run, varying one inference factor per comparison."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import cv2
import numpy as np


ROOT = Path("basic_infer/30006_official_fresh20k_step18500")
OUT = ROOT / "parameter_sweep"
BASE = "cfg1"
EXISTING = {BASE: "on_cfg1_gpu3", "previous_cfg": "on"}
DERIVED = set("output_dir num_frames cfg_first_last scheduler_steps time_ids face_source "
              "ipi_mode ipi_joint_active ipi_joint_readout_rms pose_net_learned_scale ipi_gate_tanh".split())
SAMPLES = [84, 88, 91, 95, 99, 103]


def cfg(low, high=None):
    return dict(guidance_scale=low, min_guidance_scale=low, max_guidance_scale=high or low)


# Each row specifies its own control. CFG has a shorthand and two endpoints.
CORE = {
    "cfg1_5": (BASE, cfg(1.5)),
    "steps40": (BASE, dict(num_inference_steps=40)),
    "ref_latent1_2": (BASE, dict(reference_latent_scale=1.2)),
    "ref_clip1_2": (BASE, dict(reference_clip_scale=1.2)),
    "bucket127": (BASE, dict(motion_bucket_id=127)),
    "ipi_off": (BASE, dict(no_ipi=True)),
}
EXTRA = {
    "fps14": (BASE, dict(fps_time_id=14)),
    "noise_aug004": (BASE, dict(noise_aug_strength=.04)),
    "pose2": (BASE, dict(pose_scale=2)),
    "ipi2": (BASE, dict(ipi_scale=2)),
    "decode8": (BASE, dict(decode_chunk_size=8)),
    "face_disabled": (BASE, dict(is_statue=True)),
    "portrait": (BASE, dict(height=768)),
    "tile12": (BASE, dict(tile_size=12)),
    "overlap2": ("tile12", dict(frames_overlap=2)),
    "independent_noise": (BASE, dict(independent_noise=True)),
    "native_pose_png": (BASE, dict(pose_render_mode="legacy")),
    "retarget": (BASE, dict(retarget_pose=True)),
    "root0": ("retarget", dict(pose_root_motion_scale=0)),
    "ankle_height": ("retarget", dict(match_ankle_height=True)),
    "seed2": (BASE, dict(seed=23123135)),
}
CASES = {BASE: (None, {}), "previous_cfg": (BASE, dict(guidance_scale=3.,
         min_guidance_scale=2., max_guidance_scale=3.5)), **CORE, **EXTRA}


def manifest(folder):
    return json.loads((folder / "inference_settings.json").read_text(encoding="utf-8"))


def config(record):
    normalized = {k: v for k, v in record.items() if k not in DERIVED}
    normalized.setdefault("driving_clip_preprocess", "rgb")
    return normalized


def build_cases(base):
    required = dict(**cfg(1), frame_start=84, frame_end=104, width=512, height=512,
                    num_inference_steps=20, no_ipi=False, ipi_temporal_v2=False,
                    tile_size=20, frames_overlap=6, retarget_pose=False, seed=23123134,
                    pose_coordinate_space="normalized", pose_render_mode="training")
    if any(base.get(k) != v for k, v in required.items()) or base["ipi_mode"] != "legacy":
        raise ValueError("Expected the original 30006 legacy CFG=1 baseline manifest.")
    cases = {}
    for name, (control, changes) in CASES.items():
        parent = cases[control] if control else config(base)
        if changes and all(parent[k] == v for k, v in changes.items()):
            raise ValueError(f"{name} would duplicate its control")
        cases[name] = {**parent, **changes}
    return cases


def checked(folder, params):
    record = manifest(folder)
    actual = config(record)
    diffs = [k for k in params.keys() | actual.keys() if params.get(k) != actual.get(k)]
    if diffs or record["num_frames"] != 20 or record["scheduler_steps"] != params["num_inference_steps"]:
        raise ValueError(f"Settings differ from plan in {folder}: {diffs}")
    expected = {f"frame_{i}.png" for i in range(20)}
    pngs = folder / "animated_images"
    if {p.name for p in pngs.glob("frame_*.png") if p.stat().st_size} != expected:
        raise ValueError(f"Incomplete frame sequence in {folder}")
    if record["ipi_mode"] != ("off" if params["no_ipi"] else "legacy"):
        raise ValueError(f"Unexpected IPI mode in {folder}")
    if record["face_source"] != ("disabled" if params["is_statue"] else "detected"):
        raise ValueError(f"Reference face conditioning changed in {folder}")
    return folder


def locate(name, params):
    if name in EXISTING:
        return checked(ROOT / EXISTING[name], params)
    for success in sorted((OUT / name).glob("attempt_*/complete")):
        return checked(success.parent, params)
    return None


def checkpoint_template(base, root, step):
    directory = root / f"checkpoint-{step}"
    result = base.copy()
    for key, prefix in (("posenet", "pose_net"), ("unet", "unet"), ("face_encoder", "face_encoder"), ("ipi", "ipi_adapter")):
        result[key + "_model_name_or_path"] = str(directory / f"{prefix}-{step}.pth")
    return result


def generate(name, params, gpu):
    parent = OUT / name
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="attempt_", dir=parent))
    cmd = [sys.executable, "inference_latent_ar.py", f"--output_dir={folder}"]
    for key, value in params.items():
        if value is True:
            cmd.append(f"--{key}")
        elif value is not False and value is not None:
            cmd.append(f"--{key}={value}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, FACE_ONNX_CPU_ONLY="0")
    logfile = folder / "inference.log"
    print(f"Generating {name} on GPU {gpu}. Log: {logfile}", flush=True)
    try:
        with logfile.open("w", encoding="utf-8") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            checked(folder, params)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-n", "-framerate", "24",
                            "-i", str(folder / "animated_images/frame_%d.png"), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(folder / "a-6-3.mp4")],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    except subprocess.CalledProcessError:
        print("\n".join(logfile.read_text(encoding="utf-8", errors="replace").splitlines()[-14:]), file=sys.stderr)
        raise
    (folder / "complete").touch()
    return folder


def rgb_clip(folder, source=False):
    frames = []
    for i in range(20):
        path = folder / f"frame_{i + (84 if source else 0)}.png"
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        frames.append(image)
    return frames


def source_images(params):
    folder = Path(params["driving_video_folder"])
    if not (folder / "frame_84.png").exists():
        folder = folder.parent / "30006/images"  # Location in the local backup.
    return folder


def metrics(frames):
    images = np.stack([cv2.resize(f, (512, 512), interpolation=cv2.INTER_AREA) for f in frames])
    b, g, r = np.median(images[:, 110:180, 15:80], axis=(0, 1, 2))
    return dict(red_ge250_pct=round(float((images[..., 2] >= 250).mean() * 100), 2),
                wall_R=int(round(r)), wall_G=int(round(g)), wall_B=int(round(b)))


def strip(label, frames):
    panels = []
    for idx in SAMPLES:
        view = cv2.resize(frames[idx-84], (180, 270), interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(view, 24, 0, 0, 2, cv2.BORDER_CONSTANT, value=(34, 33, 31))
        cv2.putText(panel, f"{label}  {idx}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    .41, (244, 244, 244), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.hstack(panels)


def report(cases):
    source_folder = source_images(cases[BASE])
    src = rgb_clip(source_folder, source=True)
    rows = [dict(case="source", control="", change="", folder=str(source_folder), **metrics(src))]
    strips = {"source": strip("source", src)}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, params in cases.items():
        folder = locate(name, params)
        if folder is None:
            continue
        frames = rgb_clip(folder / "animated_images")
        control, changes = CASES[name]
        rows.append(dict(case=name, control=control or "", change=json.dumps(changes), folder=str(folder),
                         **metrics(frames)))
        strips[name] = strip(name, frames)
        if control and control in strips:
            sheet = np.vstack([strips["source"], strips[control], strips[name]])
            if not cv2.imwrite(str(OUT / f"compare_{name}.jpg"), sheet):
                raise OSError(f"Could not write comparison for {name}")
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Compared {len(rows)-1} runs. Results: {OUT}/summary.csv and compare_*.jpg", flush=True)


def score_joints(cases, chosen):
    # Use the same CPU detector and joint definitions as the project evaluator.
    sys.path.insert(0, str(Path.cwd()))
    from DWPose.dwpose_utils.wholebody import Wholebody
    from DWPose.retarget import NoPersonDetected, detect_reference_pose
    from PIL import Image
    try:
        from evaluate_joint_following import joint_measures, limb_pck, pixel_coordinates
    except ModuleNotFoundError:
        from tools.evaluate_joint_following import joint_measures, limb_pck, pixel_coordinates

    src = source_images(cases[BASE])
    native = np.load(src.parent / "poses_dense133.npy", allow_pickle=False)[84:104, :, :2]
    detector = Wholebody(providers=["CPUExecutionProvider"], require_person_box=True)
    tracks = [("source", src, native, True)]
    for name, params in cases.items():
        if name not in chosen:
            continue
        folder = locate(name, params)
        if folder:
            target = np.load(folder / "retargeted_poses_dense133.npy") if params["retarget_pose"] else native
            tracks.append((name, folder / "animated_images", target, False))
    rows = []
    for name, folder, target, source in tracks:
        observed = np.full((20, 18, 2), -1., np.float32)
        for i in range(20):
            with Image.open(folder / f"frame_{84+i if source else i}.png") as im:
                try:
                    observed[i] = detect_reference_pose(im, detector)
                except NoPersonDetected:
                    pass
        # Report all joints in a common square coordinate system, including portrait runs.
        expected = pixel_coordinates(target, 20, 512, 512)
        actual = pixel_coordinates(observed, 20, 512, 512)
        groups = limb_pck(expected, actual, 512, 512)["groups"]
        row = {"case": name}
        for part in ("wrists", "knees"):
            row[part+"_pck"] = groups[part]["pck"]
            row[part+"_detected"] = groups[part]["detected"]
            row[part+"_target_visible"] = groups[part]["target_visible"]
        errors = []
        for a, b in zip(expected, actual):
            ta, tb = joint_measures(a), joint_measures(b)
            for k in ("left_knee_angle_deg", "right_knee_angle_deg"):
                if ta[k] is not None and tb[k] is not None:
                    errors.append(abs(ta[k]-tb[k]))
        row["knee_angle_observations"] = len(errors)
        row["knee_mae_deg"] = round(float(np.mean(errors)), 2) if errors else None
        rows.append(row)
        print(row, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "joint_scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "report", "joints"))
    parser.add_argument("selection", nargs="*", help="core (default), all or case names")
    parser.add_argument("--gpu", default="3")
    parser.add_argument("--checkpoint-root", type=Path, help="Legacy IPI checkpoint parent directory")
    parser.add_argument("--step", type=int, help="Number of the checkpoint to evaluate")
    args = parser.parse_args()
    if (args.step is None) != (args.checkpoint_root is None) or (args.step is not None and args.step < 1):
        parser.error("Supply both --checkpoint-root and a positive --step")
    preset = None
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as package:
            if "cfg1_settings.json" in package.namelist():
                preset = json.loads(package.read("cfg1_settings.json"))
                if args.step is None:
                    parser.error("Select weights using --checkpoint-root and --step")
    base = preset or manifest(ROOT / EXISTING[BASE])
    if args.step is not None:
        base = checkpoint_template(base, args.checkpoint_root, args.step)
        OUT = Path("basic_infer/30006_parameter_sweep") / args.checkpoint_root.name / f"step{args.step}"
        EXISTING.clear()
        CASES["portrait_off"] = ("portrait", dict(no_ipi=True))
        print(f"Checkpoint: {base['unet_model_name_or_path']}\nOutput: {OUT}", flush=True)
        if args.action == "run":
            for key in ("posenet", "unet", "face_encoder", "ipi"):
                path = Path(base[key + "_model_name_or_path"])
                if not path.is_file() or not path.stat().st_size:
                    parser.exit(1, f"Missing checkpoint: {path}\n")
    cases = build_cases(base)
    chosen = {BASE, "previous_cfg"}
    for key in args.selection or ["core"]:
        if key == "core":
            chosen.update(CORE)
        elif key == "all":
            chosen.update(cases)
        elif key in cases:
            chosen.add(key)
        else:
            parser.error(f"Unknown case: {key}. Available: {', '.join(cases)}")
    for name in list(chosen):
        while CASES[name][0]:
            name = CASES[name][0]
            chosen.add(name)
    if args.action == "report":
        report(cases)
        return
    if args.action == "joints":
        score_joints(cases, chosen)
        return
    if args.action == "run":
        import fcntl
        OUT.mkdir(parents=True, exist_ok=True)
        lock = (OUT / ".lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "An inference sweep is already running here.\n")
    for name, params in cases.items():
        if name not in chosen:
            continue
        folder = locate(name, params)
        control, changes = CASES[name]
        print(name, "vs", control or "-", changes, "reused" if folder else "planned", flush=True)
        if args.action == "run" and folder is None:
            generate(name, params, args.gpu)
    if args.action == "run":
        report(cases)


if __name__ == "__main__":
    main()
