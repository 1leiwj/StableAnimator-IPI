"""Strict evaluator for single-variable 26000 diagnoses on 30008.

Fixes implemented after peer review:
1. Strict config & completeness checks: every requested diagnosis case MUST exist, have 20 consecutive
   non-empty 512x768 PNG frames + inference_settings.json, match its EXACT expected target value(s),
   and have ZERO unexpected parameter differences from 26000_base (exits non-zero on any violation).
2. Reuses DWPose.retarget.detect_reference_pose (body_area person selection + score > 0.3 filtering);
   never treats unfiltered coordinates as detections and never silently swallows DWPose failures unless
   --skip-dwpose is explicitly supplied. Reports source calibration, valid counts, and paired wrist
   errors / left-wrist elevation on jointly detected frames vs 26000_base.
3. Reports BOTH the historical continuity sleeve metric (192x288, x=132:147, y=140:185, gray > 45)
   used across 20000/26000/28000/38000 AND the secondary under-sleeve ROI metric.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

DERIVED_KEYS = {
    "output_dir", "num_frames", "cfg_first_last", "scheduler_steps", "time_ids", "face_source",
    "ipi_mode", "ipi_joint_active", "ipi_joint_readout_rms", "pose_net_learned_scale", "ipi_gate_tanh",
}


def _fallback_normalize_config(record: dict) -> dict:
    normalized = {k: v for k, v in record.items() if k not in DERIVED_KEYS}
    normalized.setdefault("driving_clip_preprocess", "rgb")
    return normalized


try:
    from sweep_30006_inference import config as normalize_config
except ModuleNotFoundError:
    normalize_config = _fallback_normalize_config


DISPLAY_FRAMES = (60, 68, 72, 79)
# Primary historical continuity metric (matches 20000/26000/28000/38000 sleeve reports)
HIST_W, HIST_H = 192, 288
HIST_X0, HIST_X1 = 132, 147
HIST_Y0, HIST_Y1 = 140, 185
HIST_GRAY_THRESH = 45

# Secondary observation ROI on 512x768 canvas
ROI2_NORM = (0.76, 0.49, 0.85, 0.65)
ROI2_BRIGHT_THRESH = 150

CASE_SPECS = {
    "p04_legacy_dec_clip": {
        "expected_config": {"driving_clip_preprocess": "legacy_dec_train"},
        "expected_runtime": {},
    },
    "p06_is_statue1": {
        "expected_config": {"is_statue": True},
        "expected_runtime": {"face_source": "disabled"},
    },
    "p01_pose_scale1": {
        "expected_config": {"pose_scale": 1.0},
        "expected_runtime": {},
    },
}


def load_pil_verified(path: Path, expected_size=None) -> Image.Image:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty PNG frame: {path}")
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if expected_size is not None and rgb.size != expected_size:
            raise ValueError(f"Unexpected frame size {rgb.size} (expected {expected_size}): {path}")
        return rgb


def sleeve_hist_pct(im: Image.Image) -> float:
    """Historical sleeve metric: resize to 192x288, x=132:147, y=140:185, grayscale > 45."""
    small = im.resize((HIST_W, HIST_H), Image.BILINEAR)
    gray = np.asarray(small.convert("L"), dtype=np.uint8)
    patch = gray[HIST_Y0:HIST_Y1, HIST_X0:HIST_X1]
    return float((patch > HIST_GRAY_THRESH).mean() * 100.0)


def sleeve_roi2_pct(im: Image.Image, width: int, height: int) -> float:
    rgb = np.asarray(im.resize((width, height), Image.BILINEAR), dtype=np.float32)
    x0, y0, x1, y1 = ROI2_NORM
    patch = rgb[int(height * y0):int(height * y1), int(width * x0):int(width * x1)]
    return float((patch.mean(axis=2) >= ROI2_BRIGHT_THRESH).mean() * 100.0)


def validate_frame_sequence(img_dir: Path, num_frames: int, frame_start: int, is_source: bool, expected_size):
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing frame directory: {img_dir}")
    paths = [
        img_dir / (f"frame_{frame_start + i}.png" if is_source else f"frame_{i}.png")
        for i in range(num_frames)
    ]
    if not is_source:
        actual_pngs = {p.name for p in img_dir.glob("frame_*.png")}
        expected_pngs = {p.name for p in paths}
        if actual_pngs != expected_pngs:
            raise ValueError(f"Frame set mismatch in {img_dir}: expected {len(expected_pngs)} exact frames, found {len(actual_pngs)}")
    images = [load_pil_verified(p, expected_size=None if is_source else expected_size) for p in paths]
    return paths, images


def validate_single_var_case(base_record: dict, diag_record: dict, spec: dict, expected_frames: int):
    errors = []
    base_cfg = normalize_config(base_record)
    diag_cfg = normalize_config(diag_record)

    expected_cfg = spec["expected_config"]
    expected_rt = spec["expected_runtime"]

    # 1. Verify target config keys actually changed to exact expected values
    for key, expected_val in expected_cfg.items():
        actual_val = diag_cfg.get(key)
        if actual_val != expected_val:
            errors.append(f"Target config '{key}' expected {expected_val!r}, got {actual_val!r}")
        if base_cfg.get(key) == actual_val:
            errors.append(f"Target config '{key}' did not differ from baseline ({base_cfg.get(key)!r})")

    # 2. Verify expected derived/runtime keys
    for key, expected_val in expected_rt.items():
        actual_val = diag_record.get(key)
        if actual_val != expected_val:
            errors.append(f"Target runtime '{key}' expected {expected_val!r}, got {actual_val!r}")

    # 3. Verify runtime sanity
    if diag_record.get("num_frames") != expected_frames:
        errors.append(f"num_frames expected {expected_frames}, got {diag_record.get('num_frames')!r}")
    if diag_record.get("scheduler_steps") != diag_cfg.get("num_inference_steps"):
        errors.append(
            f"scheduler_steps ({diag_record.get('scheduler_steps')!r}) != num_inference_steps ({diag_cfg.get('num_inference_steps')!r})"
        )
    if diag_record.get("ipi_mode") != base_record.get("ipi_mode"):
        errors.append(f"ipi_mode changed unexpectedly: base={base_record.get('ipi_mode')!r}, diag={diag_record.get('ipi_mode')!r}")
    if "face_source" not in expected_rt and diag_record.get("face_source") != base_record.get("face_source"):
        errors.append(f"face_source changed unexpectedly: base={base_record.get('face_source')!r}, diag={diag_record.get('face_source')!r}")

    # 4. Verify ZERO unexpected config diffs
    ignore = {"output_dir"} | set(expected_cfg.keys())
    unexpected = {}
    for k in sorted(set(base_cfg) | set(diag_cfg)):
        if k in ignore:
            continue
        if base_cfg.get(k) != diag_cfg.get(k):
            unexpected[k] = {"baseline": base_cfg.get(k), "diag": diag_cfg.get(k)}
    if unexpected:
        errors.append(f"Unexpected config diffs: {unexpected}")

    return errors, unexpected


def detect_wrists_retarget_logic(images, detector, width: int, height: int) -> np.ndarray:
    """Reuse DWPose.retarget.detect_reference_pose (body_area selection + score > 0.3 filtering).

    Returns array of shape [N, 2, 2] for (right_wrist=4, left_wrist=7) in (width, height) pixel coords;
    missing/low-confidence detections are NaN.
    """
    from DWPose.retarget import NoPersonDetected, detect_reference_pose

    coords = np.full((len(images), 2, 2), np.nan, dtype=np.float32)
    scale = np.array([width, height], dtype=np.float32)
    for i, im in enumerate(images):
        try:
            body = detect_reference_pose(im, detector=detector)
        except NoPersonDetected:
            continue
        for j, kp_idx in enumerate((4, 7)):
            pt = body[kp_idx]
            if np.isfinite(pt).all() and (pt != -1).all():
                coords[i, j] = pt * scale
    return coords


def summarize_wrists(obs: np.ndarray, target: np.ndarray, base_obs: np.ndarray = None):
    target_valid = np.isfinite(target).all(axis=-1)
    obs_valid = np.isfinite(obs).all(axis=-1)
    both_valid = target_valid & obs_valid
    dists = np.linalg.norm(obs - target, axis=-1)

    l_valid = both_valid[:, 1]
    r_valid = both_valid[:, 0]
    summary = {
        "target_visible_wrists": int(target_valid.sum()),
        "detected_wrists": int(obs_valid.sum()),
        "right_wrist_detected": int(obs_valid[:, 0].sum()),
        "left_wrist_detected": int(obs_valid[:, 1].sum()),
        "mean_err_px": round(float(dists[both_valid].mean()), 2) if both_valid.any() else None,
        "right_wrist_err_px": round(float(dists[:, 0][r_valid].mean()), 2) if r_valid.any() else None,
        "left_wrist_err_px": round(float(dists[:, 1][l_valid].mean()), 2) if l_valid.any() else None,
        "left_wrist_mean_y_px": round(float(obs[l_valid, 1, 1].mean()), 2) if l_valid.any() else None,
        "left_wrist_target_y_px": round(float(target[l_valid, 1, 1].mean()), 2) if l_valid.any() else None,
        "left_wrist_y_minus_target_px": round(float((obs[l_valid, 1, 1] - target[l_valid, 1, 1]).mean()), 2) if l_valid.any() else None,
    }
    if base_obs is not None:
        base_valid = np.isfinite(base_obs).all(axis=-1)
        base_dists = np.linalg.norm(base_obs - target, axis=-1)
        paired_mask = target_valid & obs_valid & base_valid
        paired_l = paired_mask[:, 1]
        summary["paired_vs_26000_base"] = {
            "common_wrist_obs": int(paired_mask.sum()),
            "base_mean_err_px": round(float(base_dists[paired_mask].mean()), 2) if paired_mask.any() else None,
            "case_mean_err_px": round(float(dists[paired_mask].mean()), 2) if paired_mask.any() else None,
            "case_minus_base_err_px": round(float((dists[paired_mask] - base_dists[paired_mask]).mean()), 2) if paired_mask.any() else None,
            "common_left_wrist_frames": int(paired_l.sum()),
            "base_left_y_px": round(float(base_obs[paired_l, 1, 1].mean()), 2) if paired_l.any() else None,
            "case_left_y_px": round(float(obs[paired_l, 1, 1].mean()), 2) if paired_l.any() else None,
            "target_left_y_px": round(float(target[paired_l, 1, 1].mean()), 2) if paired_l.any() else None,
            # Positive = case wrist is lower (larger y) than base; negative = higher
            "case_minus_base_left_y_px": round(float((obs[paired_l, 1, 1] - base_obs[paired_l, 1, 1]).mean()), 2) if paired_l.any() else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("basic_infer/ces/30008/images"))
    parser.add_argument("--pose-npy", type=Path, default=Path("basic_infer/ces/30008/poses_dense133.npy"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("basic_infer/30008_sleeve_compare_60steps/step26000"))
    parser.add_argument("--diag-root", type=Path, default=Path("basic_infer/30008_26k_single_var_diag_gemini"))
    parser.add_argument(
        "--cases",
        nargs="*",
        default=list(CASE_SPECS.keys()),
        choices=list(CASE_SPECS.keys()),
        help="Diagnosis cases to require and validate (default: all three p04/p06/p01). Pass --cases with no values to check only Source + 26000_base.",
    )
    parser.add_argument("--frame-start", type=int, default=60)
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--skip-dwpose", action="store_true",
                        help="Explicitly skip DWPose wrist evaluation (e.g., on CPU machines without ONNX/DWPose models).")
    args = parser.parse_args()

    width, height = 512, 768
    base_cfg_path = args.baseline_dir / "inference_settings.json"
    if not base_cfg_path.is_file():
        raise FileNotFoundError(f"Missing baseline manifest: {base_cfg_path}")
    base_record = json.loads(base_cfg_path.read_text(encoding="utf-8"))

    if not args.pose_npy.is_file():
        raise FileNotFoundError(f"Missing source pose array: {args.pose_npy}")
    pose = np.load(args.pose_npy, allow_pickle=False)[args.frame_start:args.frame_start + args.num_frames, [4, 7], :2].astype(np.float32)
    valid_t = (pose != -1).all(axis=-1) & np.isfinite(pose).all(axis=-1)
    target_wrists = np.full_like(pose, np.nan)
    target_wrists[valid_t, 0] = pose[valid_t, 0] * width
    target_wrists[valid_t, 1] = pose[valid_t, 1] * height

    detector = None
    if not args.skip_dwpose:
        from DWPose.dwpose_utils.wholebody import Wholebody
        detector = Wholebody(providers=["CPUExecutionProvider"], require_person_box=True)

    report = {
        "frame_start": args.frame_start,
        "num_frames": args.num_frames,
        "requested_cases": list(args.cases),
        "dwpose_enabled": not args.skip_dwpose,
        "sleeve_hist_spec": {
            "resize": [HIST_W, HIST_H],
            "x_slice": [HIST_X0, HIST_X1],
            "y_slice": [HIST_Y0, HIST_Y1],
            "gray_gt": HIST_GRAY_THRESH,
        },
        "sleeve_roi2_spec": {"roi_norm": list(ROI2_NORM), "rgb_mean_ge": ROI2_BRIGHT_THRESH},
        "validation_passed": True,
        "validation_errors": {},
        "cases": {},
    }

    grid_rows = []
    tile_w, tile_h = 256, 384

    def record_case(label: str, images, img_dir: Path, base_obs=None, extra=None):
        hist_series = [round(sleeve_hist_pct(im), 2) for im in images]
        roi2_series = [round(sleeve_roi2_pct(im, width, height), 2) for im in images]
        entry = {
            "dir": str(img_dir),
            "sleeve_hist_192x288_gt45": {
                "mean_pct": round(float(np.mean(hist_series)), 2),
                "f60_f68_f72_f79": {str(f): hist_series[f - args.frame_start] for f in DISPLAY_FRAMES},
            },
            "sleeve_roi2_bright150": {
                "mean_pct": round(float(np.mean(roi2_series)), 2),
                "f60_f68_f72_f79": {str(f): roi2_series[f - args.frame_start] for f in DISPLAY_FRAMES},
            },
        }
        obs = None
        if detector is not None:
            obs = detect_wrists_retarget_logic(images, detector, width, height)
            entry["wrists_score_gt_0_3"] = summarize_wrists(obs, target_wrists, base_obs=base_obs)
        if extra:
            entry.update(extra)
        report["cases"][label] = entry

        row_tiles = []
        for f in DISPLAY_FRAMES:
            im = images[f - args.frame_start].resize((tile_w, tile_h), Image.BILINEAR)
            panel = Image.new("RGB", (tile_w, tile_h + 24), "#202020")
            draw = ImageDraw.Draw(panel)
            draw.text((6, 5), f"{label} | {f}", fill="white")
            panel.paste(im, (0, 24))
            row_tiles.append(panel)
        grid_rows.append(row_tiles)
        return obs

    # 1. Source (also calibrates DWPose detector on source RGB)
    _, src_imgs = validate_frame_sequence(args.source_dir, args.num_frames, args.frame_start, is_source=True, expected_size=None)
    record_case("Source", src_imgs, args.source_dir)

    # 2. Baseline 26000
    base_img_dir = args.baseline_dir / "animated_images"
    _, base_imgs = validate_frame_sequence(base_img_dir, args.num_frames, args.frame_start, is_source=False, expected_size=(width, height))
    base_obs = record_case("26000_base", base_imgs, base_img_dir)

    # 3. Requested single-variable diagnosis cases (ALL must pass strict validation)
    for case_name in args.cases:
        spec = CASE_SPECS[case_name]
        case_dir = args.diag_root / case_name
        cfg_path = case_dir / "inference_settings.json"
        img_dir = case_dir / "animated_images"

        case_errors = []
        if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
            case_errors.append(f"Missing or empty inference_settings.json: {cfg_path}")
            diag_record = None
        else:
            diag_record = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_errs, unexpected = validate_single_var_case(base_record, diag_record, spec, args.num_frames)
            case_errors.extend(cfg_errs)

        imgs = None
        try:
            _, imgs = validate_frame_sequence(img_dir, args.num_frames, args.frame_start, is_source=False, expected_size=(width, height))
        except Exception as exc:
            case_errors.append(str(exc))

        if case_errors:
            report["validation_passed"] = False
            report["validation_errors"][case_name] = case_errors
            continue

        record_case(
            case_name,
            imgs,
            img_dir,
            base_obs=base_obs,
            extra={
                "verified_target_config": {k: normalize_config(diag_record).get(k) for k in spec["expected_config"]},
                "verified_target_runtime": {k: diag_record.get(k) for k in spec["expected_runtime"]},
                "unexpected_config_diffs": {},
            },
        )

    args.diag_root.mkdir(parents=True, exist_ok=True)
    if grid_rows:
        grid = Image.new("RGB", (len(DISPLAY_FRAMES) * tile_w, len(grid_rows) * (tile_h + 24)), "#202020")
        for r, row_tiles in enumerate(grid_rows):
            for c, panel in enumerate(row_tiles):
                grid.paste(panel, (c * tile_w, r * (tile_h + 24)))
        grid_path = args.diag_root / "diag_comparison_gemini.jpg"
        grid.save(grid_path, quality=92)
        report["grid_image"] = str(grid_path)

    report_path = args.diag_root / "diag_report_gemini.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved report: {report_path.resolve()}")

    if not report["validation_passed"]:
        print("\n[FAILED] One or more requested diagnosis cases failed strict validation:", file=sys.stderr)
        for name, errs in report["validation_errors"].items():
            print(f"  - {name}: {errs}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
