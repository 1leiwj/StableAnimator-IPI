"""Read-only audit of local DEC/REC/VEC training datasets (P0-5 aspect ratio & P0-6 face masks)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image


IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def resolve_local_path(raw_path: str, repo_root: Path) -> Path:
    p = Path(raw_path.strip())
    if p.exists():
        return p
    normalized = raw_path.strip().replace("\\", "/")
    marker = "animation_data/"
    if marker in normalized:
        rel = normalized.split(marker, 1)[1]
        candidate = repo_root / "animation_data" / rel
        if candidate.exists():
            return candidate
    return p


def list_images(folder: Path):
    if not folder.is_dir():
        return []
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    def sort_key(path: Path):
        stem = path.stem
        try:
            if stem.startswith("frame_"):
                return (0, int(stem.split("_", 1)[1]), path.name)
            return (0, int(stem), path.name)
        except ValueError:
            return (1, 0, path.name)
    files.sort(key=sort_key)
    return files


def fast_image_size(path: Path):
    """Read (width, height) quickly using PIL lazy header decode."""
    with Image.open(path) as im:
        return im.size


def classify_aspect(w: int, h: int) -> str:
    ratio = w / h
    if abs(ratio - 1.0) <= 0.03:
        return "square (~1:1)"
    if ratio < 1.0:
        return "portrait (W<H)"
    return "landscape (W>H)"


def audit_manifest(name: str, manifest_path: Path, repo_root: Path, mask_sample_per_video: int):
    if not manifest_path.is_file():
        return {"manifest": str(manifest_path), "exists": False}

    raw_lines = [line.strip() for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    unique_lines = list(dict.fromkeys(raw_lines))

    size_counter = Counter()
    aspect_counter = Counter()
    aspect_ratios = []
    frame_counts = []

    present_videos = 0
    missing_videos = 0
    missing_faces_dir = 0
    has_dense133 = 0
    has_dense = 0
    has_no_pose_npy = 0

    mask_stats = Counter()
    mask_means = []
    sample_videos_with_issues = []

    for raw in unique_lines:
        vdir = resolve_local_path(raw, repo_root)
        if not vdir.is_dir():
            missing_videos += 1
            continue
        present_videos += 1

        if (vdir / "poses_dense133.npy").is_file():
            has_dense133 += 1
        elif (vdir / "poses_dense.npy").is_file():
            has_dense += 1
        else:
            has_no_pose_npy += 1

        images = list_images(vdir / "images")
        frame_counts.append(len(images))
        if not images:
            mask_stats["video_no_images"] += 1
            continue

        try:
            w, h = fast_image_size(images[0])
            size_counter[f"{w}x{h}"] += 1
            aspect_counter[classify_aspect(w, h)] += 1
            aspect_ratios.append(round(w / h, 4))
        except Exception:
            size_counter["unreadable"] += 1

        faces_dir = vdir / "faces"
        if not faces_dir.is_dir():
            missing_faces_dir += 1

        # Sample evenly across the video (or inspect all frames if mask_sample_per_video <= 0)
        if mask_sample_per_video > 0 and len(images) > mask_sample_per_video:
            idxs = np.linspace(0, len(images) - 1, mask_sample_per_video, dtype=int).tolist()
            selected = [images[i] for i in idxs]
        else:
            selected = images

        video_issue = Counter()
        for img_path in selected:
            mask_name = img_path.stem + ".png"
            mask_path = faces_dir / mask_name
            if not mask_path.is_file():
                mask_stats["missing_file"] += 1
                video_issue["missing_file"] += 1
                continue
            try:
                with Image.open(mask_path) as m_im:
                    arr = np.asarray(m_im, dtype=np.float32) / 255.0
                if arr.ndim == 3:
                    arr = arr[..., 0]
                m_min = float(arr.min())
                m_max = float(arr.max())
                m_mean = float(arr.mean())
                mask_means.append(m_mean)
                if m_min >= 0.999:
                    mask_stats["all_white"] += 1
                    video_issue["all_white"] += 1
                elif m_max <= 0.001:
                    mask_stats["all_black"] += 1
                elif m_mean >= 0.90:
                    mask_stats["nearly_all_white_ge90pct"] += 1
                    video_issue["nearly_all_white_ge90pct"] += 1
                else:
                    mask_stats["partial_face_mask"] += 1
            except Exception:
                mask_stats["unreadable"] += 1
                video_issue["unreadable"] += 1

        if video_issue and len(sample_videos_with_issues) < 10:
            sample_videos_with_issues.append({"video": vdir.name, "issues": dict(video_issue)})

    total_checked = sum(
        mask_stats[k]
        for k in ("missing_file", "unreadable", "all_white", "nearly_all_white_ge90pct", "all_black", "partial_face_mask")
    )
    fallback_ones = mask_stats["missing_file"] + mask_stats["unreadable"]
    effective_all_white = fallback_ones + mask_stats["all_white"]

    return {
        "name": name,
        "manifest": str(manifest_path),
        "total_manifest_lines": len(raw_lines),
        "unique_videos_in_manifest": len(unique_lines),
        "present_locally": present_videos,
        "missing_locally": missing_videos,
        "pose_npy": {
            "poses_dense133": has_dense133,
            "poses_dense": has_dense,
            "none": has_no_pose_npy,
        },
        "frame_count_summary": {
            "min": int(min(frame_counts)) if frame_counts else None,
            "median": float(np.median(frame_counts)) if frame_counts else None,
            "max": int(max(frame_counts)) if frame_counts else None,
        },
        "aspect_classes": dict(aspect_counter),
        "top_resolutions": size_counter.most_common(15),
        "aspect_ratio_quantiles": (
            {
                "min": float(np.min(aspect_ratios)),
                "p25": float(np.percentile(aspect_ratios, 25)),
                "p50": float(np.percentile(aspect_ratios, 50)),
                "p75": float(np.percentile(aspect_ratios, 75)),
                "max": float(np.max(aspect_ratios)),
            }
            if aspect_ratios
            else None
        ),
        "missing_faces_dir_videos": missing_faces_dir,
        "mask_frames_checked": total_checked,
        "mask_breakdown": dict(mask_stats),
        "mask_rates": (
            {
                "fallback_to_ones_pct": round(100.0 * fallback_ones / total_checked, 2),
                "all_white_file_pct": round(100.0 * mask_stats["all_white"] / total_checked, 2),
                "effective_all_ones_pct": round(100.0 * effective_all_white / total_checked, 2),
                "all_black_pct": round(100.0 * mask_stats["all_black"] / total_checked, 2),
                "partial_face_mask_pct": round(100.0 * mask_stats["partial_face_mask"] / total_checked, 2),
                "mean_mask_coverage_of_readable": round(float(np.mean(mask_means)), 4) if mask_means else None,
            }
            if total_checked > 0
            else None
        ),
        "sample_videos_with_issues": sample_videos_with_issues,
    }


def audit_30008_pair(repo_root: Path):
    dec_dir = repo_root / "animation_data/dec/30008"
    eval_dir = repo_root / "basic_infer/ces/30008"
    result = {"dec_exists": dec_dir.is_dir(), "eval_exists": eval_dir.is_dir()}
    if not (dec_dir.is_dir() and eval_dir.is_dir()):
        return result

    dec_imgs = list_images(dec_dir / "images")
    eval_imgs = list_images(eval_dir / "images")
    dec_faces = list_images(dec_dir / "faces")
    result["dec_num_images"] = len(dec_imgs)
    result["eval_num_images"] = len(eval_imgs)
    result["dec_num_faces"] = len(dec_faces)
    if dec_imgs:
        result["dec_resolution"] = list(fast_image_size(dec_imgs[0]))
    if eval_imgs:
        result["eval_resolution"] = list(fast_image_size(eval_imgs[0]))

    checks = []
    for idx in (0, 60, 68, 79):
        dec_p = dec_dir / "images" / f"frame_{idx}.png"
        eval_p = eval_dir / "images" / f"frame_{idx}.png"
        face_p = dec_dir / "faces" / f"frame_{idx}.png"
        item = {"index": idx, "dec_exists": dec_p.is_file(), "eval_exists": eval_p.is_file(), "face_exists": face_p.is_file()}
        if dec_p.is_file() and eval_p.is_file():
            a = np.asarray(Image.open(dec_p).convert("RGB"))
            b = np.asarray(Image.open(eval_p).convert("RGB"))
            item["exact_rgb_match"] = bool(np.array_equal(a, b))
            item["shapes"] = [list(a.shape), list(b.shape)]
        if face_p.is_file():
            m = np.asarray(Image.open(face_p), dtype=np.float32) / 255.0
            item["face_mask_min_max_mean"] = [round(float(m.min()), 4), round(float(m.max()), 4), round(float(m.mean()), 4)]
        checks.append(item)
    result["frame_checks"] = checks
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-sample-per-video", type=int, default=8,
                        help="Frames sampled per video for face mask inspection (0 = check all frames).")
    parser.add_argument("--output", type=Path, default=Path("basic_infer/dec_data_audit_gemini.json"))
    args = parser.parse_args()

    repo_root = Path.cwd()
    manifests = [
        ("DEC", repo_root / "animation_data/video_dec_path.txt"),
        ("REC", repo_root / "animation_data/diaosu_rec.txt"),
        ("VEC", repo_root / "animation_data/diaosu_vec.txt"),
    ]
    summary = {
        "mask_sample_per_video": args.mask_sample_per_video,
        "datasets": [audit_manifest(name, path, repo_root, args.mask_sample_per_video) for name, path in manifests],
        "dec_30008_vs_eval": audit_30008_pair(repo_root),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved audit report to {args.output.resolve()}")


if __name__ == "__main__":
    main()
