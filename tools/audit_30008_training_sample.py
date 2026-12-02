"""Inspect DEC/30008 using the dataset implementation shipped with the sleeve pilot."""
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import zipfile

import cv2
import numpy as np
import torch


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def rgb_tensor_to_bgr(tensor):
    rgb = ((tensor.detach().cpu().numpy().transpose(1, 2, 0) + 1) * 127.5).round()
    return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def tile(image, label, size=200):
    view = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    view = cv2.copyMakeBorder(view, 24, 0, 0, 1, cv2.BORDER_CONSTANT, value=(35, 35, 35))
    cv2.putText(view, label, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def main():
    package = Path("StableAnimator-sleeve-loss-pilot.pyz").resolve(strict=True)
    manifest = Path("animation_data/video_dec_path.txt")
    with zipfile.ZipFile(package) as z:
        source = z.read("branch_dataset.py")
    # Add provenance to the returned dict; keep all sampling, decoding and transforms intact.
    marker = "        return sample"
    code = source.decode()
    if code.splitlines().count(marker) != 1:
        raise ValueError("Unexpected pilot dataset version; cannot attach frame metadata")
    code = code.replace(marker, '        sample["audit_ids"] = (reference_frame_idx, batch_index)\n' + marker)
    sys.path.insert(0, str(package))  # texture_reference comes from the same archive
    namespace = {"__name__": "pilot_dataset_audit"}
    exec(compile(code, "pilot/branch_dataset.py", "exec"), namespace)
    dataset = namespace["LargeScaleAnimationVideos"](
        "./animation_data", str(manifest), 512, 512, 14, 4, target_frame_pose=True)
    dataset.texture_reference = True
    matches = [i for i, path in enumerate(dataset.video_files) if Path(path).name == "30008"]
    if not matches or len({dataset.video_files[i] for i in matches}) != 1:
        raise ValueError(f"Expected one distinct DEC/30008 path in {manifest}")
    idx = matches[0]
    folder = Path(dataset.video_files[idx]) / "images"
    names = dataset.find_frames_list(str(folder))
    if not names:
        raise ValueError(f"No source frames in {folder}")
    parent = Path("basic_infer/30008_training_sample_audit")
    parent.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="run_", dir=parent))
    report = dict(source=str(folder), frames=len(names), manifest=str(manifest),
                  loader_sha256=hashlib.sha256(source).hexdigest(), samples=[], same_index=[])
    # Stratify by the first random draw of this exact loader, then call it normally.
    last = max(0, len(names) - 53)
    for number, target in enumerate(dict.fromkeys((0, min(44, last), last)), 1):
        seed = next(s for s in range(1000000) if random.Random(s).randint(0, last) == target)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        sample = dataset[idx]
        ref, ids = sample["audit_ids"]
        assert ids[0] == target and len(ids) == 14
        ref_im = rgb_tensor_to_bgr(sample["reference_image"])
        base = dest / f"window_{number}"
        base.mkdir()
        save(base / "reference.png", ref_im)
        originals, overlays = [], []
        for j, frame_id in enumerate(ids):
            rgb = rgb_tensor_to_bgr(sample["pixel_values"][j])
            pose = rgb_tensor_to_bgr(sample["pose_pixels"][j])
            vis = rgb.copy()
            mask = pose.max(axis=2) > 0
            vis[mask] = (.25 * rgb[mask] + .75 * pose[mask]).astype(np.uint8)
            save(base / f"target_{frame_id:04}.png", rgb)
            save(base / f"pose_{frame_id:04}.png", pose)
            originals.append(tile(rgb, f"target {frame_id}"))
            overlays.append(tile(vis, f"pose {frame_id}"))
        rows = [np.hstack([tile(ref_im, f"ref {ref}"), *originals[:7]]),
                np.hstack([tile(ref_im, f"ref {ref}"), *overlays[:7]]),
                np.hstack([tile(ref_im, f"ref {ref}"), *originals[7:]]),
                np.hstack([tile(ref_im, f"ref {ref}"), *overlays[7:]])]
        save(dest / f"window_{number}.jpg", np.vstack(rows))
        report["samples"].append(dict(window=number, seed=seed, reference=names[ref],
                                      target_files=[names[i] for i in ids],
                                      texture_reference_used=bool(sample["texture_reference_used"])))
    rows = []
    for i in (60, 68, 79):
        test = cv2.imread(f"basic_infer/ces/30008/images/frame_{i}.png")
        train = cv2.imread(str(folder / names[i])) if i < len(names) else None
        ok = train is not None and test is not None
        report["same_index"].append(dict(index=i, dec_file=names[i] if i < len(names) else None,
                                         exact_decoded_rgb_match=bool(np.array_equal(train, test)) if ok else None))
        if ok:
            rows.append(np.hstack([tile(train, f"DEC index {i}", 320), tile(test, f"evaluation {i}", 320)]))
    if rows:
        save(dest / "dec_vs_evaluation.jpg", np.vstack(rows))
    (dest / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DEC/evaluation decoded pixel matches:", report["same_index"])
    print("Saved:", dest.resolve())


if __name__ == "__main__":
    main()
