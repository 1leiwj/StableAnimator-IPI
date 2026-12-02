"""Replay one completed native PoseNet-only run with the training pose renderer."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def write_controls(settings, dest, ordered_frame_files, draw_bodypose, load_points):
    ids, paths = ordered_frame_files(settings["validation_control_folder"])
    rgb_ids, rgb = ordered_frame_files(settings["driving_video_folder"])
    if ids != rgb_ids:
        raise ValueError("Control PNG and RGB frame IDs differ")
    width, height = settings["width"], settings["height"]
    sizes = []
    for path in rgb:
        with Image.open(path) as im:
            sizes.append(im.size)
    points = load_points(settings["pose_data_path"], list(range(len(rgb))), len(rgb), sizes)
    dest.mkdir()
    subset = np.arange(18).reshape(1, 18)
    counts = []
    for i, (p, path) in enumerate(zip(points, paths)):
        canvas = draw_bodypose(np.zeros((height, width, 3), np.uint8), p, subset)
        Image.fromarray(canvas).save(dest / path.name)
        if settings["frame_start"] <= i < settings["frame_end"]:
            with Image.open(path) as im:
                original = np.asarray(im.convert("RGB").resize((width, height)))
            counts.append([(arr.max(axis=2) > 20).mean() for arr in (original, canvas)])
    return np.mean(counts, axis=0)


def comparison_sheet(rgb, previous, current, start, end, output):
    offsets = sorted({0, round((end-start)/3), round(2*(end-start-1)/3), end-start-1})
    size = 192
    sheet = Image.new("RGB", (105 + len(offsets)*size, 22 + 3*size), "#20252b")
    draw = ImageDraw.Draw(sheet)
    for col, offset in enumerate(offsets):
        x = 105 + col*size
        draw.text((x, 3), f"Frame {start+offset}", fill="white")
        rows = (("Source", rgb[start+offset]), ("Previous", previous / f"frame_{offset}.png"),
                ("Training render", current / f"frame_{offset}.png"))
        for i, (label, path) in enumerate(rows):
            y = 22 + i*size
            if not col:
                draw.text((4, y+size//2), label, fill="white")
            with Image.open(path) as im:
                sheet.paste(im.convert("RGB").resize((size,size)), (x,y))
    sheet.save(output, quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose_only", type=Path, help="Previous pose_only result directory, relative to project root")
    args = parser.parse_args()
    previous = args.pose_only.resolve()
    settings = json.loads((previous / "inference_settings.json").read_text(encoding="utf-8"))
    if not settings["no_ipi"] or settings["retarget_pose"] or settings["pose_coordinate_space"] != "normalized":
        parser.error("Select a completed native PoseNet-only run with normalized poses")
    if not Path("inference_latent_ar.py").is_file():
        parser.error("Run this script from the StableAnimator project root")
    sys.path.insert(0, str(Path.cwd()))
    from animation.dataset.animation_dataset_ipi import draw_bodypose_local, load_target_frame_pose
    from inference_latent_ar import ordered_frame_files, run_inference

    result = Path(tempfile.mkdtemp(prefix="pose_only_training_render_", dir=previous.parent))
    controls = result / "control_png"
    coverage = write_controls(settings, controls, ordered_frame_files, draw_bodypose_local, load_target_frame_pose)
    print(f"Pose PNG coverage (max RGB > 20): original {coverage[0]:.2%}, training render {coverage[1]:.2%}", flush=True)
    print(f"Output: {result}", flush=True)
    replay = argparse.Namespace(**dict(settings, validation_control_folder=str(controls), output_dir=str(result)))
    run_inference(replay)
    after = json.loads((result / "inference_settings.json").read_text(encoding="utf-8"))
    different = [k for k in (settings.keys() | after.keys()) - {"validation_control_folder", "output_dir"}
                 if settings.get(k) != after.get(k)]
    if different:
        raise ValueError(f"Run settings differ on {different}; check before comparing")
    _, rgb = ordered_frame_files(settings["driving_video_folder"])
    comparison_sheet(rgb, previous / "animated_images", result / "animated_images", settings["frame_start"],
                     settings["frame_end"], result / "comparison.jpg")
    print(f"Saved {result / 'comparison.jpg'}")


if __name__ == "__main__":
    main()
