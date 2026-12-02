"""Compare source RGB, deterministic VAE reconstruction and saved portrait runs on 30006."""
import argparse
import json
from pathlib import Path


def portrait_run(folder, step):
    for marker in sorted(folder.glob("attempt_*/complete")):
        run = marker.parent
        record = json.loads((run / "inference_settings.json").read_text(encoding="utf-8"))
        if (record["frame_start"], record["frame_end"], record["width"], record["height"],
                record["decode_chunk_size"], record["ipi_mode"]) == (84, 104, 512, 768, 4, "legacy") and (
                Path(record["unet_model_name_or_path"]).name == f"unet-{step}.pth"):
            return run
    raise FileNotFoundError(f"No matching portrait run under {folder}")


def main():
    import numpy as np
    import torch
    from diffusers import AutoencoderKLTemporalDecoder
    from PIL import Image, ImageDraw

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("animation_data/cec/30006/images"))
    parser.add_argument("--output", type=Path, default=Path("basic_infer/30006_texture_check"))
    args = parser.parse_args()
    base = Path("basic_infer")
    runs = {
        "18500": portrait_run(base / "30006_official_fresh20k_step18500/parameter_sweep/portrait", 18500),
        "32000": portrait_run(base / "30006_parameter_sweep/Animation_official_legacy_ipi_from20000_limb32k/step32000/portrait", 32000),
    }
    def load(path):
        with Image.open(path) as image:
            return image.convert("RGB")

    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        "checkpoints/stable-video-diffusion-img2vid-xt", subfolder="vae", local_files_only=True
    ).to(device="cuda", dtype=torch.float32).eval()
    args.output.mkdir(exist_ok=True, parents=True)
    # Source frames 99 and 103 are the last frames of their respective 4-frame
    # decode chunks in the original [84,104) run. Keep those exact neighbours.
    for start in (96, 100):
        frame = start + 3
        source = [load(args.source / f"frame_{i}.png").resize((512, 768)) for i in range(start, frame+1)]
        x = torch.from_numpy(np.stack([np.asarray(im) for im in source])).permute(0,3,1,2)
        with torch.inference_mode():
            z = vae.encode(x.to("cuda", torch.float32) / 127.5 - 1).latent_dist.mode()
            y = vae.decode(z, num_frames=4).sample[-1]
            rgb = (y.clamp(-1,1).permute(1,2,0).add(1).mul(127.5).round().byte().cpu().numpy())
        images = {"Source": source[-1], "VAE": Image.fromarray(rgb)}
        for label, folder in runs.items():
            images[label] = load(folder / "animated_images" / f"frame_{frame-84}.png")
        sheet = Image.new("RGB", (4*256, 24+384+256), "#202020")
        draw = ImageDraw.Draw(sheet)
        for col, (label, im) in enumerate(images.items()):
            left = col * 256
            draw.text((left+4, 5), f"{label}   frame {frame}", fill="white")
            sheet.paste(im.resize((256,384)), (left,24))
            sheet.paste(im.crop((128,288,384,544)), (left,408))
        dest = args.output / f"texture_frame_{frame}.png"
        sheet.save(dest)
        print(dest, flush=True)


if __name__ == "__main__":
    main()
