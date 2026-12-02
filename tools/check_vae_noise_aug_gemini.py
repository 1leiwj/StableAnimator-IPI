"""Compare deterministic VAE roundtrip reconstructions under reference noise_aug = 0 / 0.02 / 0.04.

Uses the exact same reference image and the exact same unit Gaussian noise sample scaled by each level,
so texture degradation from noise_aug can be isolated cleanly before changing training hyperparameters.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch


def laplacian_variance(rgb_uint8: np.ndarray) -> float:
    gray = rgb_uint8.astype(np.float32).mean(axis=2)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def main():
    from diffusers import AutoencoderKLTemporalDecoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("basic_infer/ces/30008/images/frame_0.png"))
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512,
                        help="512 matches current training resolution; pass 768 to test portrait resolution.")
    parser.add_argument("--noise-levels", type=float, nargs="+", default=[0.0, 0.02, 0.04])
    parser.add_argument("--seed", type=int, default=23123134)
    parser.add_argument("--vae-root", type=Path, default=Path("checkpoints/stable-video-diffusion-img2vid-xt"))
    parser.add_argument("--output", type=Path, default=Path("basic_infer/vae_noise_aug_check_gemini"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        str(args.vae_root), subfolder="vae", local_files_only=True
    ).to(device=device, dtype=torch.float32).eval()

    with Image.open(args.image) as im:
        src_pil = im.convert("RGB").resize((args.width, args.height))
    src_np = np.asarray(src_pil, dtype=np.uint8)
    x_clean = torch.from_numpy(src_np).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 127.5 - 1.0

    gen = torch.Generator(device=device).manual_seed(args.seed)
    unit_noise = torch.randn(x_clean.shape, generator=gen, device=device, dtype=torch.float32)

    panels = [("Source", src_pil)]
    metrics = {
        "image": str(args.image),
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "source_laplacian_var": round(laplacian_variance(src_np), 3),
        "levels": [],
    }
    clean_recon_np = None

    with torch.inference_mode():
        for level in args.noise_levels:
            x_noisy = x_clean + float(level) * unit_noise
            z = vae.encode(x_noisy).latent_dist.mode()
            y = vae.decode(z, num_frames=1).sample[0]
            recon_np = y.clamp(-1, 1).permute(1, 2, 0).add(1).mul(127.5).round().byte().cpu().numpy()
            if level == 0.0 and clean_recon_np is None:
                clean_recon_np = recon_np
            panels.append((f"noise={level:g}", Image.fromarray(recon_np)))
            lap_v = laplacian_variance(recon_np)
            entry = {
                "noise_aug": float(level),
                "psnr_vs_source": round(psnr(src_np, recon_np), 3),
                "mae_vs_source": round(float(np.mean(np.abs(src_np.astype(np.float32) - recon_np.astype(np.float32)))), 3),
                "laplacian_var": round(lap_v, 3),
                "laplacian_ratio_vs_source": round(lap_v / max(metrics["source_laplacian_var"], 1e-9), 4),
            }
            if clean_recon_np is not None:
                entry["psnr_vs_noise0"] = round(psnr(clean_recon_np, recon_np), 3) if level != 0.0 else None
            metrics["levels"].append(entry)

    # Build sheet: row 1 full view, row 2 upper/head crop, row 3 mid-body/robe crop
    col_w = 256
    full_h = int(round(col_w * args.height / args.width))
    crop_h = 256
    head_box = (int(args.width * 0.25), int(args.height * 0.02), int(args.width * 0.75), int(args.height * 0.35))
    body_box = (int(args.width * 0.25), int(args.height * 0.35), int(args.width * 0.75), int(args.height * 0.75))

    sheet = Image.new("RGB", (len(panels) * col_w, 24 + full_h + 2 * crop_h), "#202020")
    draw = ImageDraw.Draw(sheet)
    for col, (label, im) in enumerate(panels):
        left = col * col_w
        draw.text((left + 6, 5), label, fill="white")
        sheet.paste(im.resize((col_w, full_h)), (left, 24))
        sheet.paste(im.crop(head_box).resize((col_w, crop_h)), (left, 24 + full_h))
        sheet.paste(im.crop(body_box).resize((col_w, crop_h)), (left, 24 + full_h + crop_h))

    args.output.mkdir(parents=True, exist_ok=True)
    stem = f"{args.image.parent.parent.name}_{args.image.stem}_{args.width}x{args.height}"
    sheet_path = args.output / f"{stem}_noise_aug.png"
    metrics_path = args.output / f"{stem}_metrics.json"
    sheet.save(sheet_path)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved sheet: {sheet_path.resolve()}")


if __name__ == "__main__":
    main()
