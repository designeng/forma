# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow", "scikit-image"]
# ///
"""Objective image-quality metrics for the photoreal benchmark.

    uv run tools/metrics.py --ref results/reference/cycles_2048spp.png img1.png img2.png ...
    uv run tools/metrics.py --json out.json --heatmap-dir results/heatmaps --ref REF imgs...

Per image (no reference needed):
  lum        mean display luma (0..1)            clip_hi / clip_lo  % pixels blown (>=254) / crushed (<=3)
  dr_stops   dynamic range, log2(p99.5 / p0.5) of linearised luma
  wb_a/wb_b  CIELAB a*/b* of the neutral white-wall ROIs (0 = neutral, b*>0 warm)
  noise      std of the high-pass residual (image - Gaussian(sigma 1.5)) on flat ROIs, in 8-bit levels
  detail     variance of the Laplacian on textured ROIs (texture sharpness)
Against the reference (same camera, same geometry):
  psnr, ssim (luma), dE / dE95  mean and 95th-percentile CIEDE2000 colour difference,
  detail_ratio  detail / reference detail (1 = same texture sharpness, <1 = blurred)

ROIs are fractions of the frame (resolution independent), defined for the benchmark's
`main` camera in tools/rois_living_room.json.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage  # scikit-image depends on scipy
from skimage import color as skcolor
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path, size=None):
    im = Image.open(path).convert("RGB")
    if size and im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im).astype(np.float64) / 255.0


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def luma(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def roi(a, r):
    h, w = a.shape[:2]
    x0, y0, x1, y1 = r
    return a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def metrics(img, rois, ref=None):
    y = luma(img)
    lin = luma(srgb_to_linear(img))
    out = {
        "lum": float(y.mean()),
        "clip_hi": float((img.max(axis=2) >= 254 / 255).mean() * 100),
        "clip_lo": float((y <= 3 / 255).mean() * 100),
        "dr_stops": float(np.log2(np.percentile(lin, 99.5) / max(np.percentile(lin, 0.5), 1e-5))),
    }
    lab = skcolor.rgb2lab(img)
    neutral = [roi(lab, r) for r in rois.get("neutral", {}).values()]
    if neutral:
        out["wb_a"] = float(np.mean([n[..., 1].mean() for n in neutral]))
        out["wb_b"] = float(np.mean([n[..., 2].mean() for n in neutral]))
    y8 = y * 255
    flat = []
    for r in rois.get("flat", {}).values():
        patch = roi(y8, r)
        flat.append(float((patch - ndimage.gaussian_filter(patch, 1.5)).std()))
    out["noise"] = float(np.mean(flat)) if flat else float("nan")
    det = [float(ndimage.laplace(roi(y, r)).var() * 1e4) for r in rois.get("textured", {}).values()]
    out["detail"] = float(np.mean(det)) if det else float("nan")
    if ref is not None:
        yr = luma(ref)
        out["psnr"] = float(peak_signal_noise_ratio(ref, img, data_range=1.0))
        out["ssim"] = float(structural_similarity(yr, y, data_range=1.0))
        de = skcolor.deltaE_ciede2000(skcolor.rgb2lab(ref), lab)
        out["dE"] = float(de.mean())
        out["dE95"] = float(np.percentile(de, 95))
        dref = [float(ndimage.laplace(roi(yr, r)).var() * 1e4) for r in rois.get("textured", {}).values()]
        out["detail_ratio"] = float(np.mean(det) / max(np.mean(dref), 1e-9)) if det else float("nan")
        out["_de_map"] = de
    return out


def heatmap(de, path, vmax=10.0):
    t = np.clip(de / vmax, 0, 1)
    # Perceptual dark-to-bright ramp (black -> purple -> orange -> yellow).
    stops = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]]) / 255.0
    x = t * (len(stops) - 1)
    i = np.clip(x.astype(int), 0, len(stops) - 2)
    f = (x - i)[..., None]
    rgb = stops[i] * (1 - f) + stops[i + 1] * f
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--ref")
    ap.add_argument("--rois", default=os.path.join(HERE, "rois_living_room.json"))
    ap.add_argument("--json")
    ap.add_argument("--heatmap-dir")
    a = ap.parse_args()
    rois = json.load(open(a.rois))
    ref = load(a.ref) if a.ref else None
    size = (ref.shape[1], ref.shape[0]) if ref is not None else None
    rows = {}
    for p in a.images:
        m = metrics(load(p, size), rois, ref)
        de = m.pop("_de_map", None)
        if de is not None and a.heatmap_dir:
            os.makedirs(a.heatmap_dir, exist_ok=True)
            heatmap(de, os.path.join(a.heatmap_dir, os.path.splitext(os.path.basename(p))[0] + ".dE.png"))
        rows[p] = m
    cols = ["lum", "clip_hi", "clip_lo", "dr_stops", "wb_a", "wb_b", "noise", "detail"]
    if ref is not None:
        cols += ["psnr", "ssim", "dE", "dE95", "detail_ratio"]
    width = max(len(os.path.basename(p)) for p in rows)
    print(f"{'image':{width}s} " + " ".join(f"{c:>8s}" for c in cols))
    for p, m in rows.items():
        print(f"{os.path.basename(p):{width}s} " + " ".join(f"{m.get(c, float('nan')):8.3f}" for c in cols))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
