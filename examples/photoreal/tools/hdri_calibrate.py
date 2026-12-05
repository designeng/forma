# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Measure an equirectangular Radiance .hdr: horizontal illuminance, sun direction and the
`strength` that scales it to a target illuminance (physically consistent with Forma's sky).

    uv run tools/hdri_calibrate.py assets/hdri/garden_nook.hdr [--target-lux 80000]

Illuminance uses Forma/Blender's convention: radiance values are W/(m^2 sr) of a 555 nm-
equivalent, so lux = 683 * E_horizontal. The physical sky at sun_elev 30 gives ~70-80 klx.
Also prints the azimuth (CCW from +X, Forma convention, for rotation=0) and elevation of the
brightest region so the HDRI sun can be aligned with the room's windows via env(rotation=).
"""
import argparse
import re

import numpy as np


def read_hdr(path):
    with open(path, "rb") as f:
        data = f.read()
    end = data.index(b"\n\n") + 2
    m = re.search(rb"-Y (\d+) \+X (\d+)\n", data[end:end + 64])
    h, w = int(m.group(1)), int(m.group(2))
    p = end + m.end()
    img = np.zeros((h, w, 4), np.uint8)
    buf = np.frombuffer(data, np.uint8)
    for y in range(h):
        if buf[p] == 2 and buf[p + 1] == 2:  # new RLE scanline
            p += 4
            for c in range(4):
                x = 0
                while x < w:
                    n = int(buf[p]); p += 1
                    if n > 128:
                        n -= 128
                        img[y, x:x + n, c] = buf[p]; p += 1
                    else:
                        img[y, x:x + n, c] = buf[p:p + n]; p += n
                    x += n
        else:
            img[y] = buf[p:p + 4 * w].reshape(w, 4); p += 4 * w
    e = img[..., 3].astype(np.int32)
    scale = np.where(e > 0, np.ldexp(1.0, e - 136), 0.0)
    return img[..., :3] * scale[..., None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hdr")
    ap.add_argument("--target-lux", type=float, default=80000.0)
    a = ap.parse_args()
    rgb = read_hdr(a.hdr)
    h, w = rgb.shape[:2]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    theta = (np.arange(h) + 0.5) / h * np.pi            # from zenith
    phi_u = (np.arange(w) + 0.5) / w                     # image u
    dom = (np.pi / h) * (2 * np.pi / w) * np.sin(theta)  # solid angle per texel
    cos_z = np.cos(theta)
    e_h = float((lum * (np.maximum(cos_z, 0) * dom)[:, None]).sum())
    lux = 683.0 * e_h
    # Brightest 0.01 % = sun.
    thr = np.percentile(lum, 99.99)
    ys, xs = np.nonzero(lum >= thr)
    wts = lum[ys, xs]
    sy, sx = np.average(ys, weights=wts), np.average(xs, weights=wts)
    elev = 90 - (sy + 0.5) / h * 180
    # Blender equirect: u = 0.5 - atan2(y, x) / 2pi  ->  azimuth = (0.5 - u) * 360 (CCW from +X)
    az = ((0.5 - (sx + 0.5) / w) * 360) % 360
    sun_share = float((lum * (np.maximum(cos_z, 0) * dom)[:, None] * (lum >= thr)).sum()) / max(e_h, 1e-9)
    print(f"{a.hdr}: {w}x{h}  E_h={e_h:.2f} W/m2 = {lux:,.0f} lx  peak={lum.max():.0f}")
    print(f"sun: elevation={elev:.1f} deg  azimuth={az:.1f} deg (CCW from +X at rotation=0)  share of E_h={sun_share*100:.0f}%")
    print(f"strength for {a.target_lux:,.0f} lx: {a.target_lux / max(lux, 1e-9):.3f}")


if __name__ == "__main__":
    main()
