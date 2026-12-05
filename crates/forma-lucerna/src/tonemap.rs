//! Display transform: exposure + AgX, matched to Blender's OCIO "AgX" view (Blender 4+ default).
//!
//! Pipeline (Rec.709 scene-linear in, sRGB display out), as in Blender's config:
//! Rec.709 → Rec.2020, AgX inset matrix, log2 encoding over [-12.47393, +4.026069] EV,
//! per-channel tone curve, AgX outset matrix, 2.4 display EOTF, Rec.2020 → Rec.709, sRGB OETF.
//!
//! The tone curve of every Blender look is *measured* from Blender 5.3 itself (grey ramp,
//! 16-bit) and stored as 129-knot tables (`agx_looks.rs`), with a per-look saturation fitted
//! on a 120-patch colour chart. Mean error vs Blender: 1.5–2.0 8-bit levels per look; larger
//! deviations only for near-pure primaries, where Blender's LUT adds gamut compression.

use crate::math::V3;

#[path = "agx_looks.rs"]
mod agx_looks;

/// Linear Rec.709 → linear Rec.2020.
const REC709_TO_2020: [[f32; 3]; 3] = [[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]];
/// Linear Rec.2020 → linear Rec.709 (inverse of the above).
const REC2020_TO_709: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_86],
    [-0.124_550_5, 1.132_899_9, -0.008_349_42],
    [-0.018_150_76, -0.100_578_9, 1.118_729_7],
];
// AgX inset/outset (Blender config; rows).
const AGX_IN: [[f32; 3]; 3] = [
    [0.856_627_15, 0.095_121_24, 0.048_251_606],
    [0.137_318_97, 0.761_242, 0.101_439_04],
    [0.111_898_21, 0.076_799_42, 0.811_302_4],
];
const AGX_OUT: [[f32; 3]; 3] = [
    [1.127_100_6, -0.110_606_64, -0.016_493_94],
    [-0.141_329_76, 1.157_823_7, -0.016_493_94],
    [-0.141_329_76, -0.110_606_64, 1.251_936_4],
];
const MIN_EV: f32 = -12.473_93;
const MAX_EV: f32 = 4.026_069;

#[inline]
fn mul(m: &[[f32; 3]; 3], v: V3) -> V3 {
    V3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

/// `(saturation, curve)` for a Blender look name (`"medium_high_contrast"`, `"AgX - Punchy"`, …).
fn look_curve(look: &str) -> (f32, &'static [f32; 129], bool) {
    let key = look.trim().to_lowercase().replace("agx - ", "").replace([' ', '-'], "_");
    let grey = matches!(key.as_str(), "greyscale" | "grayscale");
    let key = if grey || key.is_empty() { "none" } else { key.as_str() };
    let found = agx_looks::LOOKS.iter().find(|(n, _, _)| *n == key).unwrap_or(&agx_looks::LOOKS[0]);
    (found.1, &found.2, grey)
}

#[inline]
fn curve(c: &[f32; 129], x: f32) -> f32 {
    let f = x.clamp(0.0, 1.0) * 128.0;
    let i = (f as usize).min(127);
    let t = f - i as f32;
    c[i] + (c[i + 1] - c[i]) * t
}

#[inline]
fn srgb_oetf(x: f32) -> f32 {
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Map scene-linear Rec.709 radiance to display-encoded sRGB `0..=1` (Blender AgX + look).
pub fn agx(c: V3, exposure: f32, look: &str) -> V3 {
    let (sat, cur, grey) = look_curve(look);
    let mut c = (c * 2f32.powf(exposure)).max(V3::ZERO);
    if grey {
        c = V3::splat(c.lum());
    }
    let v = mul(&AGX_IN, mul(&REC709_TO_2020, c)).map(|x| {
        let l = x.max(1e-10).log2();
        curve(cur, (l - MIN_EV) / (MAX_EV - MIN_EV))
    });
    let v = if (sat - 1.0).abs() > 1e-6 {
        let y = v.lum();
        V3::splat(y) + (v - V3::splat(y)) * sat
    } else {
        v
    };
    let v = mul(&AGX_OUT, v).map(|x| x.max(0.0).powf(2.4));
    mul(&REC2020_TO_709, v).map(|x| srgb_oetf(x.clamp(0.0, 1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agx_is_monotonic_and_bounded() {
        let mut prev = -1.0;
        for i in 0..200 {
            let x = 2f32.powf(i as f32 * 0.1 - 12.0);
            let y = agx(V3::splat(x), 0.0, "none").y;
            assert!((0.0..=1.0).contains(&y));
            assert!(y >= prev - 1e-5, "x={x} y={y} prev={prev}");
            prev = y;
        }
        // Mid-grey 0.18 maps to roughly mid display value.
        let g = agx(V3::splat(0.18), 0.0, "none").y;
        assert!((0.4..0.6).contains(&g), "mid grey -> {g}");
    }

    #[test]
    fn matches_blender_reference_values() {
        // Display values printed by Blender 5.3 (AgX, Medium High Contrast) for linear inputs.
        let cases = [
            (V3::splat(2f32.powi(-6)), [17.0, 17.0, 17.0]),
            (V3::splat(0.125), [94.0, 94.0, 94.0]),
            (V3::splat(1.0), [208.0, 208.0, 208.0]),
            (V3::new(0.45, 0.22, 0.09) * (0.125 / 0.2577), [128.0, 82.0, 38.0]),
            (V3::new(0.28, 0.45, 1.0) * (0.5 / 0.4536), [161.0, 181.0, 215.0]),
        ];
        for (lin, want) in cases {
            let v = agx(lin, 0.0, "medium_high_contrast");
            let got = [v.x * 255.0, v.y * 255.0, v.z * 255.0];
            // Greys follow the measured curve exactly; saturated colours are within ~10 levels.
            let tol = if lin.x == lin.y && lin.y == lin.z { 3.0 } else { 10.0 };
            for k in 0..3 {
                assert!((got[k] - want[k]).abs() <= tol, "{lin:?}: got {got:?} want {want:?}");
            }
        }
    }
}
