//! Display transform: exposure + AgX (Blender's default view transform since 4.0).
//!
//! Uses the analytic AgX fit by B. Wrensch (sigmoid polynomial in log2 space); Blender's
//! named looks are approximated by a contrast curve around mid-grey plus saturation.

use crate::math::V3;

// AgX inset/outset matrices (rows), Rec.709 linear in.
const AGX_IN: [[f32; 3]; 3] = [
    [0.842_479_06, 0.078_433_6, 0.079_223_745],
    [0.042_328_242, 0.878_468_6, 0.079_166_13],
    [0.042_375_654, 0.078_433_6, 0.879_143],
];
const AGX_OUT: [[f32; 3]; 3] = [
    [1.196_879, -0.098_020_88, -0.099_029_74],
    [-0.052_896_85, 1.151_903_1, -0.098_961_18],
    [-0.052_971_635, -0.098_043_45, 1.151_073_7],
];
const MIN_EV: f32 = -12.473_931;
const MAX_EV: f32 = 4.026_069;

#[inline]
fn mul(m: &[[f32; 3]; 3], v: V3) -> V3 {
    V3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.002_32
}

/// Look parameters `(contrast, saturation)`.
fn look_params(look: &str) -> (f32, f32) {
    match look.trim().to_lowercase().replace([' ', '-'], "_").as_str() {
        "very_low_contrast" => (0.70, 0.95),
        "low_contrast" => (0.80, 0.97),
        "medium_low_contrast" => (0.90, 1.0),
        "medium_high_contrast" => (1.10, 1.03),
        "high_contrast" => (1.25, 1.05),
        "very_high_contrast" => (1.40, 1.08),
        "punchy" => (1.20, 1.40),
        "greyscale" | "grayscale" => (1.0, 0.0),
        _ => (1.0, 1.0),
    }
}

#[inline]
fn contrast(x: f32, c: f32) -> f32 {
    const P: f32 = 0.5;
    let x = x.clamp(0.0, 1.0);
    if x < P {
        P * (x / P).powf(c)
    } else {
        1.0 - (1.0 - P) * ((1.0 - x) / (1.0 - P)).powf(c)
    }
}

/// Map scene-linear Rec.709 radiance to display-encoded sRGB `0..=1`.
pub fn agx(c: V3, exposure: f32, look: &str) -> V3 {
    let (con, sat) = look_params(look);
    let c = (c * 2f32.powf(exposure)).max(V3::ZERO);
    let v = mul(&AGX_IN, c).map(|x| {
        let l = x.max(1e-10).log2().clamp(MIN_EV, MAX_EV);
        sigmoid((l - MIN_EV) / (MAX_EV - MIN_EV))
    });
    let v = if (con - 1.0).abs() > 1e-6 { v.map(|x| contrast(x, con)) } else { v };
    let v = if (sat - 1.0).abs() > 1e-6 {
        let y = v.lum();
        V3::splat(y) + (v - V3::splat(y)) * sat
    } else {
        v
    };
    mul(&AGX_OUT, v).map(|x| x.clamp(0.0, 1.0))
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
}
