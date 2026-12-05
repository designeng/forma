//! Material texture maps: decoded once per render, sampled bilinearly with REPEAT wrapping
//! (the glTF sampler Forma exports), using glTF UV conventions (`v` runs down the image).
//!
//! Colour maps are converted sRGB → linear per texel *before* filtering (as GPUs and Cycles
//! do); data maps (normal, roughness) are sampled linearly.

use crate::image::Image8;
use crate::math::{srgb_to_linear, V3};

#[derive(Debug, Clone)]
pub struct Texture {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    data: Vec<u8>,
}

/// How a map's bytes are interpreted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Encoding {
    Srgb,
    Linear,
}

impl Texture {
    pub fn new(img: Image8) -> Self {
        Self { width: img.width.max(1), height: img.height.max(1), channels: img.channels.max(1), data: img.data }
    }

    /// RGB of one texel as 0..=1 values (grey maps are replicated).
    #[inline]
    fn texel(&self, x: usize, y: usize, lut: &[f32; 256]) -> V3 {
        let i = (y * self.width + x) * self.channels;
        let d = &self.data;
        if self.channels < 3 {
            V3::splat(lut[d[i] as usize])
        } else {
            V3::new(lut[d[i] as usize], lut[d[i + 1] as usize], lut[d[i + 2] as usize])
        }
    }

    /// Bilinear REPEAT sample at glTF UV `(u, v)`.
    pub fn sample(&self, u: f32, v: f32, lut: &[f32; 256]) -> V3 {
        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        let (x0f, y0f) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0f, fy - y0f);
        let wrap = |i: f32, n: usize| -> usize {
            let n_i = n as i64;
            let r = (i as i64).rem_euclid(n_i);
            r as usize
        };
        if !(x0f.is_finite() && y0f.is_finite()) {
            return self.texel(0, 0, lut);
        }
        let (x0, y0) = (wrap(x0f, self.width), wrap(y0f, self.height));
        let (x1, y1) = ((x0 + 1) % self.width, (y0 + 1) % self.height);
        let a = self.texel(x0, y0, lut) * (1.0 - tx) + self.texel(x1, y0, lut) * tx;
        let b = self.texel(x0, y1, lut) * (1.0 - tx) + self.texel(x1, y1, lut) * tx;
        a * (1.0 - ty) + b * ty
    }
}

/// Lookup tables for byte → float decoding.
pub struct Luts {
    pub srgb: [f32; 256],
    pub linear: [f32; 256],
}

impl Luts {
    pub fn new() -> Self {
        let mut srgb = [0f32; 256];
        let mut linear = [0f32; 256];
        for i in 0..256 {
            srgb[i] = srgb_to_linear(i as f32 / 255.0);
            linear[i] = i as f32 / 255.0;
        }
        Self { srgb, linear }
    }

    pub fn get(&self, e: Encoding) -> &[f32; 256] {
        match e {
            Encoding::Srgb => &self.srgb,
            Encoding::Linear => &self.linear,
        }
    }
}

impl Default for Luts {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_wraps_and_interpolates() {
        // 2x1 image: black, white (grey channel).
        let t = Texture::new(Image8 { width: 2, height: 1, channels: 1, data: vec![0, 255] });
        let l = Luts::new();
        // Texel centres.
        assert!((t.sample(0.25, 0.5, &l.linear).x - 0.0).abs() < 1e-6);
        assert!((t.sample(0.75, 0.5, &l.linear).x - 1.0).abs() < 1e-6);
        // Halfway between centres, and across the wrap seam.
        assert!((t.sample(0.5, 0.5, &l.linear).x - 0.5).abs() < 1e-6);
        assert!((t.sample(1.0, 0.5, &l.linear).x - 0.5).abs() < 1e-6);
        assert!((t.sample(-3.75, 0.5, &l.linear).x - 0.0).abs() < 1e-6);
    }
}
