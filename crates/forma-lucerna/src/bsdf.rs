//! Compact principled BSDF: Lambert diffuse + GGX (Trowbridge–Reitz) microfacet specular
//! with height-correlated Smith masking and visible-normal (VNDF) sampling.
//!
//! All directions are in the local shading frame (normal = +Z); `wo` points away from the surface.

use crate::math::{cosine_hemisphere, V3, INV_PI, PI};

/// Material parameters resolved for shading (linear RGB).
#[derive(Debug, Clone, Copy)]
pub struct Surface {
    pub base: V3,
    /// Diffuse lobe weight `(1 - metallic) * (1 - transmission)`.
    pub diffuse_w: f32,
    /// Normal-incidence specular reflectance.
    pub f0: V3,
    /// GGX alpha (`roughness²`, clamped).
    pub alpha: f32,
}

/// Minimum GGX alpha: keeps near-mirror finishes stable in `f32`.
pub const MIN_ALPHA: f32 = 2e-3;

impl Surface {
    #[inline]
    fn fresnel(&self, cos: f32) -> V3 {
        let m = (1.0 - cos).clamp(0.0, 1.0);
        let m5 = m * m * m * m * m;
        self.f0 + (V3::ONE - self.f0) * m5
    }

    #[inline]
    fn d(&self, h: V3) -> f32 {
        let a2 = self.alpha * self.alpha;
        let c = h.z * h.z * (a2 - 1.0) + 1.0;
        a2 / (PI * c * c)
    }

    #[inline]
    fn lambda(&self, w: V3) -> f32 {
        let c2 = w.z * w.z;
        let t2 = ((1.0 - c2) / c2.max(1e-12)).max(0.0);
        0.5 * (-1.0 + (1.0 + self.alpha * self.alpha * t2).sqrt())
    }

    /// Probability of choosing the specular lobe when sampling.
    #[inline]
    fn spec_prob(&self, wo: V3) -> f32 {
        if self.diffuse_w <= 0.0 {
            return 1.0;
        }
        let s = self.fresnel(wo.z).lum();
        let d = self.diffuse_w * self.base.lum();
        if s + d <= 0.0 {
            return 0.5;
        }
        (s / (s + d)).clamp(0.1, 0.9)
    }

    /// BSDF value (without the cosine) and the sampling pdf for `wi`.
    pub fn eval(&self, wo: V3, wi: V3) -> (V3, f32) {
        if wo.z <= 0.0 || wi.z <= 0.0 {
            return (V3::ZERO, 0.0);
        }
        let ps = self.spec_prob(wo);
        let mut f = self.base * (self.diffuse_w * INV_PI);
        let mut pdf = (1.0 - ps) * wi.z * INV_PI;
        let h = (wo + wi).norm();
        if h.z > 0.0 {
            let d = self.d(h);
            let lo = self.lambda(wo);
            let li = self.lambda(wi);
            let g2 = 1.0 / (1.0 + lo + li);
            let fr = self.fresnel(wi.dot(h));
            f += fr * (d * g2 / (4.0 * wo.z * wi.z));
            let g1 = 1.0 / (1.0 + lo);
            pdf += ps * g1 * d / (4.0 * wo.z);
        }
        (f, pdf)
    }

    /// Sample `wi`; returns `(wi, f * cos / pdf, pdf)`.
    pub fn sample(&self, wo: V3, u0: f32, u1: f32, u2: f32) -> Option<(V3, V3, f32)> {
        if wo.z <= 0.0 {
            return None;
        }
        let ps = self.spec_prob(wo);
        let wi = if u0 < ps {
            let h = sample_vndf(wo, self.alpha, u1, u2);
            let wi = h * (2.0 * wo.dot(h)) - wo;
            if wi.z <= 0.0 {
                return None;
            }
            wi
        } else {
            cosine_hemisphere(u1, u2)
        };
        let (f, pdf) = self.eval(wo, wi);
        if pdf <= 0.0 || f.is_black() {
            return None;
        }
        Some((wi, f * (wi.z / pdf), pdf))
    }
}

/// Heitz 2018 visible-normal sampling for an isotropic GGX distribution.
fn sample_vndf(wo: V3, alpha: f32, u1: f32, u2: f32) -> V3 {
    let vh = V3::new(alpha * wo.x, alpha * wo.y, wo.z).norm();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 0.0 { V3::new(-vh.y, vh.x, 0.0) / lensq.sqrt() } else { V3::new(1.0, 0.0, 0.0) };
    let t2 = vh.cross(t1);
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let p1 = r * phi.cos();
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * r * phi.sin();
    let nh = t1 * p1 + t2 * p2 + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    V3::new(alpha * nh.x, alpha * nh.y, nh.z.max(1e-6)).norm()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Rng;

    fn white_furnace(s: &Surface, wo: V3) -> f32 {
        let mut rng = Rng::new(3, 5);
        let n = 200_000;
        let mut acc = 0.0;
        for _ in 0..n {
            if let Some((_, w, _)) = s.sample(wo, rng.f(), rng.f(), rng.f()) {
                acc += w.y;
            }
        }
        acc / n as f32
    }

    #[test]
    fn diffuse_conserves_energy() {
        let s = Surface { base: V3::ONE, diffuse_w: 1.0, f0: V3::ZERO, alpha: 0.5 };
        let e = white_furnace(&s, V3::new(0.3, 0.0, 0.95).norm());
        assert!((e - 1.0).abs() < 0.02, "albedo {e}");
    }

    #[test]
    fn rough_metal_loses_some_energy_but_not_gains() {
        let s = Surface { base: V3::ONE, diffuse_w: 0.0, f0: V3::ONE, alpha: 0.3 };
        let e = white_furnace(&s, V3::new(0.5, 0.0, 0.8).norm());
        assert!(e > 0.85 && e < 1.01, "albedo {e}");
    }

    #[test]
    fn sample_weight_matches_eval_over_pdf() {
        let s = Surface { base: V3::new(0.6, 0.5, 0.4), diffuse_w: 0.8, f0: V3::splat(0.04), alpha: 0.2 };
        let wo = V3::new(0.2, 0.1, 0.97).norm();
        let mut rng = Rng::new(4, 4);
        for _ in 0..1000 {
            if let Some((wi, w, pdf)) = s.sample(wo, rng.f(), rng.f(), rng.f()) {
                let (f, p2) = s.eval(wo, wi);
                assert!((pdf - p2).abs() <= 1e-3 * pdf.max(1.0));
                assert!((f * (wi.z / pdf) - w).len() < 1e-3 * w.len().max(1.0));
            }
        }
    }
}
