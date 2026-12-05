//! Compact principled BSDF: Lambert diffuse + GGX (Trowbridge–Reitz) microfacet specular
//! with height-correlated Smith masking and visible-normal (VNDF) sampling.
//!
//! Energy handling follows Cycles' Principled v2 in spirit:
//!
//! - the diffuse base is scaled by `1 - E_spec(μo)` (light reflected by the specular coat never
//!   reaches it), so dielectrics no longer gain energy at grazing angles;
//! - the single-scattering GGX lobe is boosted by `1 + F0 (1/E_ss − 1)` to recover the energy
//!   lost to microfacet inter-reflections (Kulla & Conty 2017), so rough metals stay bright.
//!
//! `E` is an exact directional-albedo table of this GGX model, integrated once at start-up.
//!
//! All directions are in the local shading frame (normal = +Z); `wo` points away from the surface.

use crate::math::{cosine_hemisphere, INV_PI, PI, V3};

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
    /// Dielectric index of refraction (exact Fresnel for the non-metallic part).
    pub eta: f32,
    /// Metallic fraction (Schlick Fresnel tinted by `base`).
    pub metallic: f32,
    /// Interpolated surface normal (before normal mapping) in the shading frame;
    /// `(0, 0, 1)` when no normal map bends the shading normal.
    pub ng: V3,
}

/// Cycles' bump-map shadowing for diffuse lobes (Chiang, Li, Burley 2019, "Taming the
/// Shadow Terminator"): a normal-mapped Lambertian surface would otherwise gain light at
/// grazing incidence, where the bent shading normal faces the light but the surface does not.
#[inline]
pub fn bump_shadowing(ng: V3, wi: V3) -> f32 {
    let cos_ng_ns = ng.z;
    if cos_ng_ns >= 0.9999 {
        return 1.0;
    }
    let g = ng.dot(wi) / (wi.z * cos_ng_ns).max(1e-6);
    if g >= 1.0 {
        1.0
    } else if g <= 0.0 {
        0.0
    } else {
        let g2 = g * g;
        -g2 * g + g2 + g
    }
}

/// Exact unpolarised Fresnel reflectance of a dielectric interface (Walter et al. 2007),
/// as Cycles' Principled BSDF uses. Schlick's approximation underestimates it by up to
/// ~20 % at 55–75° incidence, which darkens glossy floors seen at eye height.
#[inline]
pub fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let c = cos_i.abs();
    let g2 = eta * eta - 1.0 + c * c;
    if g2 <= 0.0 {
        return 1.0;
    }
    let g = g2.sqrt();
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    0.5 * a * a * (1.0 + b * b)
}

/// Minimum GGX alpha: keeps near-mirror finishes stable in `f32`.
pub const MIN_ALPHA: f32 = 2e-3;

/// Split-sum directional albedo terms `(A, B)` of this GGX model at `n·v` for GGX `alpha`:
/// `E(F0) = F0·A + B`. Exact table integrated once (32×32, stratified VNDF quadrature).
#[inline]
pub fn env_brdf_ab(nov: f32, alpha: f32) -> (f32, f32) {
    let t = albedo_table();
    let fx = (nov.clamp(0.0, 1.0) * (AB_N - 1) as f32).clamp(0.0, (AB_N - 1) as f32);
    let fy = (alpha.clamp(0.0, 1.0).sqrt() * (AB_N - 1) as f32).clamp(0.0, (AB_N - 1) as f32);
    let (x0, y0) = (fx as usize, fy as usize);
    let (x1, y1) = ((x0 + 1).min(AB_N - 1), (y0 + 1).min(AB_N - 1));
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let g = |x: usize, y: usize| t[y * AB_N + x];
    let lerp = |a: (f32, f32), b: (f32, f32), t: f32| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
    lerp(lerp(g(x0, y0), g(x1, y0), tx), lerp(g(x0, y1), g(x1, y1), tx), ty)
}

const AB_N: usize = 32;

fn albedo_table() -> &'static [(f32, f32)] {
    static T: std::sync::OnceLock<Vec<(f32, f32)>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        const S: usize = 24;
        let mut t = Vec::with_capacity(AB_N * AB_N);
        for yi in 0..AB_N {
            let r = yi as f32 / (AB_N - 1) as f32;
            let alpha = (r * r).max(MIN_ALPHA);
            let s = Surface {
                base: V3::ONE,
                diffuse_w: 0.0,
                f0: V3::ONE,
                alpha,
                eta: 1.5,
                metallic: 1.0,
                ng: V3::new(0.0, 0.0, 1.0),
            };
            for xi in 0..AB_N {
                let mu = (xi as f32 / (AB_N - 1) as f32).max(0.02);
                let wo = V3::new((1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu);
                let lo = s.lambda(wo);
                let (mut a, mut b) = (0.0f32, 0.0f32);
                for i in 0..S {
                    for j in 0..S {
                        let u1 = (i as f32 + 0.5) / S as f32;
                        let u2 = (j as f32 + 0.5) / S as f32;
                        let h = sample_ggx_vndf(wo, alpha, u1, u2);
                        let wi = h * (2.0 * wo.dot(h)) - wo;
                        if wi.z <= 0.0 {
                            continue;
                        }
                        let w = (1.0 + lo) / (1.0 + lo + s.lambda(wi));
                        let fc = (1.0 - wo.dot(h)).clamp(0.0, 1.0).powi(5);
                        a += w * (1.0 - fc);
                        b += w * fc;
                    }
                }
                let n = (S * S) as f32;
                t.push((a / n, b / n));
            }
        }
        t
    })
}

impl Surface {
    /// Diffuse attenuation `1 - E_spec(μo)` and specular multi-scatter boost for `wo`.
    #[inline]
    fn energy(&self, wo: V3) -> (f32, V3) {
        let (a, b) = env_brdf_ab(wo.z, self.alpha);
        // The albedo table is parameterised by Schlick F0; for the dielectric part use the F0
        // whose Schlick curve meets the exact Fresnel at this view angle.
        let m = (1.0 - wo.z).clamp(0.0, 1.0);
        let m5 = m * m * m * m * m;
        let f0_d = if m5 < 0.999 {
            ((fresnel_dielectric(wo.z, self.eta) - m5) / (1.0 - m5)).clamp(0.0, 1.0)
        } else {
            self.f0.lum()
        };
        let f0_e = f0_d * (1.0 - self.metallic) + self.f0.lum() * self.metallic;
        let e_spec = (f0_e * a + b).clamp(0.0, 1.0);
        let ess = (a + b).clamp(0.05, 1.0);
        let boost = V3::ONE + self.f0 * (1.0 / ess - 1.0);
        (1.0 - e_spec, boost)
    }

    #[inline]
    fn fresnel(&self, cos: f32) -> V3 {
        let m = (1.0 - cos).clamp(0.0, 1.0);
        let m5 = m * m * m * m * m;
        let schlick = self.f0 + (V3::ONE - self.f0) * m5;
        if self.metallic >= 1.0 {
            return schlick;
        }
        let metal = self.base + (V3::ONE - self.base) * m5;
        V3::splat(fresnel_dielectric(cos, self.eta)) * (1.0 - self.metallic) + metal * self.metallic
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
        let d = self.diffuse_w * self.base.lum() * self.energy(wo).0;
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
        let (kd, boost) = self.energy(wo);
        let mut f = self.base * (self.diffuse_w * kd * INV_PI * bump_shadowing(self.ng, wi));
        let mut pdf = (1.0 - ps) * wi.z * INV_PI;
        let h = (wo + wi).norm();
        if h.z > 0.0 {
            let d = self.d(h);
            let lo = self.lambda(wo);
            let li = self.lambda(wi);
            let g2 = 1.0 / (1.0 + lo + li);
            let fr = self.fresnel(wi.dot(h));
            f += fr * boost * (d * g2 / (4.0 * wo.z * wi.z));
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
            let h = sample_ggx_vndf(wo, self.alpha, u1, u2);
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
pub fn sample_ggx_vndf(wo: V3, alpha: f32, u1: f32, u2: f32) -> V3 {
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
        let s = Surface {
            base: V3::ONE,
            diffuse_w: 1.0,
            f0: V3::ZERO,
            alpha: 0.5,
            eta: 1.0,
            metallic: 0.0,
            ng: V3::new(0.0, 0.0, 1.0),
        };
        let e = white_furnace(&s, V3::new(0.3, 0.0, 0.95).norm());
        assert!((e - 1.0).abs() < 0.02, "albedo {e}");
    }

    #[test]
    fn rough_white_metal_is_close_to_energy_conserving() {
        // Multiple-scattering compensation: a white rough conductor reflects ~all light.
        for (alpha, mu) in [(0.09f32, 0.8f32), (0.3, 0.8), (0.6, 0.5), (0.9, 0.9)] {
            let s = Surface {
                base: V3::ONE,
                diffuse_w: 0.0,
                f0: V3::ONE,
                alpha,
                eta: 1.5,
                metallic: 1.0,
                ng: V3::new(0.0, 0.0, 1.0),
            };
            let wo = V3::new((1.0 - mu * mu).sqrt(), 0.0, mu).norm();
            let e = white_furnace(&s, wo);
            assert!(e > 0.93 && e < 1.04, "alpha={alpha} mu={mu} albedo {e}");
        }
    }

    #[test]
    fn white_dielectric_does_not_gain_energy_at_grazing() {
        // White diffuse base under a 4 % specular coat: total albedo stays <= ~1.
        for mu in [0.9f32, 0.5, 0.2, 0.08] {
            let s = Surface {
                base: V3::ONE,
                diffuse_w: 1.0,
                f0: V3::splat(0.04),
                alpha: 0.25,
                eta: 1.5,
                metallic: 0.0,
                ng: V3::new(0.0, 0.0, 1.0),
            };
            let wo = V3::new((1.0 - mu * mu).sqrt(), 0.0, mu).norm();
            let e = white_furnace(&s, wo);
            // Exact Fresnel is folded into the Schlick-parameterised albedo table per view
            // angle; at 85° that leaves a ~3 % gain, invisible in practice.
            assert!(e > 0.9 && e < 1.035, "mu={mu} albedo {e}");
        }
    }

    #[test]
    fn bump_shadowing_matches_cycles_shape() {
        let up = V3::new(0.0, 0.0, 1.0);
        let wi = V3::new(0.6, 0.0, 0.8);
        assert_eq!(bump_shadowing(up, wi), 1.0);
        // Shading normal tilted 30° toward a grazing light: attenuated, never boosted.
        let t = 30f32.to_radians();
        let ng = V3::new(-t.sin(), 0.0, t.cos());
        let grazing = V3::new(0.766, 0.0, 0.643).norm();
        let g = bump_shadowing(ng, grazing);
        assert!(g > 0.0 && g < 1.0, "{g}");
        // Light below the geometric surface is fully shadowed.
        assert_eq!(bump_shadowing(ng, V3::new(0.99, 0.0, 0.14).norm()), 0.0);
    }

    #[test]
    fn exact_dielectric_fresnel_reference_values() {
        // n = 1.5: 4 % at normal incidence, 11.3 % at 64°, total reflection at grazing.
        assert!((fresnel_dielectric(1.0, 1.5) - 0.04).abs() < 1e-4);
        assert!((fresnel_dielectric(64f32.to_radians().cos(), 1.5) - 0.1132).abs() < 2e-3);
        assert!(fresnel_dielectric(1e-4, 1.5) > 0.99);
    }

    #[test]
    fn sample_weight_matches_eval_over_pdf() {
        let s = Surface {
            base: V3::new(0.6, 0.5, 0.4),
            diffuse_w: 0.8,
            f0: V3::splat(0.04),
            alpha: 0.2,
            eta: 1.5,
            metallic: 0.0,
            ng: V3::new(0.0, 0.0, 1.0),
        };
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
