//! Unidirectional path tracer with next-event estimation and multiple importance sampling.
//!
//! - All analytic lights are sampled at every vertex; emissive triangles and the environment
//!   are importance-sampled once per vertex and MIS-weighted against BSDF sampling.
//! - Alpha cut-outs and transmissive materials act as thin "architectural" glass: rays (and
//!   shadow rays) pass straight through with a tint, so daylight reaches interiors through
//!   glazing without caustic noise. Such pass-through events do not count as bounces.
//! - Indirect contributions are clamped like Cycles' `sample_clamp_indirect`.

use crate::bsdf::Surface;
use crate::math::{onb, power_heuristic, uniform_cone, Frame, Rng, V3};
use crate::world::{Light, World};

const MAX_PASSES: u32 = 64;

pub struct Tracer<'a> {
    pub w: &'a World,
    pub max_bounces: u32,
    pub clamp_indirect: f32,
    eps: f32,
}

/// First-hit feature buffers for denoising (albedo, shading normal, hit distance).
/// Features follow perfect mirrors and thin glass to the first non-specular surface,
/// as OpenImageDenoise expects.
#[derive(Debug, Clone, Copy)]
pub struct Aov {
    pub albedo: V3,
    pub normal: V3,
    pub depth: f32,
}

/// Distance recorded for rays that escape to the environment.
pub const SKY_DEPTH: f32 = 1.0e4;

struct LightSample {
    wi: V3,
    dist: f32,
    /// Radiance (or irradiance for delta lights) already divided by the solid-angle pdf.
    contrib: V3,
    /// Solid-angle pdf for MIS (`0` = cannot be hit by BSDF rays).
    pdf: f32,
}

impl<'a> Tracer<'a> {
    pub fn new(w: &'a World, max_bounces: u32, clamp_indirect: f32) -> Self {
        Self { w, max_bounces, clamp_indirect, eps: (w.scale * 2e-6).max(1e-5) }
    }

    #[inline]
    fn add(&self, acc: &mut V3, c: V3, indirect: bool) {
        if !c.is_finite() {
            return;
        }
        let c = if indirect && self.clamp_indirect > 0.0 {
            let m = c.max_comp();
            if m > self.clamp_indirect {
                c * (self.clamp_indirect / m)
            } else {
                c
            }
        } else {
            c
        };
        *acc += c;
    }

    /// Fraction of light passing between `o` and `o + d * maxd` (through glass/alpha only).
    fn transmittance(&self, mut o: V3, d: V3, mut maxd: f32) -> V3 {
        let mut t = V3::ONE;
        for _ in 0..16 {
            if maxd <= 0.0 {
                return t;
            }
            let Some(h) = self.w.bvh.intersect(o, d, 0.0, maxd) else {
                return t;
            };
            let pr = &self.w.prims[h.prim as usize];
            let pt = self.w.mats[pr.mat as usize].pass_through(d.dot(pr.ng));
            if pt.is_black() {
                return V3::ZERO;
            }
            t *= pt;
            let far = if pr.ng.dot(d) > 0.0 { pr.ng } else { -pr.ng };
            let p = o + d * h.t + far * self.eps;
            maxd -= (p - o).dot(d);
            o = p;
        }
        V3::ZERO
    }

    fn sample_light(&self, l: &Light, p: V3, u1: f32, u2: f32) -> Option<LightSample> {
        match *l {
            Light::Point { p: lp, r, intensity } => {
                let (wi, dist) = sample_sphere_disk(p, lp, r, u1, u2)?;
                Some(LightSample { wi, dist, contrib: intensity / (dist * dist), pdf: 0.0 })
            }
            Light::Spot { p: lp, r, dir, cos_half, smooth, intensity } => {
                let (wi, dist) = sample_sphere_disk(p, lp, r, u1, u2)?;
                let c = (-wi).dot(dir);
                if c <= cos_half {
                    return None;
                }
                let t = c - cos_half;
                let att = if smooth > 0.0 && t < smooth { smoothstep(t / smooth) } else { 1.0 };
                Some(LightSample { wi, dist, contrib: intensity * (att / (dist * dist)), pdf: 0.0 })
            }
            Light::Sun { dir, cos_max, irradiance } => {
                let f = Frame::new(dir);
                let wi = if cos_max < 1.0 { f.to_world(uniform_cone(u1, u2, cos_max)) } else { dir };
                Some(LightSample { wi, dist: f32::INFINITY, contrib: irradiance, pdf: 0.0 })
            }
            Light::Area { c, hu, hv, n, radiance, area } => {
                let q = c + hu * (2.0 * u1 - 1.0) + hv * (2.0 * u2 - 1.0);
                let v = q - p;
                let dist = v.len();
                if dist <= 1e-6 {
                    return None;
                }
                let wi = v / dist;
                let cos_l = -wi.dot(n);
                if cos_l <= 1e-6 {
                    return None;
                }
                let pdf = dist * dist / (cos_l * area);
                Some(LightSample { wi, dist, contrib: radiance / pdf, pdf })
            }
        }
    }

    fn sample_emitter(&self, p: V3, rng: &mut Rng) -> Option<LightSample> {
        let w = self.w;
        if w.emitters.is_empty() || w.emit_total <= 0.0 {
            return None;
        }
        let x = rng.f() * w.emit_total;
        let k = w.emit_cdf.partition_point(|&c| c <= x).min(w.emitters.len() - 1);
        let pi = w.emitters[k] as usize;
        let pr = &w.prims[pi];
        let tri = &w.bvh.tris[pi];
        let (a, b) = (rng.f(), rng.f());
        let s = a.sqrt();
        let q = tri.p0 + tri.e1 * (s * (1.0 - b)) + tri.e2 * (s * b);
        let v = q - p;
        let dist = v.len();
        if dist <= 1e-6 {
            return None;
        }
        let wi = v / dist;
        let cos_l = wi.dot(pr.ng).abs();
        if cos_l <= 1e-6 {
            return None;
        }
        let e = w.mats[pr.mat as usize].emission;
        let pdf = e.lum().max(1e-6) / w.emit_total * dist * dist / cos_l;
        Some(LightSample { wi, dist: dist * (1.0 - 1e-3), contrib: e / pdf, pdf })
    }

    /// Radiance along a camera ray.
    pub fn radiance(&self, o: V3, d: V3, rng: &mut Rng) -> V3 {
        self.trace(o, d, rng, None)
    }

    /// Radiance plus denoising features of the first non-specular hit.
    pub fn radiance_aov(&self, o: V3, d: V3, rng: &mut Rng) -> (V3, Aov) {
        let mut aov = Aov { albedo: V3::ONE, normal: -d, depth: SKY_DEPTH };
        let l = self.trace(o, d, rng, Some(&mut aov));
        (l, aov)
    }

    fn trace(&self, mut o: V3, mut d: V3, rng: &mut Rng, mut aov: Option<&mut Aov>) -> V3 {
        // Specular throughput accumulated in front of the feature vertex (mirrors, glass).
        let mut aov_mult = V3::ONE;
        let mut aov_dist = 0.0f32;
        let w = self.w;
        let eps = self.eps;
        let mut l = V3::ZERO;
        let mut thr = V3::ONE;
        let mut prev_pdf = 0.0f32;
        let mut prev_delta = true;
        let mut seg = 0.0f32;
        let mut bounce = 0u32;
        let mut passes = 0u32;

        loop {
            let hit = w.bvh.intersect(o, d, 0.0, f32::INFINITY);
            let tmax = hit.map_or(f32::INFINITY, |h| h.t);
            let indirect = bounce > 0;

            // Area lights are not geometry: test them along the segment for MIS hits.
            for light in &w.lights {
                if let Light::Area { c, hu, hv, n, radiance, area } = *light {
                    let denom = d.dot(n);
                    if denom >= -1e-8 {
                        continue;
                    }
                    let t = (c - o).dot(n) / denom;
                    if t <= 0.0 || t >= tmax {
                        continue;
                    }
                    let q = o + d * t - c;
                    if q.dot(hu).abs() > hu.dot(hu) || q.dot(hv).abs() > hv.dot(hv) {
                        continue;
                    }
                    let dist = seg + t;
                    let wgt = if prev_delta { 1.0 } else { power_heuristic(prev_pdf, dist * dist / (-denom * area)) };
                    self.add(&mut l, thr * radiance * wgt, indirect);
                }
            }

            let Some(h) = hit else {
                if let Some(a) = aov.take() {
                    *a = Aov { albedo: aov_mult, normal: -d, depth: SKY_DEPTH };
                }
                if let Some(env) = &w.env {
                    let wgt = if prev_delta { 1.0 } else { power_heuristic(prev_pdf, env.pdf(d)) };
                    self.add(&mut l, thr * env.eval(d) * wgt, indirect);
                }
                break;
            };

            let pr = &w.prims[h.prim as usize];
            let m = &w.mats[pr.mat as usize];
            let p = o + d * h.t;
            let mut ng = pr.ng;
            let ns0 = (pr.n[0] * (1.0 - h.u - h.v) + pr.n[1] * h.u + pr.n[2] * h.v).norm();
            let sh = w.shade(pr, m, h.u, h.v, if ns0 == V3::ZERO { ng } else { ns0 });
            let mut ns = sh.ns;
            // Interpolated (unmapped) normal: the reference for bump shadowing, as in Cycles.
            let mut nsm = if ns0 == V3::ZERO { ng } else { ns0 };
            if ng.dot(d) > 0.0 {
                ng = -ng;
                ns = -ns;
                nsm = -nsm;
            }
            if ns == V3::ZERO || ns.dot(-d) <= 1e-4 {
                ns = ng;
            }

            aov_dist += h.t;
            // Emission (two-sided, like Cycles' emission closure).
            if !m.emission.is_black() {
                if let Some(a) = aov.take() {
                    *a = Aov { albedo: aov_mult, normal: ns, depth: aov_dist };
                }
                let wgt = if prev_delta || w.emit_total <= 0.0 {
                    1.0
                } else {
                    let dist = seg + h.t;
                    let cos_l = (-d).dot(ng).max(1e-6);
                    let lp = m.emission.lum().max(1e-6) / w.emit_total * dist * dist / cos_l;
                    power_heuristic(prev_pdf, lp)
                };
                self.add(&mut l, thr * m.emission * wgt, indirect);
            }

            // Straight pass-through (alpha cut-out / thin glass).
            let pt = m.pass_through(d.dot(ng));
            let pp = pt.max_comp().clamp(0.0, 1.0);
            let mut surf_w = m.opacity;
            if pp > 0.0 {
                if pp >= 0.9999 || rng.f() < pp {
                    thr *= pt / pp;
                    aov_mult *= pt / pp;
                    o = p - ng * eps;
                    // Rough (frosted) thin glass: scatter the through-ray over a GGX lobe
                    // mirrored through the surface plane (clear glass keeps `d` exactly).
                    if m.transmission > 0.0 && sh.alpha > 0.01 {
                        let fr = Frame::new(ng);
                        let wo = fr.to_local(-d);
                        if wo.z > 0.0 {
                            let hm = crate::bsdf::sample_ggx_vndf(wo, sh.alpha, rng.f(), rng.f());
                            let r = hm * (2.0 * wo.dot(hm)) - wo;
                            let t = V3::new(r.x, r.y, -r.z);
                            if t.z < 0.0 {
                                d = fr.to_world(t).norm();
                            }
                        }
                    }
                    seg += h.t;
                    passes += 1;
                    if passes > MAX_PASSES {
                        break;
                    }
                    continue;
                }
                surf_w /= 1.0 - pp;
            }

            let frame = Frame::new(ns);
            let surf = Surface {
                base: sh.base,
                diffuse_w: (1.0 - sh.metallic) * (1.0 - m.transmission),
                f0: V3::splat(m.f0).lerp(sh.base, sh.metallic),
                alpha: sh.alpha,
                eta: m.ior,
                metallic: sh.metallic,
                ng: frame.to_local(nsm),
            };
            // Feature vertex: the first surface that is not a near-perfect mirror.
            let mirror_like = surf.alpha < 0.02 && surf.diffuse_w < 0.05;
            if mirror_like {
                aov_mult *= surf.f0;
            } else if let Some(a) = aov.take() {
                let alb = surf.base * surf.diffuse_w + surf.f0 * (1.0 - surf.diffuse_w);
                *a = Aov { albedo: aov_mult * alb, normal: ns, depth: aov_dist };
            }
            let wo = frame.to_local(-d);
            let thr_s = thr * surf_w;
            let po = p + ng * eps;

            // Next-event estimation.
            let mut nee = |ls: LightSample| {
                if ls.wi.dot(ng) <= 0.0 {
                    return;
                }
                let wl = frame.to_local(ls.wi);
                let (f, bpdf) = surf.eval(wo, wl);
                if f.is_black() {
                    return;
                }
                let tr = self.transmittance(po, ls.wi, ls.dist);
                if tr.is_black() {
                    return;
                }
                let wgt = if ls.pdf > 0.0 { power_heuristic(ls.pdf, bpdf) } else { 1.0 };
                self.add(&mut l, thr_s * f * ls.contrib * tr * (wl.z * wgt), indirect);
            };
            for light in &w.lights {
                let (u1, u2) = (rng.f(), rng.f());
                if let Some(ls) = self.sample_light(light, po, u1, u2) {
                    nee(ls);
                }
            }
            if let Some(ls) = self.sample_emitter(po, rng) {
                nee(ls);
            }
            if let Some(env) = &w.env {
                if let Some((wi, le, pdf)) = env.sample(rng.f(), rng.f()) {
                    nee(LightSample { wi, dist: f32::INFINITY, contrib: le / pdf, pdf });
                }
            }

            if bounce >= self.max_bounces {
                break;
            }
            let Some((wl, weight, pdf)) = surf.sample(wo, rng.f(), rng.f(), rng.f()) else {
                break;
            };
            let wi = frame.to_world(wl);
            if wi.dot(ng) <= 0.0 {
                break;
            }
            thr = thr_s * weight;
            bounce += 1;
            if bounce >= 3 {
                let q = thr.max_comp().min(0.95);
                if q <= 0.0 || rng.f() >= q {
                    break;
                }
                thr = thr / q;
            }
            o = po;
            d = wi;
            prev_pdf = pdf;
            prev_delta = false;
            seg = 0.0;
        }
        l
    }
}

#[inline]
fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Sample a point on the disk of radius `r` around `c` facing `p`; returns `(wi, dist)`.
#[inline]
fn sample_sphere_disk(p: V3, c: V3, r: f32, u1: f32, u2: f32) -> Option<(V3, f32)> {
    let to = c - p;
    let dc = to.len();
    if dc <= r.max(1e-6) {
        return None;
    }
    let q = if r > 0.0 {
        let n = to / dc;
        let (t, b) = onb(n);
        let rr = r * u1.sqrt();
        let phi = 2.0 * std::f32::consts::PI * u2;
        c + t * (rr * phi.cos()) + b * (rr * phi.sin())
    } else {
        c
    };
    let v = q - p;
    let dist = v.len();
    Some((v / dist, dist))
}
