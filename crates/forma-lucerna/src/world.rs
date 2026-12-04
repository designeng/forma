//! Conversion of a Forma [`Scene`] (parts, instances, materials, staging) into render data:
//! triangle BVH, shading attributes, lights, environment, and camera. All lengths in metres.

use crate::bvh::{Bvh, Tri};
use crate::env::{self, EnvMap};
use crate::math::{srgb3_to_linear, srgb_to_linear, V3, PI};
use forma_core::staging::{Environment, LightKind};
use forma_core::{Material, Scene};

/// Radiometric calibration against Blender Cycles (see `tests/` and `examples/calibrate.rs`).
pub mod cal {
    /// Point/spot: radiant intensity `I = P · POINT` W/sr.
    pub const POINT: f32 = 1.0 / (4.0 * std::f32::consts::PI);
    /// Area: radiance `L = P · AREA / A`.
    pub const AREA: f32 = 1.0 / std::f32::consts::PI;
    /// Sun: irradiance `E = P · SUN` W/m².
    pub const SUN: f32 = 1.0;
}

/// Per-triangle shading data.
#[derive(Debug, Clone, Copy)]
pub struct Prim {
    /// Corner shading normals.
    pub n: [V3; 3],
    /// Unit geometric normal.
    pub ng: V3,
    pub mat: u32,
    pub area: f32,
}

/// Material resolved to linear render parameters.
#[derive(Debug, Clone, Copy)]
pub struct Mat {
    pub base: V3,
    /// Coverage (`1 - alpha` of rays pass straight through).
    pub opacity: f32,
    pub metallic: f32,
    pub alpha: f32,
    pub transmission: f32,
    /// Dielectric normal-incidence reflectance from `ior`.
    pub f0: f32,
    pub emission: V3,
}

impl Mat {
    fn from_material(m: &Material) -> Self {
        let r = m.roughness.clamp(0.0, 1.0);
        let ior = m.ior.clamp(1.0, 3.0);
        let f0 = ((ior - 1.0) / (ior + 1.0)).powi(2);
        let emission = if m.has_emissive() {
            srgb3_to_linear(m.emissive) * m.emissive_strength.max(0.0)
        } else {
            V3::ZERO
        };
        Self {
            base: V3::new(srgb_to_linear(m.color[0]), srgb_to_linear(m.color[1]), srgb_to_linear(m.color[2])),
            opacity: m.color[3].clamp(0.0, 1.0),
            metallic: m.metallic.clamp(0.0, 1.0),
            alpha: (r * r).max(crate::bsdf::MIN_ALPHA),
            transmission: m.transmission.clamp(0.0, 1.0),
            f0,
            emission,
        }
    }

    /// Probability and per-channel weight of a ray passing straight through this surface
    /// (alpha cut-out + thin "architectural" glass transmission without refraction offset).
    #[inline]
    pub fn pass_through(&self) -> V3 {
        let glass = self.base * (self.transmission * (1.0 - self.f0) * (1.0 - self.metallic));
        V3::splat(1.0 - self.opacity) + glass * self.opacity
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Light {
    Point { p: V3, r: f32, intensity: V3 },
    Spot { p: V3, r: f32, dir: V3, cos_half: f32, smooth: f32, intensity: V3 },
    /// `dir` points toward the light; `cos_max` is the cosine of the disc's angular radius.
    Sun { dir: V3, cos_max: f32, irradiance: V3 },
    /// Rectangle centred at `c` with half-extent vectors `hu`, `hv`, emitting along `n` only.
    Area { c: V3, hu: V3, hv: V3, n: V3, radiance: V3, area: f32 },
}

/// Pinhole camera with lens shift.
#[derive(Debug, Clone, Copy)]
pub struct Cam {
    pub pos: V3,
    pub fwd: V3,
    pub right: V3,
    pub up: V3,
    /// `tan(fov/2)` along the larger image dimension (Blender sensor fit AUTO).
    pub tan_half: f32,
    pub shift: [f32; 2],
}

impl Cam {
    fn look(pos: V3, target: V3, hfov_deg: f32, shift: [f32; 2]) -> Self {
        let mut fwd = (target - pos).norm();
        if fwd == V3::ZERO {
            fwd = V3::new(0.0, 1.0, 0.0);
        }
        // Same orientation as the bridge's `to_track_quat("-Z", "Y"|"X")`, incl. straight down/up views.
        let (right, up) = area_axes(fwd);
        Self { pos, fwd, right, up, tan_half: (hfov_deg.to_radians() * 0.5).tan(), shift }
    }

    /// Primary ray direction for film position `(fx, fy)` in pixels (y down).
    #[inline]
    pub fn ray(&self, fx: f32, fy: f32, w: f32, h: f32) -> V3 {
        let m = w.max(h);
        let sx = (2.0 * fx - w) / m + 2.0 * self.shift[0];
        let sy = (h - 2.0 * fy) / m + 2.0 * self.shift[1];
        (self.fwd + self.right * (sx * self.tan_half) + self.up * (sy * self.tan_half)).norm()
    }
}

pub struct World {
    pub bvh: Bvh,
    pub prims: Vec<Prim>,
    pub mats: Vec<Mat>,
    pub lights: Vec<Light>,
    pub env: Option<EnvMap>,
    /// Emissive triangles and their power CDF for next-event estimation.
    pub emitters: Vec<u32>,
    pub emit_cdf: Vec<f32>,
    pub emit_total: f32,
    pub cam: Cam,
    pub notes: Vec<String>,
    /// Scene bounding-box diagonal (metres), for ray epsilons.
    pub scale: f32,
}

impl World {
    pub fn from_scene(scene: &Scene, aspect_w: u32, aspect_h: u32) -> Result<Self, String> {
        let k = scene.unit.meters_per_unit();
        let meshes = scene.collect_scene_meshes().map_err(|e| e.to_string())?;
        let mut tris = Vec::new();
        let mut prims = Vec::new();
        let mut mats = Vec::new();
        let mut notes = Vec::new();
        let mut textured = 0usize;
        let default_mat = mats.len() as u32;
        mats.push(Mat::from_material(&Material::default()));
        let (mut lo, mut hi) = (V3::splat(f32::MAX), V3::splat(f32::MIN));

        for (_, mesh) in &meshes {
            let base = mats.len() as u32;
            for m in &mesh.materials {
                if m.textures.is_some() {
                    textured += 1;
                }
                mats.push(Mat::from_material(m));
            }
            let corner_n = mesh.compute_corner_normals();
            for (fi, face) in mesh.faces.iter().enumerate() {
                let mat = if (face.mat_id as usize) < mesh.materials.len() {
                    base + face.mat_id as u32
                } else {
                    default_mat
                };
                for [a, b, c] in mesh.triangulate_face_corners(fi) {
                    let idx = [face.verts[a], face.verts[b], face.verts[c]];
                    if idx.iter().any(|&i| i >= mesh.verts.len()) {
                        continue;
                    }
                    let p = idx.map(|i| V3::from_f64(mesh.verts[i], k));
                    let cr = (p[1] - p[0]).cross(p[2] - p[0]);
                    let area2 = cr.len();
                    if area2.is_nan() || area2 <= 1e-14 {
                        continue;
                    }
                    let ng = cr / area2;
                    let n = [a, b, c].map(|ci| {
                        let v = corner_n.get(fi).and_then(|cn| cn.get(ci)).copied();
                        let v = v.map(|v| V3::new(v.x as f32, v.y as f32, v.z as f32).norm()).unwrap_or(ng);
                        if v == V3::ZERO { ng } else { v }
                    });
                    for q in p {
                        lo = lo.min(q);
                        hi = hi.max(q);
                    }
                    tris.push(Tri::new(p[0], p[1], p[2]));
                    prims.push(Prim { n, ng, mat, area: 0.5 * area2 });
                }
            }
        }
        if tris.is_empty() {
            return Err("scene has no renderable triangles".into());
        }
        if textured > 0 {
            notes.push(format!("{textured} textured material(s) rendered with flat colour (textures: TODO)"));
        }
        let scale = (hi - lo).len().max(1e-3);

        // Emissive triangles.
        let mut emitters = Vec::new();
        let mut emit_cdf = Vec::new();
        let mut acc = 0.0f32;
        for (i, pr) in prims.iter().enumerate() {
            let e = mats[pr.mat as usize].emission;
            if !e.is_black() {
                acc += e.lum().max(1e-6) * pr.area;
                emitters.push(i as u32);
                emit_cdf.push(acc);
            }
        }

        let st = &scene.staging;
        let mut lights: Vec<Light> = st.lights.iter().map(|(_, l)| convert_light(l, k)).collect();

        let env = match &st.environment {
            Some(Environment::Color { color, strength }) => Some(env::color_env(*color, *strength)),
            Some(Environment::Sky { sun_elevation, sun_azimuth, strength, sun_disc }) => {
                let sun = env::sun_direction(*sun_elevation, *sun_azimuth);
                let s = *strength as f32;
                if *sun_disc && sun.z > -0.01 {
                    let half = (env::SUN_DISC_DEG * 0.5).to_radians();
                    lights.push(Light::Sun {
                        dir: sun,
                        cos_max: half.cos(),
                        irradiance: env::sun_transmittance(sun) * env::SUN_DISC_IRRADIANCE * s,
                    });
                }
                Some(env::bake_sky(sun, s, 512, 256))
            }
            Some(Environment::Hdri { path, strength, rotation_deg }) => {
                match env::hdri_env(path, *strength, *rotation_deg) {
                    Ok(e) => Some(e),
                    Err(e) => {
                        notes.push(format!("{e}; using neutral grey world"));
                        Some(EnvMap::constant(V3::splat(0.2 * *strength as f32)))
                    }
                }
            }
            // Same defaults as the Blender bridge: studio grey without staging, dim ambient with lights.
            None if st.lights.is_empty() => Some(EnvMap::constant(V3::splat(srgb_to_linear(0.8)))),
            None => Some(EnvMap::constant(V3::splat(srgb_to_linear(0.05)))),
        };

        let cam = match st.active_camera() {
            Some((_, c)) => Cam::look(
                V3::from_f64(c.pos, k),
                V3::from_f64(c.target, k),
                c.hfov_deg as f32,
                [c.shift[0] as f32, c.shift[1] as f32],
            ),
            None => {
                if let Some(want) = &st.render.camera {
                    return Err(format!("render camera '{want}' is not defined"));
                }
                auto_camera(lo, hi, aspect_w, aspect_h)
            }
        };

        Ok(Self {
            bvh: Bvh::build(tris),
            prims,
            mats,
            lights,
            env,
            emitters,
            emit_cdf,
            emit_total: acc,
            cam,
            notes,
            scale,
        })
    }
}

/// Mirrors `auto_camera` in the Blender bridge.
fn auto_camera(lo: V3, hi: V3, w: u32, h: u32) -> Cam {
    let center = (lo + hi) * 0.5;
    let radius = ((hi - lo).len() * 0.5).max(1e-3);
    let d = V3::new(1.0, -1.25, 0.8).norm();
    let hfov: f32 = 40.0;
    let dist = radius / (hfov.to_radians() * 0.5).sin() * 1.05;
    let _ = (w, h);
    Cam::look(center + d * dist, center, hfov, [0.0, 0.0])
}

/// Area-light axes exactly as Blender's `to_track_quat("-Z", "Y")` used by the bridge.
fn area_axes(d: V3) -> (V3, V3) {
    if d.z.abs() < 0.999 {
        let zl = -d;
        let up = V3::new(0.0, 0.0, 1.0);
        let y = (up - zl * up.dot(zl)).norm();
        (y.cross(zl), y)
    } else if d.z < 0.0 {
        (V3::new(-1.0, 0.0, 0.0), V3::new(0.0, -1.0, 0.0))
    } else {
        (V3::new(-1.0, 0.0, 0.0), V3::new(0.0, 1.0, 0.0))
    }
}

fn convert_light(l: &forma_core::Light, k: f64) -> Light {
    let color = srgb3_to_linear(l.color);
    let p = V3::from_f64(l.pos, k);
    let t = V3::from_f64(l.target, k);
    let mut d = (t - p).norm();
    if d == V3::ZERO {
        d = V3::new(0.0, 0.0, -1.0);
    }
    let power = l.power.max(0.0) as f32;
    match l.kind {
        LightKind::Point { radius } => {
            Light::Point { p, r: (radius * k) as f32, intensity: color * (power * cal::POINT) }
        }
        LightKind::Spot { radius, angle_deg, blend } => {
            let cos_half = (angle_deg.to_radians() as f32 * 0.5).min(PI * 0.5).cos();
            Light::Spot {
                p,
                r: (radius * k) as f32,
                dir: d,
                cos_half,
                smooth: (1.0 - cos_half) * blend.clamp(0.0, 1.0) as f32,
                intensity: color * (power * cal::POINT),
            }
        }
        LightKind::Sun { angle_deg } => Light::Sun {
            dir: -d,
            cos_max: (angle_deg.to_radians() as f32 * 0.5).cos(),
            irradiance: color * (power * cal::SUN),
        },
        LightKind::Area { size_x, size_y } => {
            let (ax, ay) = area_axes(d);
            let sx = (size_x * k).max(1e-4) as f32;
            let sy = (size_y * k).max(1e-4) as f32;
            let area = sx * sy;
            Light::Area { c: p, hu: ax * (sx * 0.5), hv: ay * (sy * 0.5), n: d, radiance: color * (power * cal::AREA / area), area }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn area_axes_match_blender_probe() {
        // Values printed by Blender 5.3 for Vector(d).to_track_quat("-Z", "Y").
        let cases = [
            (V3::new(0.0, 0.0, -1.0), V3::new(-1.0, 0.0, 0.0), V3::new(0.0, -1.0, 0.0)),
            (V3::new(1.0, 0.0, 0.0), V3::new(0.0, -1.0, 0.0), V3::new(0.0, 0.0, 1.0)),
            (V3::new(0.0, 1.0, 0.0), V3::new(1.0, 0.0, 0.0), V3::new(0.0, 0.0, 1.0)),
            (V3::new(1.0, 1.0, -1.0).norm(), V3::new(0.707, -0.707, 0.0), V3::new(0.408, 0.408, 0.816)),
        ];
        for (d, x, y) in cases {
            let (ax, ay) = area_axes(d);
            assert!((ax - x).len() < 2e-3 && (ay - y).len() < 2e-3, "d={d:?} got {ax:?} {ay:?}");
        }
    }

    #[test]
    fn camera_center_ray_is_forward_and_shift_moves_up() {
        let c = Cam::look(V3::ZERO, V3::new(1.0, 0.0, 0.0), 90.0, [0.0, 0.1]);
        let d = c.ray(50.0, 50.0, 100.0, 100.0);
        assert!(d.z > 0.1 && d.x > 0.9);
    }
}
