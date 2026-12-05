//! Conversion of a Forma [`Scene`] (parts, instances, materials, staging) into render data:
//! triangle BVH, shading attributes, lights, environment, and camera. All lengths in metres.

use crate::bvh::{Bvh, Tri};
use crate::env::{self, EnvMap};
use crate::math::{srgb3_to_linear, srgb_to_linear, PI, V3};
use crate::texture::{Encoding, Luts, Texture};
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
    /// Corner texture coordinates (glTF convention), zero when the material is untextured.
    pub uv: [[f32; 2]; 3],
    /// Unit tangent (`+u`) and bitangent (image-up = `-v`, OpenGL normal-map convention).
    pub tu: V3,
    pub tv: V3,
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
    pub ior: f32,
    pub emission: V3,
    /// Texture indices into [`World::textures`] (`NO_TEX` = none).
    pub tex_base: u32,
    pub tex_normal: u32,
    pub tex_rough: u32,
    pub normal_strength: f32,
}

/// Sentinel for "no texture".
pub const NO_TEX: u32 = u32::MAX;

/// Surface parameters after texture lookup at a hit point.
#[derive(Debug, Clone, Copy)]
pub struct Shade {
    pub base: V3,
    pub alpha: f32,
    pub metallic: f32,
    /// Shading normal with the normal map applied (unflipped, same side as the geometric normal).
    pub ns: V3,
}

impl Mat {
    fn from_material(m: &Material) -> Self {
        let r = m.roughness.clamp(0.0, 1.0);
        let ior = m.ior.clamp(1.0, 3.0);
        let f0 = ((ior - 1.0) / (ior + 1.0)).powi(2);
        let emission =
            if m.has_emissive() { srgb3_to_linear(m.emissive) * m.emissive_strength.max(0.0) } else { V3::ZERO };
        Self {
            base: V3::new(srgb_to_linear(m.color[0]), srgb_to_linear(m.color[1]), srgb_to_linear(m.color[2])),
            opacity: m.color[3].clamp(0.0, 1.0),
            metallic: m.metallic.clamp(0.0, 1.0),
            alpha: (r * r).max(crate::bsdf::MIN_ALPHA),
            transmission: m.transmission.clamp(0.0, 1.0),
            f0,
            ior,
            emission,
            tex_base: NO_TEX,
            tex_normal: NO_TEX,
            tex_rough: NO_TEX,
            normal_strength: m.textures.as_ref().map_or(1.0, |t| t.normal_strength),
        }
    }

    pub fn is_textured(&self) -> bool {
        self.tex_base != NO_TEX || self.tex_normal != NO_TEX || self.tex_rough != NO_TEX
    }

    /// Probability and per-channel weight of a ray passing straight through this surface
    /// (alpha cut-out + thin "architectural" glass transmission without refraction offset).
    ///
    /// Thin glass, per face: `(1 − F(θ)) · sqrt(colour)`, Schlick `F` from `ior`. Forma glass
    /// is a closed solid, so a pane has two faces and transmits `colour · (1 − F)²`
    /// (≈ 0.86–0.90 for clear float glass), matching the Cycles bridge's thin-glass shader.
    /// `cos` is |cos| of the angle between the ray and the surface normal.
    #[inline]
    pub fn pass_through(&self, cos: f32) -> V3 {
        if self.transmission <= 0.0 && self.opacity >= 1.0 {
            return V3::ZERO;
        }
        let m = (1.0 - cos.abs()).clamp(0.0, 1.0);
        let f = self.f0 + (1.0 - self.f0) * (m * m * m * m * m);
        let glass = self.base.map(|c| c.max(0.0).sqrt()) * (self.transmission * (1.0 - f) * (1.0 - self.metallic));
        V3::splat(1.0 - self.opacity) + glass * self.opacity
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Light {
    Point {
        p: V3,
        r: f32,
        intensity: V3,
    },
    Spot {
        p: V3,
        r: f32,
        dir: V3,
        cos_half: f32,
        smooth: f32,
        intensity: V3,
    },
    /// `dir` points toward the light; `cos_max` is the cosine of the disc's angular radius.
    Sun {
        dir: V3,
        cos_max: f32,
        irradiance: V3,
    },
    /// Rectangle centred at `c` with half-extent vectors `hu`, `hv`, emitting along `n` only.
    Area {
        c: V3,
        hu: V3,
        hv: V3,
        n: V3,
        radiance: V3,
        area: f32,
    },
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
        // Same orientation as the bridge's `aim()`: `to_track_quat("-Z", "Y")`, or `"X"` for
        // (near-)vertical views (|fwd.z| >= 0.999), so plan views are not mirrored.
        let (right, up) = if fwd.z.abs() < 0.999 { area_axes(fwd) } else { track_x_axes(fwd) };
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
    pub textures: Vec<Texture>,
    pub luts: Luts,
}

impl World {
    pub fn from_scene(scene: &Scene, aspect_w: u32, aspect_h: u32) -> Result<Self, String> {
        let k = scene.unit.meters_per_unit();
        let meshes = scene.collect_scene_meshes().map_err(|e| e.to_string())?;
        let mut tris = Vec::new();
        let mut prims = Vec::new();
        let mut mats = Vec::new();
        let mut notes = Vec::new();
        let (textures, tex_index) = load_textures(scene, &meshes, &mut notes);
        let default_mat = mats.len() as u32;
        mats.push(Mat::from_material(&Material::default()));
        let (mut lo, mut hi) = (V3::splat(f32::MAX), V3::splat(f32::MIN));

        for (_, mesh) in &meshes {
            let base = mats.len() as u32;
            for m in &mesh.materials {
                let mut rm = Mat::from_material(m);
                if let Some(t) = &m.textures {
                    let find = |k: &Option<String>| {
                        k.as_deref().and_then(|k| tex_index.iter().find(|(n, _)| n == k)).map_or(NO_TEX, |(_, i)| *i)
                    };
                    rm.tex_base = find(&t.base_color);
                    rm.tex_normal = find(&t.normal);
                    rm.tex_rough = find(&t.roughness);
                }
                mats.push(rm);
            }
            let corner_n = mesh.compute_corner_normals();
            let corner_uv = if mesh.materials.iter().any(|m| m.textures.is_some())
                || mesh.faces.iter().any(|f| !f.uvs.is_empty())
            {
                forma_core::export::texture_corner_uvs(mesh, k)
            } else {
                Vec::new()
            };
            for (fi, face) in mesh.faces.iter().enumerate() {
                let mat =
                    if (face.mat_id as usize) < mesh.materials.len() { base + face.mat_id as u32 } else { default_mat };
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
                        if v == V3::ZERO {
                            ng
                        } else {
                            v
                        }
                    });
                    for q in p {
                        lo = lo.min(q);
                        hi = hi.max(q);
                    }
                    let uv = match corner_uv.get(fi) {
                        Some(cu) if cu.len() == face.verts.len() => [cu[a], cu[b], cu[c]],
                        _ => [[0.0; 2]; 3],
                    };
                    let (tu, tv) = tangent_frame(p, uv, ng);
                    tris.push(Tri::new(p[0], p[1], p[2]));
                    prims.push(Prim { n, ng, mat, area: 0.5 * area2, uv, tu, tv });
                }
            }
        }
        if tris.is_empty() {
            return Err("scene has no renderable triangles".into());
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
            textures,
            luts: Luts::new(),
        })
    }

    /// Material parameters at a hit (`u`, `v` = barycentrics of corners 1 and 2).
    #[inline]
    pub fn shade(&self, pr: &Prim, m: &Mat, u: f32, v: f32, ns: V3) -> Shade {
        let mut s = Shade { base: m.base, alpha: m.alpha, metallic: m.metallic, ns };
        if !m.is_textured() {
            return s;
        }
        let w0 = 1.0 - u - v;
        let tu = pr.uv[0][0] * w0 + pr.uv[1][0] * u + pr.uv[2][0] * v;
        let tv = pr.uv[0][1] * w0 + pr.uv[1][1] * u + pr.uv[2][1] * v;
        if let Some(t) = self.textures.get(m.tex_base as usize) {
            s.base *= t.sample(tu, tv, self.luts.get(Encoding::Srgb));
        }
        if let Some(t) = self.textures.get(m.tex_rough as usize) {
            // glTF metallicRoughness: roughness = G (factor 1), metallic = B x factor.
            let c = t.sample(tu, tv, self.luts.get(Encoding::Linear));
            let r = c.y.clamp(0.0, 1.0);
            s.alpha = (r * r).max(crate::bsdf::MIN_ALPHA);
            s.metallic *= c.z.clamp(0.0, 1.0);
        }
        if let Some(t) = self.textures.get(m.tex_normal as usize) {
            let c = t.sample(tu, tv, self.luts.get(Encoding::Linear));
            let k = m.normal_strength;
            let (x, y, z) = ((2.0 * c.x - 1.0) * k, (2.0 * c.y - 1.0) * k, (2.0 * c.z - 1.0).max(0.0));
            // Gram-Schmidt the triangle tangent frame against the interpolated normal.
            let t_ = (pr.tu - ns * pr.tu.dot(ns)).norm();
            let b_ = (pr.tv - ns * pr.tv.dot(ns) - t_ * pr.tv.dot(t_)).norm();
            if t_ != V3::ZERO && b_ != V3::ZERO {
                let n = (t_ * x + b_ * y + ns * z).norm();
                if n != V3::ZERO {
                    s.ns = n;
                }
            }
        }
        s
    }
}

/// Unit tangent (`dp/du`) and image-up bitangent (`-dp/dv`) of a triangle from its UVs;
/// an arbitrary orthonormal pair when the UV mapping is degenerate.
fn tangent_frame(p: [V3; 3], uv: [[f32; 2]; 3], ng: V3) -> (V3, V3) {
    let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
    let (du1, dv1) = (uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]);
    let (du2, dv2) = (uv[2][0] - uv[0][0], uv[2][1] - uv[0][1]);
    let det = du1 * dv2 - du2 * dv1;
    if det.abs() > 1e-12 {
        let r = 1.0 / det;
        let dpdu = (e1 * dv2 - e2 * dv1) * r;
        let dpdv = (e2 * du1 - e1 * du2) * r;
        let (t, b) = (dpdu.norm(), (-dpdv).norm());
        if t != V3::ZERO && b != V3::ZERO {
            return (t, b);
        }
    }
    crate::math::onb(ng)
}

/// Decode every texture referenced by the scene's materials (in parallel).
fn load_textures(
    scene: &Scene,
    meshes: &[(String, std::borrow::Cow<'_, forma_core::PolyMesh>)],
    notes: &mut Vec<String>,
) -> (Vec<Texture>, Vec<(String, u32)>) {
    let mut keys: Vec<String> = Vec::new();
    for (_, mesh) in meshes {
        for m in &mesh.materials {
            if let Some(t) = &m.textures {
                for k in t.keys() {
                    if !keys.iter().any(|x| x == k) {
                        keys.push(k.to_string());
                    }
                }
            }
        }
    }
    let decode_one = |k: &String| -> Result<Texture, String> {
        let bytes = scene.texture(k).ok_or_else(|| format!("texture '{k}' missing from scene store"))?;
        crate::image::decode(bytes).map(Texture::new).map_err(|e| format!("texture '{k}': {e}"))
    };
    #[cfg(not(target_arch = "wasm32"))]
    let results: Vec<Result<Texture, String>> = std::thread::scope(|s| {
        let hs: Vec<_> = keys.iter().map(|k| s.spawn(move || decode_one(k))).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("texture decode panicked".into()))).collect()
    });
    #[cfg(target_arch = "wasm32")]
    let results: Vec<Result<Texture, String>> = keys.iter().map(decode_one).collect();
    let mut textures = Vec::new();
    let mut index = Vec::new();
    for (k, r) in keys.into_iter().zip(results) {
        match r {
            Ok(t) => {
                index.push((k, textures.len() as u32));
                textures.push(t);
            }
            Err(e) => notes.push(format!("{e}; map ignored")),
        }
    }
    (textures, index)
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

/// Camera axes `(right, up)` of Blender's `Vector(fwd).to_track_quat("-Z", "X")`.
fn track_x_axes(fwd: V3) -> (V3, V3) {
    let zl = -fwd;
    let z = V3::new(0.0, 0.0, 1.0);
    let r = z - zl * z.dot(zl);
    if r.len() > 1e-6 {
        let right = r.norm();
        (right, zl.cross(right))
    } else if fwd.z < 0.0 {
        (V3::new(-1.0, 0.0, 0.0), V3::new(0.0, -1.0, 0.0))
    } else {
        (V3::new(0.0, -1.0, 0.0), V3::new(-1.0, 0.0, 0.0))
    }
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
            Light::Area {
                c: p,
                hu: ax * (sx * 0.5),
                hv: ay * (sy * 0.5),
                n: d,
                radiance: color * (power * cal::AREA / area),
                area,
            }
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
    fn vertical_camera_axes_match_blender_probe() {
        // Values printed by Blender 5.3 for Vector(d).to_track_quat("-Z", "X").
        let cases = [
            (V3::new(0.0, 0.0, -1.0), V3::new(-1.0, 0.0, 0.0), V3::new(0.0, -1.0, 0.0)),
            (V3::new(0.3, 0.2, -30.0).norm(), V3::new(0.832, 0.555, 0.012), V3::new(-0.555, 0.832, 0.0)),
            (V3::new(0.0, 0.0, 1.0), V3::new(0.0, -1.0, 0.0), V3::new(-1.0, 0.0, 0.0)),
            (V3::new(0.001, 0.0, 1.0).norm(), V3::new(-1.0, 0.0, 0.001), V3::new(0.0, 1.0, 0.0)),
        ];
        for (d, x, y) in cases {
            let c = Cam::look(V3::ZERO, d, 40.0, [0.0, 0.0]);
            assert!((c.right - x).len() < 3e-3 && (c.up - y).len() < 3e-3, "d={d:?} got {:?} {:?}", c.right, c.up);
        }
    }

    #[test]
    fn camera_center_ray_is_forward_and_shift_moves_up() {
        let c = Cam::look(V3::ZERO, V3::new(1.0, 0.0, 0.0), 90.0, [0.0, 0.1]);
        let d = c.ray(50.0, 50.0, 100.0, 100.0);
        assert!(d.z > 0.1 && d.x > 0.9);
    }
}
