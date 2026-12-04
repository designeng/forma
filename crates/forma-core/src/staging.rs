//! Scene staging for photoreal rendering: cameras, lights, world environment, and render settings.
//!
//! Staging is pure metadata: it never touches geometry, invariants, or booleans. It travels with
//! the scene snapshot (so `rollback`/`undo`/strict auto-rollback restore it too) and is written to
//! `.glb` exports as standard glTF cameras + `KHR_lights_punctual` lights (for any glTF viewer)
//! plus a lossless `extras.forma_staging` block that the Blender/Cycles bridge reads back exactly.
//!
//! All positions are stored in model units, Z-up, exactly like part geometry.

use crate::math::Vec3;
use serde::{Deserialize, Serialize};

/// Default horizontal field of view (degrees): ~24 mm lens on a 36 mm full-frame sensor,
/// the usual starting point for interior photography.
pub const DEFAULT_HFOV_DEG: f64 = 73.7;

/// A perspective camera aimed from `pos` at `target` (Z-up).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub pos: Vec3,
    pub target: Vec3,
    /// Horizontal field of view in degrees (`1..=170`).
    pub hfov_deg: f64,
    /// Lens shift `(x, y)` as a fraction of the frame width. A vertical shift keeps verticals
    /// straight while reframing (two-point perspective, standard for architecture/interiors).
    pub shift: [f64; 2],
}

impl Camera {
    /// Focal length (mm) on a 36 mm sensor matching this camera's horizontal field of view.
    pub fn lens_mm(&self) -> f64 {
        18.0 / (self.hfov_deg.to_radians() * 0.5).tan()
    }

    /// Horizontal FOV (degrees) for a focal length in mm on a 36 mm sensor.
    pub fn hfov_from_lens_mm(lens_mm: f64) -> f64 {
        2.0 * (18.0 / lens_mm).atan().to_degrees()
    }
}

/// Light emitter kind.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum LightKind {
    /// Omni light; `radius` softens shadows.
    Point { radius: f64 },
    /// Cone light; `angle_deg` is the full cone angle, `blend` the soft edge fraction `0..=1`.
    Spot { radius: f64, angle_deg: f64, blend: f64 },
    /// Directional sunlight; `angle_deg` is the angular diameter of the sun disc (soft shadows).
    Sun { angle_deg: f64 },
    /// Rectangular area light (`size_x` × `size_y`, model units), e.g. a window portal or softbox.
    Area { size_x: f64, size_y: f64 },
}

impl LightKind {
    pub fn name(&self) -> &'static str {
        match self {
            LightKind::Point { .. } => "point",
            LightKind::Spot { .. } => "spot",
            LightKind::Sun { .. } => "sun",
            LightKind::Area { .. } => "area",
        }
    }
}

/// A light source. Point/spot/area lights emit along `target - pos`; suns only use the direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Light {
    #[serde(flatten)]
    pub kind: LightKind,
    pub pos: Vec3,
    pub target: Vec3,
    /// Display sRGB colour `0..=1`.
    pub color: [f32; 3],
    /// Watts for point/spot/area lights (Blender convention), W/m² irradiance for suns.
    pub power: f64,
}

/// World lighting behind and around the scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Environment {
    /// Physical daylight sky (Blender multiple-scattering sky). Angles in degrees;
    /// `sun_azimuth` is measured counter-clockwise from +X around +Z.
    Sky { sun_elevation: f64, sun_azimuth: f64, strength: f64, sun_disc: bool },
    /// Uniform background colour (display sRGB).
    Color { color: [f32; 3], strength: f64 },
    /// Equirectangular HDRI image (absolute path resolved at eval time), rotated around +Z.
    Hdri { path: String, strength: f64, rotation_deg: f64 },
}

/// Photoreal render settings consumed by the Blender bridge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderSettings {
    /// `cycles` (path traced, default) or `eevee` (fast rasterised preview).
    pub engine: String,
    pub samples: u32,
    pub width: u32,
    pub height: u32,
    pub denoise: bool,
    /// Exposure in stops.
    pub exposure: f64,
    /// AgX look: `none`, `punchy`, `base_contrast`, `medium_high_contrast`, `high_contrast`, ...
    pub look: String,
    /// Camera to render from (`None` = the most recently defined camera).
    pub camera: Option<String>,
    /// Max light bounces (Cycles).
    pub bounces: u32,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            engine: "cycles".into(),
            samples: 128,
            width: 1280,
            height: 720,
            denoise: true,
            exposure: 0.0,
            look: "medium_high_contrast".into(),
            camera: None,
            bounces: 8,
        }
    }
}

/// All staging state for a scene. Cheap to clone (tiny metadata).
///
/// Cameras and lights are small ordered lists (definition order) rather than maps: a scene
/// holds a handful of each, and `Vec` avoids instantiating B-tree code per element type.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Staging {
    /// Cameras in definition order (the last one is the default render camera).
    pub cameras: Vec<(String, Camera)>,
    /// Lights in definition order.
    pub lights: Vec<(String, Light)>,
    pub environment: Option<Environment>,
    pub render: RenderSettings,
}

impl Staging {
    pub fn is_empty(&self) -> bool {
        self.cameras.is_empty() && self.lights.is_empty() && self.environment.is_none() && self.render == RenderSettings::default()
    }

    pub fn camera(&self, name: &str) -> Option<&Camera> {
        self.cameras.iter().find(|(n, _)| n == name).map(|(_, c)| c)
    }

    pub fn light(&self, name: &str) -> Option<&Light> {
        self.lights.iter().find(|(n, _)| n == name).map(|(_, l)| l)
    }

    /// Define or redefine a camera; it becomes the most recent (default render) camera.
    pub fn set_camera(&mut self, name: impl Into<String>, cam: Camera) {
        let name = name.into();
        self.cameras.retain(|(n, _)| n != &name);
        self.cameras.push((name, cam));
    }

    /// Define a light, or replace an existing light of the same name in place.
    pub fn set_light(&mut self, name: impl Into<String>, light: Light) {
        let name = name.into();
        match self.lights.iter_mut().find(|(n, _)| n == &name) {
            Some(slot) => slot.1 = light,
            None => self.lights.push((name, light)),
        }
    }

    /// Remove a camera or light by name; returns whether anything was removed.
    pub fn remove(&mut self, name: &str) -> bool {
        let before = self.cameras.len() + self.lights.len();
        self.cameras.retain(|(n, _)| n != name);
        self.lights.retain(|(n, _)| n != name);
        self.cameras.len() + self.lights.len() != before
    }

    /// The camera a photo render uses: `render.camera` if set, else the last defined camera.
    pub fn active_camera(&self) -> Option<(&str, &Camera)> {
        let found = match self.render.camera.as_deref() {
            Some(want) => self.cameras.iter().find(|(n, _)| n == want),
            None => self.cameras.last(),
        };
        found.map(|(n, c)| (n.as_str(), c))
    }

    /// One-line compact summary for observations (empty when nothing is staged).
    pub fn summary(&self) -> Option<String> {
        if self.cameras.is_empty() && self.lights.is_empty() && self.environment.is_none() {
            return None;
        }
        let mut s = String::from("staging:");
        if !self.cameras.is_empty() {
            let active = self.active_camera().map(|(n, _)| n).unwrap_or("-");
            s.push_str(&format!(" cams={} (active={active})", self.cameras.len()));
        }
        if !self.lights.is_empty() {
            s.push_str(&format!(" lights={} [", self.lights.len()));
            let mut first = true;
            for kind in ["area", "point", "spot", "sun"] {
                let n = self.lights.iter().filter(|(_, l)| l.kind.name() == kind).count();
                if n > 0 {
                    if !first {
                        s.push(' ');
                    }
                    first = false;
                    s.push_str(&format!("{kind}:{n}"));
                }
            }
            s.push(']');
        }
        if let Some(env) = &self.environment {
            match env {
                Environment::Sky { sun_elevation, .. } => s.push_str(&format!(" env=sky(sun_elev={sun_elevation:.0})")),
                Environment::Color { .. } => s.push_str(" env=color"),
                Environment::Hdri { .. } => s.push_str(" env=hdri"),
            }
        }
        let r = &self.render;
        s.push_str(&format!(" render={} {}x{} spp={}", r.engine, r.width, r.height, r.samples));
        Some(s)
    }

    /// Lossless JSON for `extras.forma_staging`, with positions converted to metres (Z-up,
    /// identical to Blender world space after glTF import).
    pub fn to_extras_json(&self, meters_per_unit: f64) -> serde_json::Value {
        use serde_json::{json, Map, Value};
        let k = meters_per_unit;
        let v3 = |p: Vec3| json!([p.x * k, p.y * k, p.z * k]);
        // Build maps by insertion (not `collect()`), which keeps serde_json's sort code out.
        let mut cams = Map::new();
        for (n, c) in &self.cameras {
            cams.insert(
                n.clone(),
                json!({
                    "pos": v3(c.pos), "target": v3(c.target),
                    "hfov_deg": c.hfov_deg, "lens_mm": c.lens_mm(), "shift": c.shift,
                }),
            );
        }
        let mut lights = Map::new();
        for (n, l) in &self.lights {
            let mut o = Map::new();
            o.insert("kind".into(), Value::from(l.kind.name()));
            o.insert("pos".into(), v3(l.pos));
            o.insert("target".into(), v3(l.target));
            o.insert("color".into(), json!(l.color));
            o.insert("power".into(), Value::from(l.power));
            let (radius, angle, blend, size) = match l.kind {
                LightKind::Point { radius } => (Some(radius), None, None, None),
                LightKind::Spot { radius, angle_deg, blend } => (Some(radius), Some(angle_deg), Some(blend), None),
                LightKind::Sun { angle_deg } => (None, Some(angle_deg), None, None),
                LightKind::Area { size_x, size_y } => (None, None, None, Some([size_x * k, size_y * k])),
            };
            if let Some(r) = radius {
                o.insert("radius".into(), Value::from(r * k));
            }
            if let Some(a) = angle {
                o.insert("angle_deg".into(), Value::from(a));
            }
            if let Some(b) = blend {
                o.insert("blend".into(), Value::from(b));
            }
            if let Some(sz) = size {
                o.insert("size".into(), json!(sz));
            }
            lights.insert(n.clone(), Value::Object(o));
        }
        let active = self.active_camera().map(|(n, _)| n.to_string());
        json!({
            "version": 1,
            "cameras": cams,
            "active_camera": active,
            "lights": lights,
            "environment": self.environment,
            "render": self.render,
        })
    }
}

/// Approximate display-sRGB colour of a black body at `kelvin` (1000..40000 K),
/// normalised so the brightest channel is 1.0 (Tanner Helland fit).
pub fn kelvin_to_srgb(kelvin: f64) -> [f32; 3] {
    let t = kelvin.clamp(1000.0, 40000.0) / 100.0;
    let r = if t <= 66.0 { 255.0 } else { 329.698_727_446 * (t - 60.0).powf(-0.133_204_759_2) };
    let g = if t <= 66.0 {
        99.470_802_586_1 * t.ln() - 161.119_568_166_1
    } else {
        288.122_169_528_3 * (t - 60.0).powf(-0.075_514_849_2)
    };
    let b = if t >= 66.0 {
        255.0
    } else if t <= 19.0 {
        0.0
    } else {
        138.517_731_223_1 * (t - 10.0).ln() - 305.044_792_730_7
    };
    let c = [r.clamp(0.0, 255.0), g.clamp(0.0, 255.0), b.clamp(0.0, 255.0)];
    let m = c[0].max(c[1]).max(c[2]).max(1.0);
    [(c[0] / m) as f32, (c[1] / m) as f32, (c[2] / m) as f32]
}

/// Unit quaternion `[x, y, z, w]` orienting a glTF node so its local -Z axis looks from `eye`
/// toward `target` with local +Y as close to `up` as possible (all in glTF space).
pub(crate) fn look_at_quat(eye: [f64; 3], target: [f64; 3], up: [f64; 3]) -> [f64; 4] {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let norm = |a: [f64; 3]| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        if l > 1e-12 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 0.0, 0.0] }
    };
    let mut f = norm(sub(target, eye));
    if f == [0.0, 0.0, 0.0] {
        f = [0.0, 0.0, -1.0];
    }
    let mut r = norm(cross(f, up));
    if r == [0.0, 0.0, 0.0] {
        // Looking straight along `up`: pick any perpendicular.
        r = norm(cross(f, [1.0, 0.0, 0.0]));
        if r == [0.0, 0.0, 0.0] {
            r = norm(cross(f, [0.0, 0.0, 1.0]));
        }
    }
    let u = cross(r, f);
    let z = [-f[0], -f[1], -f[2]];
    // Rotation matrix with columns (r, u, z) -> quaternion.
    let (m00, m01, m02) = (r[0], u[0], z[0]);
    let (m10, m11, m12) = (r[1], u[1], z[1]);
    let (m20, m21, m22) = (r[2], u[2], z[2]);
    let tr = m00 + m11 + m22;
    let (x, y, zq, w);
    if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        w = 0.25 * s;
        x = (m21 - m12) / s;
        y = (m02 - m20) / s;
        zq = (m10 - m01) / s;
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        w = (m21 - m12) / s;
        x = 0.25 * s;
        y = (m01 + m10) / s;
        zq = (m02 + m20) / s;
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        w = (m02 - m20) / s;
        x = (m01 + m10) / s;
        y = 0.25 * s;
        zq = (m12 + m21) / s;
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        w = (m10 - m01) / s;
        x = (m02 + m20) / s;
        y = (m12 + m21) / s;
        zq = 0.25 * s;
    }
    let l = (x * x + y * y + zq * zq + w * w).sqrt().max(1e-12);
    [x / l, y / l, zq / l, w / l]
}

/// glTF nodes, cameras, and `KHR_lights_punctual` lights for `staging`, in glTF space.
pub(crate) struct GltfStagingNodes {
    pub nodes: Vec<serde_json::Value>,
    pub cameras: Vec<serde_json::Value>,
    pub lights: Vec<serde_json::Value>,
}

/// Convert staging into glTF nodes (`yup` converts Z-up model space to glTF Y-up; `k` = metres per unit).
pub(crate) fn gltf_staging_nodes(staging: &Staging, yup: bool, k: f64) -> GltfStagingNodes {
    let conv = |p: Vec3| -> [f64; 3] {
        if yup { [p.x * k, p.z * k, -p.y * k] } else { [p.x * k, p.y * k, p.z * k] }
    };
    let up = if yup { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let aspect = staging.render.width.max(1) as f64 / staging.render.height.max(1) as f64;
    let mut out = GltfStagingNodes { nodes: Vec::new(), cameras: Vec::new(), lights: Vec::new() };

    for (name, c) in &staging.cameras {
        let hfov = c.hfov_deg.to_radians();
        let yfov = 2.0 * ((hfov * 0.5).tan() / aspect).atan();
        let ci = out.cameras.len();
        out.cameras.push(serde_json::json!({
            "name": name,
            "type": "perspective",
            "perspective": { "yfov": yfov, "aspectRatio": aspect, "znear": 0.01 }
        }));
        let eye = conv(c.pos);
        out.nodes.push(serde_json::json!({
            "name": name,
            "camera": ci,
            "translation": eye,
            "rotation": look_at_quat(eye, conv(c.target), up),
        }));
    }

    for (name, l) in &staging.lights {
        let lin = [
            crate::export::srgb_to_linear(l.color[0]),
            crate::export::srgb_to_linear(l.color[1]),
            crate::export::srgb_to_linear(l.color[2]),
        ];
        // Blender's glTF convention: W = cd * 4π / 683 (point/spot), W/m² = lux / 683 (sun).
        let khr = match l.kind {
            LightKind::Point { .. } => Some(serde_json::json!({
                "name": name, "type": "point", "color": lin,
                "intensity": l.power * 683.0 / (4.0 * std::f64::consts::PI),
            })),
            LightKind::Spot { angle_deg, blend, .. } => {
                let outer = (angle_deg.to_radians() * 0.5).clamp(1e-3, std::f64::consts::FRAC_PI_2);
                let inner = (outer * (1.0 - blend.clamp(0.0, 1.0))).min(outer - 1e-4).max(0.0);
                Some(serde_json::json!({
                    "name": name, "type": "spot", "color": lin,
                    "intensity": l.power * 683.0 / (4.0 * std::f64::consts::PI),
                    "spot": { "innerConeAngle": inner, "outerConeAngle": outer }
                }))
            }
            LightKind::Sun { .. } => Some(serde_json::json!({
                "name": name, "type": "directional", "color": lin, "intensity": l.power * 683.0,
            })),
            // Area lights have no KHR_lights_punctual equivalent: extras only.
            LightKind::Area { .. } => None,
        };
        let eye = conv(l.pos);
        let mut node = serde_json::json!({
            "name": name,
            "translation": eye,
            "rotation": look_at_quat(eye, conv(l.target), up),
        });
        if let Some(def) = khr {
            let li = out.lights.len();
            out.lights.push(def);
            node["extensions"] = serde_json::json!({ "KHR_lights_punctual": { "light": li } });
        } else {
            node["extras"] = serde_json::json!({ "forma_light": name });
        }
        out.nodes.push(node);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
        let [x, y, z, w] = q;
        let u = [x, y, z];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };
        let t = cross(u, v);
        let t = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
        let c = cross(u, t);
        [v[0] + w * t[0] + c[0], v[1] + w * t[1] + c[1], v[2] + w * t[2] + c[2]]
    }

    #[test]
    fn look_at_points_minus_z_at_target() {
        for (eye, target) in [
            ([0.0, 1.6, 0.0], [3.0, 1.0, -4.0]),
            ([1.0, 2.0, 3.0], [1.0, 0.0, 3.0]), // straight down
            ([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
        ] {
            let q = look_at_quat(eye, target, [0.0, 1.0, 0.0]);
            let f = rotate(q, [0.0, 0.0, -1.0]);
            let d = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            for i in 0..3 {
                assert!((f[i] - d[i] / l).abs() < 1e-9, "eye={eye:?} target={target:?} f={f:?}");
            }
        }
    }

    #[test]
    fn kelvin_is_warm_to_cool() {
        let warm = kelvin_to_srgb(2700.0);
        let cool = kelvin_to_srgb(9000.0);
        assert!(warm[0] > warm[2] && (warm[0] - 1.0).abs() < 1e-6);
        assert!(cool[2] > cool[0]);
        let d65 = kelvin_to_srgb(6600.0);
        assert!(d65.iter().all(|c| *c > 0.9));
    }

    #[test]
    fn lens_fov_roundtrip() {
        let c = Camera { pos: Vec3::ZERO, target: Vec3::X, hfov_deg: Camera::hfov_from_lens_mm(24.0), shift: [0.0; 2] };
        assert!((c.lens_mm() - 24.0).abs() < 1e-9);
        assert!((c.hfov_deg - DEFAULT_HFOV_DEG).abs() < 0.1);
    }
}
