//! World lighting: importance-sampled equirectangular environment maps (uniform colour,
//! baked physical sky, Radiance `.hdr` images).
//!
//! Directions are Z-up world space. Mapping follows Blender's equirectangular convention:
//! `u = 0.5 - atan2(y, x) / 2π` (image centre looks along +X), `v` from the zenith (top row) down.

use crate::math::{srgb3_to_linear, V3, PI};

/// Equirectangular radiance map with a 2D piecewise-constant sampling distribution.
pub struct EnvMap {
    w: usize,
    h: usize,
    texels: Vec<V3>,
    /// Rotation around +Z applied to lookup directions (radians).
    rot: f32,
    /// Marginal CDF over rows (`h + 1` entries).
    row_cdf: Vec<f32>,
    /// Conditional CDFs per row (`h * (w + 1)` entries).
    col_cdf: Vec<f32>,
    /// Sum of all sampling weights (for pdfs).
    total: f32,
}

impl EnvMap {
    pub fn constant(c: V3) -> Self {
        Self::from_texels(1, 1, vec![c], 0.0)
    }

    pub fn from_texels(w: usize, h: usize, texels: Vec<V3>, rot: f32) -> Self {
        let mut row_cdf = Vec::with_capacity(h + 1);
        let mut col_cdf = Vec::with_capacity(h * (w + 1));
        let mut acc_rows = 0.0f32;
        row_cdf.push(0.0);
        for y in 0..h {
            let theta = PI * (y as f32 + 0.5) / h as f32;
            let s = theta.sin();
            let mut acc = 0.0f32;
            col_cdf.push(0.0);
            for x in 0..w {
                // Small floor keeps every texel reachable (unbiased MIS with BSDF sampling).
                acc += (texels[y * w + x].lum().max(0.0) + 1e-6) * s;
                col_cdf.push(acc);
            }
            acc_rows += acc;
            row_cdf.push(acc_rows);
        }
        Self { w, h, texels, rot, row_cdf, col_cdf, total: acc_rows.max(1e-30) }
    }

    #[inline]
    fn dir_to_uv(&self, d: V3) -> (f32, f32) {
        let phi = d.y.atan2(d.x) + self.rot;
        let mut u = 0.5 - phi / (2.0 * PI);
        u -= u.floor();
        let v = d.z.clamp(-1.0, 1.0).acos() / PI;
        (u, v)
    }

    #[inline]
    fn uv_to_dir(&self, u: f32, v: f32) -> V3 {
        let phi = (0.5 - u) * 2.0 * PI - self.rot;
        let theta = v * PI;
        let st = theta.sin();
        V3::new(st * phi.cos(), st * phi.sin(), theta.cos())
    }

    #[inline]
    fn texel_index(&self, u: f32, v: f32) -> (usize, usize) {
        let x = ((u * self.w as f32) as usize).min(self.w - 1);
        let y = ((v * self.h as f32) as usize).min(self.h - 1);
        (x, y)
    }

    /// Radiance arriving from direction `d` (pointing away from the scene).
    #[inline]
    pub fn eval(&self, d: V3) -> V3 {
        let (u, v) = self.dir_to_uv(d);
        let (x, y) = self.texel_index(u, v);
        self.texels[y * self.w + x]
    }

    /// Solid-angle pdf of [`EnvMap::sample`] producing direction `d`.
    pub fn pdf(&self, d: V3) -> f32 {
        let (u, v) = self.dir_to_uv(d);
        let (x, y) = self.texel_index(u, v);
        let s = (PI * (y as f32 + 0.5) / self.h as f32).sin();
        let st = (v * PI).sin();
        if st <= 1e-6 {
            return 0.0;
        }
        let wgt = (self.texels[y * self.w + x].lum().max(0.0) + 1e-6) * s;
        let p_texel = wgt / self.total;
        p_texel * (self.w * self.h) as f32 / (2.0 * PI * PI * st)
    }

    /// Importance-sample a direction: `(dir, radiance, pdf)`.
    pub fn sample(&self, u1: f32, u2: f32) -> Option<(V3, V3, f32)> {
        let y = find_interval(&self.row_cdf, u1 * self.total);
        let row = &self.col_cdf[y * (self.w + 1)..(y + 1) * (self.w + 1)];
        let row_total = row[self.w];
        let x = find_interval(row, u2 * row_total);
        // Jitter within the texel (reuse the leftover fraction of each uniform variable).
        let fy = {
            let a = self.row_cdf[y];
            let b = self.row_cdf[y + 1];
            if b > a { ((u1 * self.total - a) / (b - a)).clamp(0.0, 1.0) } else { 0.5 }
        };
        let fx = {
            let a = row[x];
            let b = row[x + 1];
            if b > a { ((u2 * row_total - a) / (b - a)).clamp(0.0, 1.0) } else { 0.5 }
        };
        let u = (x as f32 + fx) / self.w as f32;
        let v = (y as f32 + fy) / self.h as f32;
        let d = self.uv_to_dir(u, v);
        let pdf = self.pdf(d);
        (pdf > 0.0).then(|| (d, self.texels[y * self.w + x], pdf))
    }
}

/// Largest `i` with `cdf[i] <= x` (clamped to a valid bucket).
fn find_interval(cdf: &[f32], x: f32) -> usize {
    let n = cdf.len() - 1;
    let i = cdf.partition_point(|&c| c <= x);
    i.saturating_sub(1).min(n - 1)
}

// ---------------------------------------------------------------------------------------------
// Physical daylight sky (single-scattering Rayleigh + Mie, Nishita 1993).
// ---------------------------------------------------------------------------------------------

const R_EARTH: f32 = 6_360e3;
const R_ATM: f32 = 6_420e3;
const H_R: f32 = 7_994.0;
const H_M: f32 = 1_200.0;
const BETA_R: V3 = V3::new(5.8e-6, 13.5e-6, 33.1e-6);
const BETA_M: f32 = 21e-6;
const MIE_G: f32 = 0.76;
/// Base scale of the single-scattering integral.
pub const SKY_SCALE: f32 = 20.0;
/// Sun disc irradiance (W/m², perpendicular, before atmospheric extinction) at `strength=1`,
/// fitted to Blender 5.3 `MULTIPLE_SCATTERING` sky (floor irradiance at sun elevations 10–60°).
pub const SUN_DISC_IRRADIANCE: V3 = V3::new(168.0, 156.0, 155.0);

/// Empirical correction of the single-scattering sky toward Blender's multiple-scattering
/// sky, least-squares fitted on 45 view/sun directions (Blender 5.3, residual RMS ≈ 12–17%):
/// `k · (1 + A·e^(−view_elev/6°)) · sin(sun_elev)^0.2 · e^(−0.15·cos∠(view, sun))`.
fn ms_fit(d: V3, sun: V3) -> V3 {
    const K: V3 = V3::new(14.22, 15.22, 18.14);
    const A: V3 = V3::new(0.8, 0.8, 1.8);
    let ve = d.z.clamp(0.0, 1.0).asin().to_degrees();
    let horizon = (-ve / 6.0).exp();
    let sun_el = sun.z.clamp(0.0087, 1.0);
    let s = sun_el.powf(0.2) * (-0.15 * d.dot(sun)).exp();
    V3::new(1.0 + A.x * horizon, 1.0 + A.y * horizon, 1.0 + A.z * horizon) * K * s * twilight_blue(sun)
}

/// Low-sun blue correction. Blender's multiple-scattering sky stays blue at sunset (light
/// scattered many times plus ozone absorption); a single-scattering sky turns orange. Measured
/// blue deficit of this model vs Blender 5.3 (ground irradiance + sky radiance, sun azimuth
/// 245°): ×0.45 at −2°, ×0.52 at 0°, ×0.77 at 3°, ×0.91 at 8°, ≈1 from 20° up.
fn twilight_blue(sun: V3) -> V3 {
    let el = sun.z.clamp(-1.0, 1.0).asin().to_degrees();
    V3::new(1.0, 1.0, 1.0 + 1.2 * (-(el + 2.0).max(0.0) / 4.0).exp())
}
/// Angular diameter of Blender's sky sun disc (degrees).
pub const SUN_DISC_DEG: f32 = 0.545;

fn ray_sphere_exit(o: V3, d: V3, r: f32) -> Option<f32> {
    let b = o.dot(d);
    let c = o.dot(o) - r * r;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let t1 = -b + s;
    (t1 > 0.0).then_some(t1)
}

fn optical_depth(o: V3, d: V3, steps: usize) -> Option<(f32, f32)> {
    // Rays that hit the planet see no direct sunlight.
    let b = o.dot(d);
    let c = o.dot(o) - R_EARTH * R_EARTH;
    if b < 0.0 && b * b - c > 0.0 {
        return None;
    }
    let t = ray_sphere_exit(o, d, R_ATM)?;
    let ds = t / steps as f32;
    let (mut r, mut m) = (0.0, 0.0);
    for i in 0..steps {
        let p = o + d * ((i as f32 + 0.5) * ds);
        let h = (p.len() - R_EARTH).max(0.0);
        r += (-h / H_R).exp() * ds;
        m += (-h / H_M).exp() * ds;
    }
    Some((r, m))
}

#[inline]
fn extinction(od_r: f32, od_m: f32) -> V3 {
    (BETA_R * od_r + V3::splat(BETA_M * 1.1 * od_m)).map(|t| (-t).exp())
}

/// Relative single-scattered sky radiance for view `d` and sun direction `sun` (both unit).
fn sky_radiance(d: V3, sun: V3) -> V3 {
    let o = V3::new(0.0, 0.0, R_EARTH + 1.0);
    let Some(tmax) = ray_sphere_exit(o, d, R_ATM) else { return V3::ZERO };
    const STEPS: usize = 16;
    let ds = tmax / STEPS as f32;
    let (mut od_r, mut od_m) = (0.0f32, 0.0f32);
    let (mut sum_r, mut sum_m) = (V3::ZERO, V3::ZERO);
    for i in 0..STEPS {
        let p = o + d * ((i as f32 + 0.5) * ds);
        let h = (p.len() - R_EARTH).max(0.0);
        let hr = (-h / H_R).exp() * ds;
        let hm = (-h / H_M).exp() * ds;
        od_r += hr;
        od_m += hm;
        if let Some((lr, lm)) = optical_depth(p, sun, 8) {
            let att = extinction(od_r + lr, od_m + lm);
            sum_r += att * hr;
            sum_m += att * hm;
        }
    }
    let mu = d.dot(sun);
    let phase_r = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
    let g = MIE_G;
    let phase_m = 3.0 / (8.0 * PI) * ((1.0 - g * g) * (1.0 + mu * mu))
        / ((2.0 + g * g) * (1.0 + g * g - 2.0 * g * mu).max(1e-6).powf(1.5));
    (sum_r * BETA_R * phase_r + sum_m * (BETA_M * phase_m)) * SKY_SCALE
}

/// Sun direction (unit, pointing toward the sun) from elevation/azimuth in degrees
/// (azimuth counter-clockwise from +X around +Z).
pub fn sun_direction(elev_deg: f64, azim_deg: f64) -> V3 {
    let (e, a) = (elev_deg.to_radians() as f32, azim_deg.to_radians() as f32);
    V3::new(e.cos() * a.cos(), e.cos() * a.sin(), e.sin())
}

/// Atmospheric transmittance toward the sun from ground level.
pub fn sun_transmittance(sun: V3) -> V3 {
    let o = V3::new(0.0, 0.0, R_EARTH + 1.0);
    match optical_depth(o, sun, 32) {
        Some((r, m)) => extinction(r, m),
        None => V3::ZERO,
    }
}

/// Bake the sky (without the sun disc) into an equirectangular map.
pub fn bake_sky(sun: V3, strength: f32, w: usize, h: usize) -> EnvMap {
    let probe = EnvMap { w, h, texels: Vec::new(), rot: 0.0, row_cdf: Vec::new(), col_cdf: Vec::new(), total: 1.0 };
    let mut tex = vec![V3::ZERO; w * h];
    for y in 0..h {
        for x in 0..w {
            let d = probe.uv_to_dir((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let c = if d.z >= 0.0 {
                sky_radiance(d, sun) * ms_fit(d, sun)
            } else {
                // Below the horizon: the horizon's brightness in Blender's dark-blue ground tint
                // (its hue is not carried over: toward a low sun it would make an orange ground).
                let hz = V3::new(d.x, d.y, 0.02).norm();
                let depr = (-d.z).clamp(0.0, 1.0).asin().to_degrees();
                let tint = V3::new(0.25, 0.37, 0.72);
                let l = (sky_radiance(hz, sun) * ms_fit(hz, sun)).lum();
                tint * (l / tint.lum()) * 0.37 * (0.4 * (-depr / 4.0).exp() + 0.01)
            };
            tex[y * w + x] = c * strength;
        }
    }
    EnvMap::from_texels(w, h, tex, 0.0)
}

/// Uniform world colour from display sRGB.
pub fn color_env(color: [f32; 3], strength: f64) -> EnvMap {
    EnvMap::constant(srgb3_to_linear(color) * strength as f32)
}

// ---------------------------------------------------------------------------------------------
// Radiance RGBE (.hdr) reader.
// ---------------------------------------------------------------------------------------------

/// Decode a Radiance `.hdr` (RGBE, flat or new-style RLE) into linear texels `(w, h, data)`.
pub fn decode_hdr(bytes: &[u8]) -> Result<(usize, usize, Vec<V3>), String> {
    let mut pos = 0usize;
    let line = |pos: &mut usize| -> Result<String, String> {
        let start = *pos;
        while *pos < bytes.len() && bytes[*pos] != b'\n' {
            *pos += 1;
        }
        if *pos >= bytes.len() {
            return Err("truncated .hdr header".into());
        }
        let s = String::from_utf8_lossy(&bytes[start..*pos]).into_owned();
        *pos += 1;
        Ok(s)
    };
    let magic = line(&mut pos)?;
    if !magic.starts_with("#?") {
        return Err("not a Radiance .hdr file".into());
    }
    loop {
        let l = line(&mut pos)?;
        if l.trim().is_empty() {
            break;
        }
        if l.starts_with("FORMAT=") && !l.contains("32-bit_rle_rgbe") {
            return Err(format!("unsupported .hdr format '{l}' (only RGBE)"));
        }
    }
    let res = line(&mut pos)?;
    let parts: Vec<&str> = res.split_whitespace().collect();
    if parts.len() != 4 || parts[0] != "-Y" || parts[2] != "+X" {
        return Err(format!("unsupported .hdr orientation '{res}'"));
    }
    let h: usize = parts[1].parse().map_err(|_| "bad .hdr height")?;
    let w: usize = parts[3].parse().map_err(|_| "bad .hdr width")?;
    if w == 0 || h == 0 || w.saturating_mul(h) > 64 << 20 {
        return Err("bad .hdr size".into());
    }
    let mut out = Vec::with_capacity(w * h);
    let mut scan = vec![[0u8; 4]; w];
    for _ in 0..h {
        let b = bytes.get(pos..pos + 4).ok_or("truncated .hdr data")?;
        let rle = (8..32768).contains(&w) && b[0] == 2 && b[1] == 2 && (((b[2] as usize) << 8) | b[3] as usize) == w;
        if rle {
            pos += 4;
            for ch in 0..4 {
                let mut x = 0;
                while x < w {
                    let c = *bytes.get(pos).ok_or("truncated .hdr rle")? as usize;
                    pos += 1;
                    if c > 128 {
                        let n = c - 128;
                        let v = *bytes.get(pos).ok_or("truncated .hdr rle")?;
                        pos += 1;
                        if x + n > w {
                            return Err("bad .hdr rle run".into());
                        }
                        for px in &mut scan[x..x + n] {
                            px[ch] = v;
                        }
                        x += n;
                    } else {
                        let n = c;
                        if n == 0 || x + n > w {
                            return Err("bad .hdr rle literal".into());
                        }
                        let src = bytes.get(pos..pos + n).ok_or("truncated .hdr rle")?;
                        for (px, &v) in scan[x..x + n].iter_mut().zip(src) {
                            px[ch] = v;
                        }
                        pos += n;
                        x += n;
                    }
                }
            }
        } else {
            for px in scan.iter_mut() {
                let b = bytes.get(pos..pos + 4).ok_or("truncated .hdr data")?;
                px.copy_from_slice(b);
                pos += 4;
            }
        }
        for px in &scan {
            if px[3] == 0 {
                out.push(V3::ZERO);
            } else {
                let f = 2f32.powi(px[3] as i32 - 136);
                out.push(V3::new(px[0] as f32 * f, px[1] as f32 * f, px[2] as f32 * f));
            }
        }
    }
    Ok((w, h, out))
}

/// Load an `.hdr` file as an environment map.
pub fn hdri_env(path: &str, strength: f64, rotation_deg: f64) -> Result<EnvMap, String> {
    let lower = path.to_lowercase();
    if !lower.ends_with(".hdr") {
        return Err(format!("lucerna reads Radiance .hdr environments only (got '{path}')"));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read HDRI '{path}': {e}"))?;
    let (w, h, mut tex) = decode_hdr(&bytes)?;
    let s = strength as f32;
    for t in &mut tex {
        *t *= s;
    }
    Ok(EnvMap::from_texels(w, h, tex, rotation_deg.to_radians() as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Rng;

    #[test]
    fn env_sampling_pdf_integrates_to_one() {
        let sun = sun_direction(30.0, 45.0);
        let env = bake_sky(sun, 1.0, 64, 32);
        // E[1/pdf] over pdf-distributed samples = 4π (total solid angle).
        let mut rng = Rng::new(1, 2);
        let n = 100_000;
        let mut acc = 0.0f64;
        for _ in 0..n {
            if let Some((_, _, pdf)) = env.sample(rng.f(), rng.f()) {
                acc += 1.0 / pdf as f64;
            }
        }
        let est = acc / n as f64;
        assert!((est - 4.0 * std::f64::consts::PI).abs() < 0.3, "∫ = {est}");
    }

    #[test]
    fn sample_dir_roundtrips_through_eval_uv() {
        let tex: Vec<V3> = (0..32 * 16).map(|i| V3::splat(i as f32)).collect();
        let env = EnvMap::from_texels(32, 16, tex, 0.4);
        let mut rng = Rng::new(5, 6);
        for _ in 0..1000 {
            let (d, c, _) = env.sample(rng.f(), rng.f()).expect("sample");
            assert!((env.eval(d) - c).len() < 1e-3);
        }
    }

    #[test]
    fn sky_is_blue_overhead_and_sun_is_reddened_at_dusk() {
        let sun = sun_direction(45.0, 0.0);
        let zen = sky_radiance(V3::new(0.0, 0.0, 1.0), sun);
        assert!(zen.z > zen.x);
        let t_noon = sun_transmittance(sun_direction(80.0, 0.0));
        let t_dusk = sun_transmittance(sun_direction(3.0, 0.0));
        assert!(t_dusk.x / t_dusk.z > t_noon.x / t_noon.z);
    }

    #[test]
    fn hdr_flat_decode() {
        let mut f = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n".to_vec();
        f.extend_from_slice(&[128, 64, 0, 129, 0, 0, 0, 0]);
        let (w, h, t) = decode_hdr(&f).expect("decode");
        assert_eq!((w, h), (2, 1));
        assert!((t[0].x - 1.0).abs() < 1e-6 && (t[0].y - 0.5).abs() < 1e-6);
        assert_eq!(t[1], V3::ZERO);
    }
}
