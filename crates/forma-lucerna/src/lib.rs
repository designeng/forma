//! **Lucerna** — a zero-dependency, pure-Rust path tracer for Forma scenes.
//!
//! Renders the same staging (cameras, point/spot/sun/area lights, sky/colour/HDRI world,
//! render settings) that the Blender Cycles bridge consumes, without Blender or a GPU:
//! binned-SAH BVH, GGX + Lambert principled BSDF, next-event estimation with MIS,
//! importance-sampled environments, thin architectural glass, and AgX display transform.
//!
//! ```no_run
//! # fn demo(scene: &forma_core::Scene) -> Result<(), String> {
//! let summary = forma_lucerna::render_to_path(scene, std::path::Path::new("photo.png"))?;
//! println!("{summary}");
//! # Ok(()) }
//! ```

pub mod bsdf;
pub mod bvh;
pub mod denoise;
pub mod env;
pub mod image;
pub mod integrator;
pub mod math;
pub mod texture;
pub mod tonemap;
pub mod world;

use forma_core::{RenderSettings, Scene};
use math::{hash64, Rng, V3};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use world::World;

/// Engine name accepted by `render(engine=...)`.
pub const ENGINE: &str = "lucerna";

/// Render options (defaults follow the scene's [`RenderSettings`]).
#[derive(Debug, Clone)]
pub struct Options {
    pub width: u32,
    pub height: u32,
    pub spp: u32,
    pub max_bounces: u32,
    pub seed: u64,
    /// Worker threads (`0` = all available cores).
    pub threads: usize,
    /// Cycles-style indirect sample clamp (`0` = off).
    pub clamp_indirect: f32,
    /// Run the feature-guided à-trous denoiser on the result.
    pub denoise: bool,
}

/// Indirect sample clamp, in scene-linear radiance (override: `FORMA_CLAMP_INDIRECT`, 0 = off).
/// Forma lights are physical, so a sunlit floor is ~35 W/(sr·m²): Blender's usual clamp of 10
/// cut 13–32 % of a daylit room's bounce light (and shifted its colour). 100 is bias-free for
/// physically lit interiors while still catching paths that see the sun disc (~10⁷).
fn clamp_indirect_env() -> f32 {
    std::env::var("FORMA_CLAMP_INDIRECT").ok().and_then(|v| v.parse().ok()).unwrap_or(100.0)
}

impl Options {
    pub fn from_settings(rs: &RenderSettings) -> Self {
        Self {
            width: rs.width.clamp(1, 16384),
            height: rs.height.clamp(1, 16384),
            spp: rs.samples.max(1),
            max_bounces: rs.bounces,
            seed: 0,
            threads: 0,
            clamp_indirect: clamp_indirect_env(),
            denoise: rs.denoise,
        }
    }
}

/// Scene-linear Rec.709 HDR image.
#[derive(Debug, Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<V3>,
    /// The raw Monte Carlo estimate before denoising (`None` when not denoised).
    pub noisy: Option<Vec<V3>>,
    /// Denoising features: first-hit albedo and shading normal.
    pub albedo: Vec<V3>,
    pub normal: Vec<V3>,
}

impl Image {
    /// Display-encoded 8-bit sRGB via AgX.
    pub fn to_srgb8(&self, exposure: f32, look: &str) -> Vec<u8> {
        Self::encode_srgb8(&self.rgb, exposure, look)
    }

    /// AgX display encoding of any linear buffer.
    pub fn encode_srgb8(rgb: &[V3], exposure: f32, look: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(rgb.len() * 3);
        for (i, c) in rgb.iter().enumerate() {
            let v = tonemap::agx(*c, exposure, look);
            // Ordered dither (±0.5 LSB) to avoid banding in smooth gradients.
            let dith = (hash64(i as u64) & 0xff) as f32 / 255.0 - 0.5;
            for ch in [v.x, v.y, v.z] {
                out.push((ch * 255.0 + 0.5 + dith).clamp(0.0, 255.0) as u8);
            }
        }
        out
    }

    /// Mean linear colour over a pixel rectangle `[x0, x1) × [y0, y1)`.
    pub fn mean(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> V3 {
        let mut acc = V3::ZERO;
        let mut n = 0u32;
        for y in y0..y1.min(self.height) {
            for x in x0..x1.min(self.width) {
                acc += self.rgb[(y * self.width + x) as usize];
                n += 1;
            }
        }
        if n == 0 {
            V3::ZERO
        } else {
            acc / n as f32
        }
    }

    /// Little-endian PFM (linear float RGB, bottom-to-top rows).
    pub fn to_pfm(&self) -> Vec<u8> {
        let mut out = format!("PF\n{} {}\n-1.0\n", self.width, self.height).into_bytes();
        for y in (0..self.height).rev() {
            for x in 0..self.width {
                let c = self.rgb[(y * self.width + x) as usize];
                for v in [c.x, c.y, c.z] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }
}

/// Render statistics.
#[derive(Debug, Clone)]
pub struct Stats {
    pub triangles: usize,
    pub lights: usize,
    pub emitters: usize,
    pub seconds: f64,
    pub threads: usize,
    pub notes: Vec<String>,
}

/// Path-trace `scene` from its active (or automatic) camera.
pub fn render(scene: &Scene, opts: &Options) -> Result<(Image, Stats), String> {
    let t0 = Instant::now();
    let world = World::from_scene(scene, opts.width, opts.height)?;
    let tracer = integrator::Tracer::new(&world, opts.max_bounces, opts.clamp_indirect);
    let (w, h) = (opts.width as usize, opts.height as usize);
    const TILE: usize = 16;
    let tiles_x = w.div_ceil(TILE);
    let tiles = tiles_x * h.div_ceil(TILE);
    let threads = if opts.threads > 0 {
        opts.threads
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }
    .clamp(1, tiles.max(1));
    let next = AtomicUsize::new(0);
    let spp = opts.spp.max(1);
    let inv_spp = 1.0 / spp as f32;
    let seed = hash64(opts.seed ^ 0x006c_7563_6572_6e61);
    let cam = world.cam;
    let (fw, fh) = (w as f32, h as f32);

    let work = || {
        let mut done: Vec<(usize, Vec<Px>)> = Vec::new();
        loop {
            let t = next.fetch_add(1, Ordering::Relaxed);
            if t >= tiles {
                break;
            }
            let (tx, ty) = (t % tiles_x * TILE, t / tiles_x * TILE);
            let mut buf: Vec<Px> = Vec::with_capacity(TILE * TILE);
            for y in ty..(ty + TILE).min(h) {
                for x in tx..(tx + TILE).min(w) {
                    let pix = (y * w + x) as u64;
                    let mut rng = Rng::new(hash64(seed ^ pix), pix);
                    let mut px = Px::default();
                    let mut lum2 = 0.0f64;
                    for _ in 0..spp {
                        // Importance-sampled pixel filter, identical to Cycles' default.
                        let jx = pixel_filter(rng.f());
                        let jy = pixel_filter(rng.f());
                        let d = cam.ray(x as f32 + 0.5 + jx, y as f32 + 0.5 + jy, fw, fh);
                        let (c, aov) = tracer.radiance_aov(cam.pos, d, &mut rng);
                        if c.is_finite() {
                            px.color += c;
                            lum2 += (c.lum() as f64).powi(2);
                        }
                        px.albedo += aov.albedo;
                        px.normal += aov.normal;
                        px.depth += aov.depth;
                    }
                    px.color *= inv_spp;
                    px.albedo *= inv_spp;
                    px.normal = px.normal.norm();
                    px.depth *= inv_spp;
                    // Variance of the pixel mean.
                    let m = px.color.lum() as f64;
                    let n = spp as f64;
                    px.variance = if spp > 1 {
                        ((lum2 / n - m * m).max(0.0) * n / (n - 1.0) / n) as f32
                    } else {
                        m as f32 * m as f32
                    };
                    buf.push(px);
                }
            }
            done.push((t, buf));
        }
        done
    };

    let mut pxs = vec![Px::default(); w * h];
    let mut place = |t: usize, buf: Vec<Px>| {
        let (tx, ty) = (t % tiles_x * TILE, t / tiles_x * TILE);
        let mut it = buf.into_iter();
        for y in ty..(ty + TILE).min(h) {
            for x in tx..(tx + TILE).min(w) {
                pxs[y * w + x] = it.next().unwrap_or_default();
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let results: Vec<Vec<(usize, Vec<Px>)>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        for (t, buf) in results.into_iter().flatten() {
            place(t, buf);
        }
    }
    #[cfg(target_arch = "wasm32")]
    for (t, buf) in work() {
        place(t, buf);
    }

    let color: Vec<V3> = pxs.iter().map(|p| p.color).collect();
    let albedo: Vec<V3> = pxs.iter().map(|p| p.albedo).collect();
    let normal: Vec<V3> = pxs.iter().map(|p| p.normal).collect();
    let (rgb, noisy) = if opts.denoise && w * h > 1 {
        let variance: Vec<f32> = pxs.iter().map(|p| p.variance).collect();
        let depth: Vec<f32> = pxs.iter().map(|p| p.depth).collect();
        let b = denoise::Buffers {
            width: w,
            height: h,
            color: &color,
            variance: &variance,
            albedo: &albedo,
            normal: &normal,
            depth: &depth,
        };
        (denoise::denoise(&b, denoise::Params::default()), Some(color))
    } else {
        (color, None)
    };
    let stats = Stats {
        triangles: world.prims.len(),
        lights: world.lights.len(),
        emitters: world.emitters.len(),
        seconds: t0.elapsed().as_secs_f64(),
        threads,
        notes: world.notes.clone(),
    };
    Ok((Image { width: opts.width, height: opts.height, rgb, noisy, albedo, normal }, stats))
}

/// Per-pixel accumulation.
#[derive(Debug, Clone, Copy, Default)]
struct Px {
    color: V3,
    albedo: V3,
    normal: V3,
    depth: f32,
    variance: f32,
}

/// Inverse CDF of the tent distribution on `[-1, 1]`.
#[inline]
/// Pixel reconstruction filter as Cycles does it: a separable Blackman-Harris of filter
/// width 1.5 px, which Cycles internally doubles to ±1.5 px support (σ ≈ 0.42 px), sampled by
/// inverting its tabulated CDF. A narrower filter renders textures visibly crisper than
/// Cycles; this matches Cycles' softness without blurring the image afterwards.
fn pixel_filter(u: f32) -> f32 {
    const N: usize = 256;
    const HALF: f32 = 1.5;
    static TABLE: std::sync::OnceLock<[f32; N]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        // CDF of the window on a fine grid, then invert at N equally spaced quantiles.
        const M: usize = 4096;
        let bh = |x: f32| {
            let v = std::f32::consts::TAU * (x / (2.0 * HALF) + 0.5);
            (0.35875 - 0.48829 * v.cos() + 0.14128 * (2.0 * v).cos() - 0.01168 * (3.0 * v).cos()).max(0.0)
        };
        let mut cdf = vec![0f64; M + 1];
        for i in 0..M {
            let x = -HALF + 2.0 * HALF * (i as f32 + 0.5) / M as f32;
            cdf[i + 1] = cdf[i] + bh(x) as f64;
        }
        let total = cdf[M];
        let mut out = [0f32; N];
        let mut j = 0;
        for (k, o) in out.iter_mut().enumerate() {
            let q = (k as f64 + 0.5) / N as f64 * total;
            while cdf[j + 1] < q {
                j += 1;
            }
            let f = (q - cdf[j]) / (cdf[j + 1] - cdf[j]).max(1e-30);
            *o = -HALF + 2.0 * HALF * ((j as f64 + f) / M as f64) as f32;
        }
        out
    });
    let x = u * (N - 1) as f32;
    let i = (x as usize).min(N - 2);
    let f = x - i as f32;
    t[i] * (1.0 - f) + t[i + 1] * f
}

/// Render with the scene's own render settings and write `.png` (AgX) or `.pfm` (linear).
/// Returns a one-line summary.
pub fn render_to_path(scene: &Scene, path: &Path) -> Result<String, String> {
    let rs = &scene.staging.render;
    let opts = Options::from_settings(rs);
    render_to_path_with(scene, path, &opts)
}

/// [`render_to_path`] with explicit options.
pub fn render_to_path_with(scene: &Scene, path: &Path, opts: &Options) -> Result<String, String> {
    let ext = path.extension().and_then(|s| s.to_str()).map(str::to_lowercase).unwrap_or_default();
    if !matches!(ext.as_str(), "png" | "pfm") {
        return Err(format!("lucerna writes .png or .pfm (got '{}')", path.display()));
    }
    let (img, st) = render(scene, opts)?;
    let rs = &scene.staging.render;
    let bytes = if ext == "pfm" {
        img.to_pfm()
    } else {
        let rgb8 = img.to_srgb8(rs.exposure as f32, &rs.look);
        forma_core::render::encode_png_rgb(img.width, img.height, &rgb8)
    };
    std::fs::write(path, bytes).map_err(|e| format!("cannot write '{}': {e}", path.display()))?;
    if std::env::var_os("FORMA_LUCERNA_DEBUG").is_some() {
        write_debug_buffers(&img, path, rs.exposure as f32, &rs.look);
    }
    let mut s = format!(
        "engine=lucerna {}x{} spp={} tris={} lights={} emitters={} threads={} [{:.2}s]",
        img.width, img.height, opts.spp, st.triangles, st.lights, st.emitters, st.threads, st.seconds
    );
    if img.noisy.is_some() {
        s.push_str(" denoise=atrous");
    }
    for n in &st.notes {
        s.push_str("; ");
        s.push_str(n);
    }
    Ok(s)
}

/// `FORMA_LUCERNA_DEBUG=1`: write `<stem>.noisy.png`, `<stem>.albedo.png`, `<stem>.normal.png`
/// and linear `<stem>.pfm` / `<stem>.noisy.pfm` next to the output (for quality evaluation).
fn write_debug_buffers(img: &Image, path: &Path, exposure: f32, look: &str) {
    let stem = path.with_extension("");
    let (w, h) = (img.width, img.height);
    let save_png = |suffix: &str, bytes: Vec<u8>| {
        let _ = std::fs::write(
            format!("{}.{suffix}.png", stem.display()),
            forma_core::render::encode_png_rgb(w, h, &bytes),
        );
    };
    let pfm = |rgb: &[V3]| {
        Image { width: w, height: h, rgb: rgb.to_vec(), noisy: None, albedo: Vec::new(), normal: Vec::new() }.to_pfm()
    };
    let _ = std::fs::write(format!("{}.pfm", stem.display()), img.to_pfm());
    if let Some(n) = &img.noisy {
        save_png("noisy", Image::encode_srgb8(n, exposure, look));
        let _ = std::fs::write(format!("{}.noisy.pfm", stem.display()), pfm(n));
    }
    let lin8 = |v: &[V3], f: &dyn Fn(V3) -> V3| -> Vec<u8> {
        v.iter()
            .flat_map(|c| {
                let c = f(*c);
                [c.x, c.y, c.z]
            })
            .map(|x| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
            .collect()
    };
    save_png("albedo", lin8(&img.albedo, &|c| c.map(|x| x.max(0.0).powf(1.0 / 2.2))));
    save_png("normal", lin8(&img.normal, &|n| (n + V3::ONE) * 0.5));
}

#[cfg(test)]
mod tests {
    #[test]
    fn pixel_filter_matches_cycles_blackman_harris() {
        let n = 20000;
        let xs: Vec<f32> = (0..n).map(|i| super::pixel_filter((i as f32 + 0.5) / n as f32)).collect();
        let mean = xs.iter().sum::<f32>() / n as f32;
        let sd = (xs.iter().map(|x| x * x).sum::<f32>() / n as f32).sqrt();
        assert!(mean.abs() < 1e-3, "mean {mean}");
        assert!((sd - 0.4155).abs() < 0.01, "sigma {sd}");
        assert!(xs.iter().all(|x| x.abs() <= 1.5));
    }
}
