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
pub mod env;
pub mod integrator;
pub mod math;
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
            clamp_indirect: 10.0,
        }
    }
}

/// Scene-linear Rec.709 HDR image.
#[derive(Debug, Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<V3>,
}

impl Image {
    /// Display-encoded 8-bit sRGB via AgX.
    pub fn to_srgb8(&self, exposure: f32, look: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.rgb.len() * 3);
        for (i, c) in self.rgb.iter().enumerate() {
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
        if n == 0 { V3::ZERO } else { acc / n as f32 }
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
        let mut done: Vec<(usize, Vec<V3>)> = Vec::new();
        loop {
            let t = next.fetch_add(1, Ordering::Relaxed);
            if t >= tiles {
                break;
            }
            let (tx, ty) = (t % tiles_x * TILE, t / tiles_x * TILE);
            let mut buf = Vec::with_capacity(TILE * TILE);
            for y in ty..(ty + TILE).min(h) {
                for x in tx..(tx + TILE).min(w) {
                    let pix = (y * w + x) as u64;
                    let mut rng = Rng::new(hash64(seed ^ pix), pix);
                    let mut acc = V3::ZERO;
                    for _ in 0..spp {
                        // Tent-filtered sub-pixel jitter (≈ Blender's 1.5 px Blackman-Harris).
                        let jx = tent(rng.f()) * 0.75;
                        let jy = tent(rng.f()) * 0.75;
                        let d = cam.ray(x as f32 + 0.5 + jx, y as f32 + 0.5 + jy, fw, fh);
                        let c = tracer.radiance(cam.pos, d, &mut rng);
                        if c.is_finite() {
                            acc += c;
                        }
                    }
                    buf.push(acc * inv_spp);
                }
            }
            done.push((t, buf));
        }
        done
    };

    let mut rgb = vec![V3::ZERO; w * h];
    let mut place = |t: usize, buf: Vec<V3>| {
        let (tx, ty) = (t % tiles_x * TILE, t / tiles_x * TILE);
        let mut it = buf.into_iter();
        for y in ty..(ty + TILE).min(h) {
            for x in tx..(tx + TILE).min(w) {
                rgb[y * w + x] = it.next().unwrap_or(V3::ZERO);
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let results: Vec<Vec<(usize, Vec<V3>)>> = std::thread::scope(|s| {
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

    let stats = Stats {
        triangles: world.prims.len(),
        lights: world.lights.len(),
        emitters: world.emitters.len(),
        seconds: t0.elapsed().as_secs_f64(),
        threads,
        notes: world.notes.clone(),
    };
    Ok((Image { width: opts.width, height: opts.height, rgb }, stats))
}

/// Inverse CDF of the tent distribution on `[-1, 1]`.
#[inline]
fn tent(u: f32) -> f32 {
    let u = 2.0 * u;
    if u < 1.0 { u.sqrt() - 1.0 } else { 1.0 - (2.0 - u).sqrt() }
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
    let mut s = format!(
        "engine=lucerna {}x{} spp={} tris={} lights={} emitters={} threads={} [{:.2}s]",
        img.width, img.height, opts.spp, st.triangles, st.lights, st.emitters, st.threads, st.seconds
    );
    if rs.denoise {
        s.push_str(" (denoise: not yet implemented in lucerna)");
    }
    for n in &st.notes {
        s.push_str("; ");
        s.push_str(n);
    }
    Ok(s)
}
