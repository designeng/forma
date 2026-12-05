//! Feature-guided edge-avoiding à-trous wavelet denoiser (the spatial filter of SVGF,
//! Schied et al. 2017; Dammertz et al. 2010), zero dependencies.
//!
//! 1. Demodulate: divide radiance by the first-hit albedo so texture detail is never blurred.
//! 2. Five à-trous passes (5×5 B3-spline kernel, step 1, 2, 4, 8, 16 px) whose weights stop
//!    at normal, depth and luminance edges. The luminance threshold scales with the
//!    per-pixel standard deviation of the Monte Carlo estimate, so converged regions
//!    (sharp sun shadows, highlights) are left alone and noisy regions are smoothed.
//! 3. Remodulate with the albedo.

use crate::math::V3;

/// Per-pixel inputs (all `width * height`, row-major, top row first).
pub struct Buffers<'a> {
    pub width: usize,
    pub height: usize,
    /// Mean radiance.
    pub color: &'a [V3],
    /// Variance of the mean luminance (sample variance / spp).
    pub variance: &'a [f32],
    pub albedo: &'a [V3],
    pub normal: &'a [V3],
    pub depth: &'a [f32],
}

/// Filter strength parameters.
#[derive(Debug, Clone, Copy)]
pub struct Params {
    /// Luminance edge-stopping, in standard deviations (SVGF uses 4).
    pub sigma_l: f32,
    /// Normal edge-stopping exponent.
    pub sigma_n: f32,
    /// Depth edge-stopping (multiples of the local depth gradient).
    pub sigma_z: f32,
    pub iterations: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self { sigma_l: 4.0, sigma_n: 64.0, sigma_z: 1.0, iterations: 5 }
    }
}

const ALBEDO_EPS: f32 = 0.02;
const KERNEL: [f32; 5] = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];

/// Denoise; returns the filtered radiance.
pub fn denoise(b: &Buffers, p: Params) -> Vec<V3> {
    let (w, h) = (b.width, b.height);
    let n = w * h;
    let alb: Vec<V3> = b.albedo.iter().map(|a| a.max(V3::splat(ALBEDO_EPS))).collect();
    let mut irr: Vec<V3> = (0..n).map(|i| demod(b.color[i], alb[i])).collect();
    let mut var: Vec<f32> = (0..n)
        .map(|i| {
            let l = alb[i].lum().max(ALBEDO_EPS);
            (b.variance[i] / (l * l)).max(0.0)
        })
        .collect();
    // Screen-space depth gradient magnitude (per pixel).
    let grad: Vec<f32> = (0..n)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let z = b.depth[i];
            let dx = if x + 1 < w { (b.depth[i + 1] - z).abs() } else { 0.0 };
            let dx2 = if x > 0 { (z - b.depth[i - 1]).abs() } else { 0.0 };
            let dy = if y + 1 < h { (b.depth[i + w] - z).abs() } else { 0.0 };
            let dy2 = if y > 0 { (z - b.depth[i - w]).abs() } else { 0.0 };
            dx.min(if x > 0 { dx2 } else { dx }).max(dy.min(if y > 0 { dy2 } else { dy }))
        })
        .collect();

    let mut out_i = vec![V3::ZERO; n];
    let mut out_v = vec![0f32; n];
    for it in 0..p.iterations {
        let step = 1usize << it;
        let gvar = blur_variance(&var, w, h);
        par_rows(h, &mut out_i, &mut out_v, w, |y, row_i, row_v| {
            for x in 0..w {
                let i = y * w + x;
                let (np, zp, lp) = (b.normal[i], b.depth[i], irr[i].lum());
                let sd = gvar[i].max(0.0).sqrt();
                // Sums with and without the normal term: a pixel straddling a crease has an
                // averaged normal that matches neither face, so the normal test isolates it and
                // it would keep its full noise (a jagged dark dash along every edge). Such
                // pixels fall back to depth + luminance weights only.
                let (mut sw, mut si, mut sv) = (0.0f32, V3::ZERO, 0.0f32);
                let (mut sw_e, mut si_e, mut sv_e) = (0.0f32, V3::ZERO, 0.0f32);
                for (ky, kwy) in KERNEL.iter().enumerate() {
                    let dy = ky as isize - 2;
                    let qy = y as isize + dy * step as isize;
                    if qy < 0 || qy >= h as isize {
                        continue;
                    }
                    for (kx, kwx) in KERNEL.iter().enumerate() {
                        let dx = kx as isize - 2;
                        let qx = x as isize + dx * step as isize;
                        if qx < 0 || qx >= w as isize {
                            continue;
                        }
                        let q = qy as usize * w + qx as usize;
                        let wk = kwx * kwy;
                        let (wgt, wgt_e) = if q == i {
                            (wk, wk)
                        } else {
                            let cn = np.dot(b.normal[q]).max(0.0);
                            let wn = cn.powf(p.sigma_n);
                            let dist = (dx.abs().max(dy.abs()) * step as isize) as f32;
                            let zq = b.depth[q];
                            let wz = (-(zp - zq).abs() / (p.sigma_z * grad[i] * dist + 2e-3 * zp + 1e-6)).exp();
                            let wl = (-(lp - irr[q].lum()).abs() / (p.sigma_l * sd + 1e-4)).exp();
                            let we = wk * wz * wl;
                            (we * wn, we)
                        };
                        sw += wgt;
                        si += irr[q] * wgt;
                        sv += wgt * wgt * var[q];
                        sw_e += wgt_e;
                        si_e += irr[q] * wgt_e;
                        sv_e += wgt_e * wgt_e * var[q];
                    }
                }
                // Centre tap is 9/64 of the kernel; "isolated" = neighbours add < 10 % of it.
                let centre = KERNEL[2] * KERNEL[2];
                if sw - centre < 0.1 * centre && sw_e - centre > 0.5 * centre {
                    (sw, si, sv) = (sw_e, si_e, sv_e);
                }
                let inv = 1.0 / sw.max(1e-12);
                row_i[x] = si * inv;
                row_v[x] = sv * inv * inv;
            }
        });
        std::mem::swap(&mut irr, &mut out_i);
        std::mem::swap(&mut var, &mut out_v);
    }
    (0..n).map(|i| irr[i] * alb[i]).collect()
}

#[inline]
fn demod(c: V3, a: V3) -> V3 {
    V3::new(c.x / a.x, c.y / a.y, c.z / a.z)
}

/// 3×3 Gaussian of the variance (SVGF prefilter for a stabler edge-stopping threshold).
fn blur_variance(v: &[f32], w: usize, h: usize) -> Vec<f32> {
    const K: [f32; 3] = [0.25, 0.5, 0.25];
    let mut out = vec![0f32; v.len()];
    for y in 0..h {
        for x in 0..w {
            let (mut s, mut sw) = (0.0, 0.0);
            for (j, ky) in K.iter().enumerate() {
                let yy = y as isize + j as isize - 1;
                if yy < 0 || yy >= h as isize {
                    continue;
                }
                for (k, kx) in K.iter().enumerate() {
                    let xx = x as isize + k as isize - 1;
                    if xx < 0 || xx >= w as isize {
                        continue;
                    }
                    s += v[yy as usize * w + xx as usize] * kx * ky;
                    sw += kx * ky;
                }
            }
            out[y * w + x] = s / sw;
        }
    }
    out
}

/// Run `f(y, row_i, row_v)` over all rows, in parallel where threads exist.
fn par_rows<F>(h: usize, out_i: &mut [V3], out_v: &mut [f32], w: usize, f: F)
where
    F: Fn(usize, &mut [V3], &mut [f32]) + Sync,
{
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(h.max(1));
        let rows_per = h.div_ceil(threads);
        std::thread::scope(|s| {
            for (ci, (ci_rows, cv_rows)) in
                out_i.chunks_mut(rows_per * w).zip(out_v.chunks_mut(rows_per * w)).enumerate()
            {
                let f = &f;
                s.spawn(move || {
                    for (r, (ri, rv)) in ci_rows.chunks_mut(w).zip(cv_rows.chunks_mut(w)).enumerate() {
                        f(ci * rows_per + r, ri, rv);
                    }
                });
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    for (y, (ri, rv)) in out_i.chunks_mut(w).zip(out_v.chunks_mut(w)).enumerate() {
        f(y, ri, rv);
    }
    let _ = h;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Rng;

    /// A flat, uniformly lit plane with noise must get much closer to the true value,
    /// while a hard luminance edge (converged, zero variance) must stay sharp.
    #[test]
    fn smooths_noise_and_keeps_converged_edges() {
        let (w, h) = (64usize, 32usize);
        let mut rng = Rng::new(1, 2);
        let mut color = Vec::new();
        let mut variance = Vec::new();
        for _y in 0..h {
            for x in 0..w {
                if x < w / 2 {
                    color.push(V3::splat(0.5 + (rng.f() - 0.5) * 0.4));
                    variance.push(0.4 * 0.4 / 12.0);
                } else {
                    color.push(V3::splat(4.0));
                    variance.push(0.0);
                }
            }
        }
        let albedo = vec![V3::ONE; w * h];
        let normal = vec![V3::new(0.0, 0.0, 1.0); w * h];
        let depth = vec![1.0; w * h];
        let b = Buffers {
            width: w,
            height: h,
            color: &color,
            variance: &variance,
            albedo: &albedo,
            normal: &normal,
            depth: &depth,
        };
        let out = denoise(&b, Params::default());
        let err = |img: &[V3]| -> f32 {
            let mut e = 0.0;
            let mut k = 0.0;
            for y in 4..h - 4 {
                for x in 4..w / 2 - 6 {
                    e += (img[y * w + x].x - 0.5).powi(2);
                    k += 1.0;
                }
            }
            (e / k).sqrt()
        };
        assert!(err(&out) < 0.25 * err(&color), "noise {} -> {}", err(&color), err(&out));
        // Edge pixels on the bright side stay bright.
        for y in 0..h {
            assert!((out[y * w + w / 2].x - 4.0).abs() < 0.05, "edge leaked: {}", out[y * w + w / 2].x);
        }
    }

    /// A column of crease pixels (each averaging two perpendicular faces' normals) must be
    /// denoised too, not left as a noisy dash.
    #[test]
    fn crease_pixels_are_not_left_noisy() {
        let (w, h) = (32usize, 32usize);
        let mut rng = Rng::new(3, 4);
        let (mut color, mut variance, mut normal) = (Vec::new(), Vec::new(), Vec::new());
        for _y in 0..h {
            for x in 0..w {
                color.push(V3::splat(0.5 + (rng.f() - 0.5) * 0.4));
                variance.push(0.4 * 0.4 / 12.0);
                normal.push(match x.cmp(&(w / 2)) {
                    std::cmp::Ordering::Less => V3::new(1.0, 0.0, 0.0),
                    // Coverage of each face varies per pixel along a real edge.
                    std::cmp::Ordering::Equal => {
                        let a = 0.2 + 0.6 * rng.f();
                        V3::new(a, 0.0, 1.0 - a).norm()
                    }
                    std::cmp::Ordering::Greater => V3::new(0.0, 0.0, 1.0),
                });
            }
        }
        let (albedo, depth) = (vec![V3::ONE; w * h], vec![1.0; w * h]);
        let b = Buffers {
            width: w,
            height: h,
            color: &color,
            variance: &variance,
            albedo: &albedo,
            normal: &normal,
            depth: &depth,
        };
        let out = denoise(&b, Params::default());
        let col_err = |img: &[V3]| -> f32 {
            ((4..h - 4).map(|y| (img[y * w + w / 2].x - 0.5).powi(2)).sum::<f32>() / (h - 8) as f32).sqrt()
        };
        assert!(col_err(&out) < 0.4 * col_err(&color), "crease noise {} -> {}", col_err(&color), col_err(&out));
    }
}
