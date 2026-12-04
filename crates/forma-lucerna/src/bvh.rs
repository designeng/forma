//! Binned-SAH bounding volume hierarchy over triangles.

use crate::math::V3;

/// Triangle stored for Möller–Trumbore intersection.
#[derive(Debug, Clone, Copy)]
pub struct Tri {
    pub p0: V3,
    pub e1: V3,
    pub e2: V3,
}

impl Tri {
    pub fn new(a: V3, b: V3, c: V3) -> Self {
        Self { p0: a, e1: b - a, e2: c - a }
    }
    #[inline]
    fn bounds(&self) -> (V3, V3) {
        let b = self.p0 + self.e1;
        let c = self.p0 + self.e2;
        (self.p0.min(b).min(c), self.p0.max(b).max(c))
    }
    /// Returns `(t, u, v)` when the ray hits within `(tmin, tmax)`.
    #[inline]
    pub fn intersect(&self, o: V3, d: V3, tmin: f32, tmax: f32) -> Option<(f32, f32, f32)> {
        let p = d.cross(self.e2);
        let det = self.e1.dot(p);
        if det.abs() < 1e-14 {
            return None;
        }
        let inv = 1.0 / det;
        let s = o - self.p0;
        let u = s.dot(p) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(self.e1);
        let v = d.dot(q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = self.e2.dot(q) * inv;
        (t > tmin && t < tmax).then_some((t, u, v))
    }
}

#[derive(Debug, Clone, Copy)]
struct Node {
    min: V3,
    max: V3,
    /// Leaf: first index into `order`; interior: index of the left child (right = left + 1).
    first: u32,
    /// Leaf primitive count (0 = interior node).
    count: u32,
}

/// Closest-hit result.
#[derive(Debug, Clone, Copy)]
pub struct Hit {
    pub t: f32,
    pub prim: u32,
    pub u: f32,
    pub v: f32,
}

pub struct Bvh {
    nodes: Vec<Node>,
    order: Vec<u32>,
    pub tris: Vec<Tri>,
}

const BINS: usize = 12;
const LEAF_MAX: usize = 4;

impl Bvh {
    pub fn build(tris: Vec<Tri>) -> Self {
        let n = tris.len();
        let bounds: Vec<(V3, V3)> = tris.iter().map(Tri::bounds).collect();
        let cents: Vec<V3> = bounds.iter().map(|(a, b)| (*a + *b) * 0.5).collect();
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut nodes = Vec::with_capacity((2 * n).max(1));
        nodes.push(Node { min: V3::ZERO, max: V3::ZERO, first: 0, count: n as u32 });
        if n > 0 {
            let mut stack = vec![(0usize, 0usize, n)];
            while let Some((ni, start, end)) = stack.pop() {
                let (mut bmin, mut bmax) = (V3::splat(f32::MAX), V3::splat(f32::MIN));
                let (mut cmin, mut cmax) = (V3::splat(f32::MAX), V3::splat(f32::MIN));
                for &i in &order[start..end] {
                    let (a, b) = bounds[i as usize];
                    bmin = bmin.min(a);
                    bmax = bmax.max(b);
                    cmin = cmin.min(cents[i as usize]);
                    cmax = cmax.max(cents[i as usize]);
                }
                nodes[ni].min = bmin;
                nodes[ni].max = bmax;
                nodes[ni].first = start as u32;
                nodes[ni].count = (end - start) as u32;
                let count = end - start;
                if count <= LEAF_MAX {
                    continue;
                }
                let Some((axis, split_pos)) = best_split(&order[start..end], &bounds, &cents, cmin, cmax, bmin, bmax)
                else {
                    continue;
                };
                // Partition by centroid.
                let slice = &mut order[start..end];
                let mut l = 0;
                for i in 0..slice.len() {
                    if cents[slice[i] as usize][axis] < split_pos {
                        slice.swap(i, l);
                        l += 1;
                    }
                }
                let mid = if l == 0 || l == count {
                    // Degenerate split (identical centroids): median split by index.
                    start + count / 2
                } else {
                    start + l
                };
                let left = nodes.len();
                nodes.push(Node { min: V3::ZERO, max: V3::ZERO, first: 0, count: 0 });
                nodes.push(Node { min: V3::ZERO, max: V3::ZERO, first: 0, count: 0 });
                nodes[ni].first = left as u32;
                nodes[ni].count = 0;
                stack.push((left, start, mid));
                stack.push((left + 1, mid, end));
            }
        }
        Self { nodes, order, tris }
    }

    /// Closest hit in `(tmin, tmax)`.
    pub fn intersect(&self, o: V3, d: V3, tmin: f32, mut tmax: f32) -> Option<Hit> {
        if self.tris.is_empty() {
            return None;
        }
        let inv = V3::new(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let mut best: Option<Hit> = None;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if slab(node, o, inv, tmin, tmax).is_none() {
                continue;
            }
            if node.count > 0 {
                let s = node.first as usize;
                for &pi in &self.order[s..s + node.count as usize] {
                    if let Some((t, u, v)) = self.tris[pi as usize].intersect(o, d, tmin, tmax) {
                        tmax = t;
                        best = Some(Hit { t, prim: pi, u, v });
                    }
                }
            } else {
                let l = node.first;
                let r = l + 1;
                let tl = slab(&self.nodes[l as usize], o, inv, tmin, tmax);
                let tr = slab(&self.nodes[r as usize], o, inv, tmin, tmax);
                // Push the farther child first so the nearer one is visited first.
                match (tl, tr) {
                    (Some(a), Some(b)) => {
                        if sp + 2 > stack.len() {
                            continue;
                        }
                        let (near, far) = if a <= b { (l, r) } else { (r, l) };
                        stack[sp] = far;
                        stack[sp + 1] = near;
                        sp += 2;
                    }
                    (Some(_), None) if sp < stack.len() => {
                        stack[sp] = l;
                        sp += 1;
                    }
                    (None, Some(_)) if sp < stack.len() => {
                        stack[sp] = r;
                        sp += 1;
                    }
                    _ => {}
                }
            }
        }
        best
    }
}

#[inline]
fn slab(n: &Node, o: V3, inv: V3, tmin: f32, tmax: f32) -> Option<f32> {
    let t0x = (n.min.x - o.x) * inv.x;
    let t1x = (n.max.x - o.x) * inv.x;
    let t0y = (n.min.y - o.y) * inv.y;
    let t1y = (n.max.y - o.y) * inv.y;
    let t0z = (n.min.z - o.z) * inv.z;
    let t1z = (n.max.z - o.z) * inv.z;
    let enter = t0x.min(t1x).max(t0y.min(t1y)).max(t0z.min(t1z)).max(tmin);
    let exit = t0x.max(t1x).min(t0y.max(t1y)).min(t0z.max(t1z)).min(tmax);
    (enter <= exit * 1.000_000_3).then_some(enter)
}

#[inline]
fn half_area(min: V3, max: V3) -> f32 {
    let e = (max - min).max(V3::ZERO);
    e.x * e.y + e.y * e.z + e.z * e.x
}

fn best_split(
    idx: &[u32],
    bounds: &[(V3, V3)],
    cents: &[V3],
    cmin: V3,
    cmax: V3,
    bmin: V3,
    bmax: V3,
) -> Option<(usize, f32)> {
    let leaf_cost = idx.len() as f32;
    let parent_area = half_area(bmin, bmax).max(1e-30);
    let mut best: Option<(f32, usize, f32)> = None;
    for axis in 0..3 {
        let lo = cmin[axis];
        let ext = cmax[axis] - lo;
        if ext <= 1e-12 {
            continue;
        }
        let mut bin_n = [0u32; BINS];
        let mut bin_min = [V3::splat(f32::MAX); BINS];
        let mut bin_max = [V3::splat(f32::MIN); BINS];
        let scale = BINS as f32 / ext;
        for &i in idx {
            let b = (((cents[i as usize][axis] - lo) * scale) as usize).min(BINS - 1);
            bin_n[b] += 1;
            bin_min[b] = bin_min[b].min(bounds[i as usize].0);
            bin_max[b] = bin_max[b].max(bounds[i as usize].1);
        }
        // Sweep from the right to get suffix areas/counts.
        let mut r_area = [0.0f32; BINS];
        let mut r_n = [0u32; BINS];
        let (mut mn, mut mx, mut cnt) = (V3::splat(f32::MAX), V3::splat(f32::MIN), 0u32);
        for b in (1..BINS).rev() {
            mn = mn.min(bin_min[b]);
            mx = mx.max(bin_max[b]);
            cnt += bin_n[b];
            r_area[b] = if cnt > 0 { half_area(mn, mx) } else { 0.0 };
            r_n[b] = cnt;
        }
        let (mut mn, mut mx, mut cnt) = (V3::splat(f32::MAX), V3::splat(f32::MIN), 0u32);
        for b in 0..BINS - 1 {
            mn = mn.min(bin_min[b]);
            mx = mx.max(bin_max[b]);
            cnt += bin_n[b];
            if cnt == 0 || r_n[b + 1] == 0 {
                continue;
            }
            let cost = 0.125
                + (half_area(mn, mx) * cnt as f32 + r_area[b + 1] * r_n[b + 1] as f32) / parent_area;
            if best.is_none_or(|(c, _, _)| cost < c) {
                best = Some((cost, axis, lo + ext * (b + 1) as f32 / BINS as f32));
            }
        }
    }
    let (cost, axis, pos) = best?;
    (cost < leaf_cost || idx.len() > 16).then_some((axis, pos))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Rng;

    #[test]
    fn bvh_matches_brute_force() {
        let mut rng = Rng::new(1, 1);
        let mut r3 = || V3::new(rng.f() * 10.0, rng.f() * 10.0, rng.f() * 10.0);
        let tris: Vec<Tri> = (0..500)
            .map(|_| {
                let a = r3();
                Tri::new(a, a + r3() * 0.1, a + r3() * 0.1)
            })
            .collect();
        let bvh = Bvh::build(tris.clone());
        let mut rng = Rng::new(9, 2);
        for _ in 0..2000 {
            let o = V3::new(rng.f() * 10.0, rng.f() * 10.0, -1.0);
            let d = V3::new(rng.f() - 0.5, rng.f() - 0.5, 1.0).norm();
            let brute = tris
                .iter()
                .enumerate()
                .filter_map(|(i, t)| t.intersect(o, d, 0.0, f32::MAX).map(|h| (h.0, i)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let got = bvh.intersect(o, d, 0.0, f32::MAX).map(|h| (h.t, h.prim as usize));
            assert_eq!(brute.map(|b| b.1), got.map(|g| g.1));
        }
    }
}
