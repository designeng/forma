//! Apply Lucerna's display transform to a linear PFM and dump display RGB as raw f32
//! (validation against Blender's OCIO AgX). `--example tonemap -- in.pfm look out.raw`
use forma_lucerna::math::V3;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let b = std::fs::read(&a[1]).expect("read");
    let mut lines = 0;
    let mut off = 0;
    while lines < 3 {
        if b[off] == b'\n' {
            lines += 1;
        }
        off += 1;
    }
    let mut out = Vec::new();
    for c in b[off..].chunks_exact(12) {
        let f = |i: usize| f32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
        let v = forma_lucerna::tonemap::agx(V3::new(f(0), f(4), f(8)), 0.0, &a[2]);
        for x in [v.x, v.y, v.z] {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    std::fs::write(&a[3], out).expect("write");
}
