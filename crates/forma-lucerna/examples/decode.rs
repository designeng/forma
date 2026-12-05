//! Decode a PNG/JPEG with Lucerna's built-in decoder and dump raw bytes (for verification).
//! `cargo run --release -p forma-lucerna --example decode -- in.jpg out.raw`
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("read");
    let t = std::time::Instant::now();
    let img = forma_lucerna::image::decode(&bytes).expect("decode");
    eprintln!("{}x{}x{} in {:.0} ms", img.width, img.height, img.channels, t.elapsed().as_secs_f64() * 1e3);
    std::fs::write(&a[2], &img.data).expect("write");
}
