//! End-to-end checks of the Lucerna path tracer on tiny scenes.

use forma_core::math::Vec3;
use forma_core::primitives::make_sphere;
use forma_core::staging::{Camera, Environment};
use forma_core::{Material, Scene};
use forma_lucerna::{render, Options};

fn opts(w: u32, h: u32, spp: u32) -> Options {
    Options { width: w, height: h, spp, max_bounces: 64, seed: 1, threads: 2, clamp_indirect: 0.0, denoise: false }
}

/// White furnace: a non-absorbing diffuse sphere inside a uniform unit environment must
/// look exactly like the environment (energy conservation of BSDF, NEE, MIS together).
#[test]
fn white_furnace_sphere_is_invisible() {
    let mut scene = Scene::new();
    let mut ball = make_sphere(1.0, 48, 24, 1);
    ball.assign_material(
        Material {
            name: "white".into(),
            color: [1.0, 1.0, 1.0, 1.0],
            roughness: 1.0,
            metallic: 0.0,
            ior: 1.0,
            ..Material::default()
        },
        None,
    );
    scene.set_part("ball", ball).expect("part");
    scene.staging.environment = Some(Environment::Color { color: [1.0, 1.0, 1.0], strength: 1.0 });
    scene.staging.set_camera(
        "c",
        Camera { pos: Vec3::new(0.0, -4.0, 0.0), target: Vec3::ZERO, hfov_deg: 30.0, shift: [0.0, 0.0] },
    );
    let (img, _) = render(&scene, &opts(24, 24, 256)).expect("render");
    let c = img.mean(8, 8, 16, 16);
    for ch in [c.x, c.y, c.z] {
        assert!((ch - 1.0).abs() < 0.03, "furnace radiance {c:?}");
    }
}

#[test]
fn same_seed_is_bit_identical_across_thread_counts() {
    let mut scene = Scene::new();
    forma_lang::eval_script(
        &mut scene,
        forma_lang::Dialect::Pipe,
        "a = box(2, 2, 0.2) | mat(\"m\", color=(0.8, 0.5, 0.3), roughness=0.4)\n\
         b = cyl(0.3, 1) | move(0, 0, 0.6) | mat(\"g\", color=(0.9, 0.9, 0.9), transmission=1, roughness=0)\n\
         light(\"area\", pos=(0, 0, 3), target=(0, 0, 0), size=(1, 1), power=200)\n\
         env(\"sky\", sun_elev=40, sun_azimuth=30)",
    )
    .expect("eval");
    let mut o1 = opts(32, 20, 8);
    o1.threads = 1;
    let mut o4 = o1.clone();
    o4.threads = 4;
    let (a, _) = render(&scene, &o1).expect("render");
    let (b, _) = render(&scene, &o4).expect("render");
    assert!(a.rgb.iter().zip(&b.rgb).all(|(x, y)| x == y));
    assert!(a.rgb.iter().all(|c| c.is_finite()));
}

#[test]
fn render_to_path_writes_png_with_summary() {
    let mut scene = Scene::new();
    forma_lang::eval_script(
        &mut scene,
        forma_lang::Dialect::Pipe,
        "walls = room(3, 3, 2.5, openings=[(\"s\", 0, 0.8, 1.2, 1.2)])\n\
         camera(\"main\", pos=(0, 1.2, 1.4), target=(0, -1.5, 1.2), lens=18)\n\
         env(\"sky\", sun_elev=30, sun_azimuth=260)\n\
         render(engine=\"lucerna\", samples=2, size=(48, 32))",
    )
    .expect("eval");
    let dir = std::env::temp_dir().join(format!("lucerna_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tmp");
    let path = dir.join("room.png");
    let summary = forma_lucerna::render_to_path(&scene, &path).expect("render");
    assert!(summary.starts_with("engine=lucerna 48x32 spp=2"), "{summary}");
    let bytes = std::fs::read(&path).expect("png");
    assert_eq!(&bytes[1..4], b"PNG");
    let _ = std::fs::remove_dir_all(&dir);
}
