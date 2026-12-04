//! Interiors & photoreal staging: `room()`, `camera()`, `light()`, `env()`, `render()`,
//! textured `mat()`, transactional staging, and the staged scene `.glb` contents.

use forma_core::{Environment, LightKind, Scene};
use forma_lang::{eval_script, Dialect};

fn eval(s: &mut Scene, src: &str) -> Result<forma_core::Observation, String> {
    eval_script(s, Dialect::Pipe, src)
}

fn strict_scene() -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = true;
    s
}

/// A real PNG (Forma's own preview renderer) uploaded as an in-memory asset.
fn with_png_asset(s: &mut Scene, key: &str) {
    let m = forma_core::primitives::make_box(1.0, 1.0, 1.0, 1);
    let png = forma_core::render::render_view_png_bytes(&m, 128, "iso").expect("png");
    s.insert_asset(key, png);
}

/// Parse a `.glb` into (JSON chunk, BIN chunk).
fn glb_parts(glb: &[u8]) -> (serde_json::Value, Vec<u8>) {
    assert_eq!(&glb[0..4], b"glTF");
    let jlen = u32::from_le_bytes(glb[12..16].try_into().expect("u32")) as usize;
    let json: serde_json::Value = serde_json::from_slice(&glb[20..20 + jlen]).expect("glb json");
    let bin_start = 20 + jlen + 8;
    (json, glb[bin_start..].to_vec())
}

fn accessor_f32(json: &serde_json::Value, bin: &[u8], acc: usize) -> Vec<f32> {
    let a = &json["accessors"][acc];
    let bv = &json["bufferViews"][a["bufferView"].as_u64().expect("bufferView") as usize];
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize;
    let comps = match a["type"].as_str().expect("type") {
        "VEC2" => 2,
        "VEC3" => 3,
        _ => 1,
    };
    let n = a["count"].as_u64().expect("count") as usize * comps;
    (0..n)
        .map(|i| f32::from_le_bytes(bin[off + i * 4..off + i * 4 + 4].try_into().expect("f32")))
        .collect()
}

fn mesh_uvs(json: &serde_json::Value, bin: &[u8], mesh_name: &str) -> Vec<f32> {
    let mesh = json["meshes"]
        .as_array()
        .expect("meshes")
        .iter()
        .find(|m| m["name"] == mesh_name)
        .unwrap_or_else(|| panic!("mesh {mesh_name} not in glb"));
    let acc = mesh["primitives"][0]["attributes"]["TEXCOORD_0"]
        .as_u64()
        .unwrap_or_else(|| panic!("{mesh_name} has no TEXCOORD_0")) as usize;
    accessor_f32(json, bin, acc)
}

#[test]
fn room_cuts_watertight_openings() {
    let mut s = strict_scene();
    let obs = eval(
        &mut s,
        "walls = room(4, 5, 2.8, t=0.2, openings=[(\"s\", 0, 0.9, 1.6, 1.4), (\"e\", 1, 0, 0.9, 2.1), (\"n\", -1, 0, 0.8, 2.8)])",
    )
    .unwrap();
    assert!(obs.ok, "{}", obs.text);
    let inv = s.get_invariants("walls").unwrap();
    assert!(inv.watertight && inv.non_manifold_edges == 0, "{}", obs.text);
    // ring (1) + enclosed window (+1) + floor-level door notch (+0) + full-height opening that
    // splits the ring (-1).
    assert_eq!(inv.genus, 1, "{}", obs.text);
    let bb = s.get_part("walls").unwrap().aabb();
    assert!((bb.min.x + 2.2).abs() < 1e-9 && (bb.max.y - 2.7).abs() < 1e-9);
    assert!(bb.min.z.abs() < 1e-9 && (bb.max.z - 2.8).abs() < 1e-9);
    // Wall volume = ring - openings.
    let ring = (4.4 * 5.4 - 4.0 * 5.0) * 2.8;
    let holes = 0.2 * (1.6 * 1.4 + 0.9 * 2.1 + 0.8 * 2.8);
    assert!((inv.volume - (ring - holes)).abs() < 1e-6, "vol={} expected {}", inv.volume, ring - holes);

    // Plain ring without openings.
    eval(&mut s, "r2 = room(3, 3, 2.5)").unwrap();
    assert_eq!(s.get_invariants("r2").unwrap().genus, 1);
    eval(&mut s, "r3 = room(3, 3, 2.5, openings=[(\"w\", 0, 0.9, 1, 1), (\"e\", 0.5, 1, 0.6, 0.6)])").unwrap();
    assert_eq!(s.get_invariants("r3").unwrap().genus, 3, "ring + two enclosed windows");
}

#[test]
fn room_rejects_bad_openings() {
    let mut s = strict_scene();
    for (src, needle) in [
        ("w = room(4, 5, 2.8, openings=[(\"s\", 1.5, 0.9, 1.6, 1.4)])", "exceeds half wall length"),
        ("w = room(4, 5, 2.8, openings=[(\"up\", 0, 0.9, 1, 1)])", "unknown side 'up'"),
        ("w = room(4, 5, 2.8, openings=[(\"s\", 0, 2.0, 1, 1)])", "exceeds room height"),
        ("w = room(4, 5, 2.8, openings=[(\"s\", 0, 0.9)])", "each opening is"),
        ("w = room(4, -5, 2.8)", "room d must be positive"),
    ] {
        let err = eval(&mut s, src).unwrap_err();
        assert!(err.contains(needle), "src={src} err={err}");
    }
    assert!(s.part_names().is_empty());
}

#[test]
fn staging_calls_populate_scene_and_observation() {
    let mut s = strict_scene();
    let obs = eval(
        &mut s,
        "floor = box(4, 4, 0.1, z0=-0.1)\n\
         camera(\"wide\", pos=(1.5, 1.5, 1.3), target=(-1, -1, 1.3), lens=20)\n\
         camera(\"detail\", (0, 1.5, 1.2), (0, 0, 0.5), 40, shift=0.1)\n\
         light(\"point\", pos=(0, 0, 2.4), power=40, temp=2700)\n\
         light(\"area\", pos=(0, -2, 1.5), target=(0, 0, 1.5), size=(1.6, 1.2), power=300, name=\"window\")\n\
         light(\"sun\", dir=(0.3, 0.8, -0.5), power=4)\n\
         env(\"sky\", sun_elev=20, sun_azimuth=250)\n\
         render(samples=64, size=(800, 600), exposure=0.5, camera=\"wide\", look=\"High Contrast\")",
    )
    .unwrap();
    assert!(obs.ok);
    assert!(
        obs.text.contains("staging: cams=2 (active=wide) lights=3 [area:1 point:1 sun:1] env=sky(sun_elev=20) render=cycles 800x600 spp=64"),
        "{}",
        obs.text
    );
    let st = &s.staging;
    let wide = st.camera("wide").unwrap();
    assert!((wide.lens_mm() - 20.0).abs() < 1e-9);
    assert_eq!(st.camera("detail").unwrap().hfov_deg, 40.0);
    assert_eq!(st.camera("detail").unwrap().shift, [0.0, 0.1]);
    let bulb = st.light("point_1").unwrap();
    assert!(bulb.color[0] > bulb.color[2], "2700 K is warm: {:?}", bulb.color);
    assert!(matches!(st.light("window").unwrap().kind, LightKind::Area { size_x, size_y } if size_x == 1.6 && size_y == 1.2));
    assert!(matches!(st.light("sun_1").unwrap().kind, LightKind::Sun { .. }));
    assert!(matches!(st.environment, Some(Environment::Sky { sun_azimuth, .. }) if sun_azimuth == 250.0));
    assert_eq!(st.render.look, "high_contrast");
    assert_eq!(st.render.camera.as_deref(), Some("wide"));

    // Without render(camera=), the most recently defined camera is active.
    let mut s2 = strict_scene();
    eval(&mut s2, "camera(\"a\", (1,0,1), (0,0,1))\ncamera(\"b\", (0,1,1), (0,0,1))").unwrap();
    assert_eq!(s2.staging.active_camera().unwrap().0, "b");
}

#[test]
fn staging_errors_are_actionable() {
    let mut s = strict_scene();
    for (src, needle) in [
        ("render(camera=\"nope\")", "unknown camera 'nope' (cameras: none)"),
        ("camera(\"c\", pos=(0,0,1), target=(0,0,1))", "target must differ from pos"),
        ("camera(\"c\", pos=(0,0,1), target=(1,0,1), fov=200)", "fov must be 1..=170"),
        ("light(\"laser\", pos=(0,0,1))", "unknown light kind 'laser'"),
        ("light(\"point\", target=(0,0,0))", "give pos="),
        ("env(\"fog\")", "unknown env kind 'fog'"),
        ("render(engine=\"luxcore\")", "engine must be"),
        ("render(size=(8, 8))", "size must be 16..=16384"),
        ("camera(\"c\", (0,0,1), (1,0,1), focus=2)", "unknown keyword argument 'focus'"),
    ] {
        let err = eval(&mut s, src).unwrap_err();
        assert!(err.contains(needle), "src={src}\nerr={err}");
    }
    assert!(s.staging.cameras.is_empty() && s.staging.lights.is_empty());
}

#[test]
fn staging_is_transactional_and_deletable() {
    let mut s = strict_scene();
    eval(&mut s, "camera(\"main\", (2,2,1.5), (0,0,1))\nlight(\"point\", pos=(0,0,2))").unwrap();
    let before = s.staging.clone();
    let rev = s.revision();

    // A later failure in the same script rolls staging back too.
    assert!(eval(&mut s, "camera(\"main\", (5,5,5), (0,0,0))\nenv(\"sky\")\nbad = box(1, nope=2)").is_err());
    assert_eq!(s.staging, before);

    // Staging-only edits bump the revision so renders/exports go stale.
    eval(&mut s, "env(\"color\", color=(0.2, 0.2, 0.25))").unwrap();
    assert!(s.revision() > rev);

    // checkpoint/rollback and undo restore staging.
    eval(&mut s, "checkpoint(\"lit\")").unwrap();
    eval(&mut s, "del(\"point_1\")\ndel(\"main\")").unwrap();
    assert!(s.staging.lights.is_empty() && s.staging.cameras.is_empty());
    eval(&mut s, "rollback(\"lit\")").unwrap();
    assert!(s.staging.light("point_1").is_some() && s.staging.camera("main").is_some());
    eval(&mut s, "env(\"none\")").unwrap();
    assert!(s.staging.environment.is_none());
    s.undo().unwrap();
    assert!(matches!(s.staging.environment, Some(Environment::Color { .. })));
}

#[test]
fn staged_glb_carries_cameras_lights_and_extras() {
    let mut s = strict_scene();
    eval(
        &mut s,
        "units(\"mm\")\n\
         floor = box(4000, 4000, 100, z0=-100)\n\
         camera(\"main\", pos=(1500, 0, 1300), target=(0, 0, 1300), fov=90)\n\
         light(\"spot\", pos=(0, 0, 2500), target=(0, 0, 0), power=100, angle=60, blend=0.5)\n\
         light(\"area\", pos=(0, -2000, 1500), target=(0, 0, 1500), size=(1600, 1200), name=\"window\")\n\
         render(size=(1000, 500))",
    )
    .unwrap();
    let glb = s.export_scene_bytes("glb").unwrap();
    let (json, _) = glb_parts(&glb);

    // glTF camera: yfov from horizontal 90° at 2:1 aspect; looks down -X from +X (Y-up space).
    let cam = &json["cameras"][0];
    assert_eq!(cam["type"], "perspective");
    let yfov = cam["perspective"]["yfov"].as_f64().unwrap();
    assert!((yfov - 2.0 * (0.5f64).atan()).abs() < 1e-9, "yfov={yfov}");
    let nodes = json["nodes"].as_array().unwrap();
    let cam_node = nodes.iter().find(|n| n["name"] == "main").unwrap();
    let t = cam_node["translation"].as_array().unwrap();
    assert!((t[0].as_f64().unwrap() - 1.5).abs() < 1e-9 && (t[1].as_f64().unwrap() - 1.3).abs() < 1e-9, "metres, Y-up: {t:?}");

    // KHR_lights_punctual spot; area light has no KHR equivalent and is extras-only.
    assert!(json["extensionsUsed"].as_array().unwrap().iter().any(|e| e == "KHR_lights_punctual"));
    let lights = json["extensions"]["KHR_lights_punctual"]["lights"].as_array().unwrap();
    assert_eq!(lights.len(), 1);
    assert_eq!(lights[0]["type"], "spot");
    assert!((lights[0]["spot"]["outerConeAngle"].as_f64().unwrap() - 30f64.to_radians()).abs() < 1e-9);
    let win = nodes.iter().find(|n| n["name"] == "window").unwrap();
    assert!(win.get("extensions").is_none() && win["extras"]["forma_light"] == "window");

    // Lossless staging extras in metres.
    let st = &json["extras"]["forma_staging"];
    assert_eq!(st["active_camera"], "main");
    assert_eq!(st["render"]["width"], 1000);
    let size = st["lights"]["window"]["size"].as_array().unwrap();
    assert!((size[0].as_f64().unwrap() - 1.6).abs() < 1e-9);
    assert!((st["cameras"]["main"]["pos"][0].as_f64().unwrap() - 1.5).abs() < 1e-9);

    // Unstaged scenes keep the previous GLB shape.
    let mut plain = strict_scene();
    eval(&mut plain, "a = box(1,1,1)\nb = box(1,1,1, at=(3,0,0))").unwrap();
    let (pj, _) = glb_parts(&plain.export_scene_bytes("glb").unwrap());
    assert!(pj.get("cameras").is_none() && pj.get("extras").is_none() && pj.get("extensions").is_none());
}

#[test]
fn textured_materials_embed_images_and_world_scale_uvs() {
    let mut s = strict_scene();
    with_png_asset(&mut s, "oak.png");
    with_png_asset(&mut s, "art.png");
    let obs = eval(
        &mut s,
        "floor = box(4, 4, 0.1, z0=-0.1) | mat(\"oak\", color=(1,1,1), tex=\"oak.png\", normal_tex=\"oak.png\", rough_tex=\"oak.png\", tile=2, normal_strength=0.5)\n\
         art = box(0.02, 1.2, 0.8, at=(5, 0.3, 1.5)) | mat(\"canvas\", tex=\"art.png\", tile=\"fit\")\n\
         plain = box(1, 1, 1, at=(-5, 0, 0)) | mat(\"paint\", color=(0.8, 0.2, 0.2))",
    )
    .unwrap();
    assert!(obs.ok, "{}", obs.text);
    let (json, bin) = glb_parts(&s.export_scene_bytes("glb").unwrap());

    // One embedded image + texture per unique key, REPEAT sampler.
    assert_eq!(json["images"].as_array().unwrap().len(), 2);
    assert_eq!(json["images"][0]["mimeType"], "image/png");
    assert_eq!(json["samplers"][0]["wrapS"], 10497);
    let oak = json["materials"].as_array().unwrap().iter().find(|m| m["name"] == "oak").unwrap();
    let pbr = &oak["pbrMetallicRoughness"];
    assert!(pbr["baseColorTexture"]["index"].is_u64());
    assert_eq!(pbr["metallicRoughnessTexture"]["index"], pbr["baseColorTexture"]["index"]);
    assert_eq!(pbr["roughnessFactor"], 1.0);
    assert_eq!(oak["normalTexture"]["scale"], 0.5);

    // World-scale UVs: a 4 m floor at tile=2 spans exactly 2 repeats.
    let uv = mesh_uvs(&json, &bin, "floor");
    let us: Vec<f32> = uv.iter().step_by(2).copied().collect();
    let span = us.iter().cloned().fold(f32::MIN, f32::max) - us.iter().cloned().fold(f32::MAX, f32::min);
    assert!((span - 2.0).abs() < 1e-5, "u span {span}");

    // tile="fit": one repeat across the part bounds.
    let fit = mesh_uvs(&json, &bin, "art");
    assert!(fit.iter().all(|v| (-1e-5..=1.0 + 1e-5).contains(v)), "{fit:?}");
    assert!(fit.iter().any(|v| *v < 1e-5) && fit.iter().any(|v| *v > 1.0 - 1e-5));

    // Untextured parts stay UV-free (no TEXCOORD_0 regression, see #113).
    let plain = json["meshes"].as_array().unwrap().iter().find(|m| m["name"] == "plain").unwrap();
    assert!(plain["primitives"][0]["attributes"].get("TEXCOORD_0").is_none());
}

#[test]
fn texture_errors_and_sandbox() {
    let mut s = strict_scene();
    s.insert_asset("notes.txt", b"hello".to_vec());
    let err = eval(&mut s, "a = box(1,1,1) | mat(\"m\", tex=\"notes.txt\")").unwrap_err();
    assert!(err.contains("must be a PNG or JPEG"), "{err}");

    let err = eval(&mut s, "a = box(1,1,1) | mat(\"m\", tex=\"/definitely/missing.png\")").unwrap_err();
    assert!(err.contains("cannot resolve path"), "{err}");

    with_png_asset(&mut s, "t.png");
    let err = eval(&mut s, "a = box(1,1,1) | mat(\"m\", tex=\"t.png\", tile=0)").unwrap_err();
    assert!(err.contains("tile must be a positive size"), "{err}");

    let obs = eval(&mut s, "a = box(1,1,1) | mat(\"m\", tile=2)").unwrap();
    assert!(obs.text.contains("tile/normal_strength ignored"), "{}", obs.text);

    let mut sandboxed = strict_scene();
    sandboxed.allow_fs_import = false;
    let err = eval(&mut sandboxed, "a = box(1,1,1) | mat(\"m\", tex=\"oak.png\")").unwrap_err();
    assert!(err.contains("filesystem import disabled"), "{err}");
    let err = eval(&mut sandboxed, "env(\"hdri\", path=\"sky.hdr\")").unwrap_err();
    assert!(err.contains("filesystem import disabled"), "{err}");
    // Preloaded assets (npm/WASM) are accepted for HDRIs by their caller path.
    sandboxed.insert_asset("sky.hdr", b"#?RADIANCE".to_vec());
    eval(&mut sandboxed, "env(\"hdri\", path=\"sky.hdr\", rotation=90)").unwrap();
    assert!(matches!(&sandboxed.staging.environment, Some(Environment::Hdri { path, .. }) if path == "sky.hdr"));
}

#[test]
fn photo_render_rejects_unsupported_extensions_without_blender() {
    let mut s = strict_scene();
    eval(&mut s, "a = box(1,1,1)").unwrap();
    let err = s.render_photo(std::path::Path::new("out.webp")).unwrap_err().to_string();
    assert!(err.contains("supports .png, .jpg, .jpeg, .exr"), "{err}");
}

/// End-to-end Cycles render through a real Blender (run with `cargo test -- --ignored`).
#[test]
#[ignore = "needs Blender 4.2+ (BLENDER_BIN or `blender` on PATH)"]
fn photo_render_with_blender() {
    let mut s = strict_scene();
    with_png_asset(&mut s, "t.png");
    eval(
        &mut s,
        "walls = room(3, 3, 2.5, openings=[(\"s\", 0, 0.8, 1.2, 1.2)]) | mat(\"plaster\", color=(0.9,0.9,0.88), roughness=0.9)\n\
         floor = box(3.3, 3.3, 0.1, z0=-0.1) | mat(\"floor\", color=(1,1,1), tex=\"t.png\", tile=1)\n\
         ceiling = box(3.3, 3.3, 0.1, z0=2.5)\n\
         glass = box(1.2, 0.01, 1.2, at=(0, -1.6, 0), z0=0.8) | mat(\"glass\", transmission=1, roughness=0)\n\
         env(\"sky\", sun_elev=30, sun_azimuth=270)\n\
         light(\"point\", pos=(0, 0.5, 2.2), power=40, temp=3000)\n\
         camera(\"main\", pos=(1.2, 1.2, 1.4), target=(-0.5, -1, 1.2), lens=18)\n\
         render(samples=8, size=(160, 90), denoise=false)",
    )
    .unwrap();
    let out = std::env::temp_dir().join(format!("forma_photo_test_{}.png", std::process::id()));
    let summary = s.render_photo(&out).unwrap();
    assert!(summary.contains("160x90") && summary.contains("camera=main") && summary.contains("glass=1"), "{summary}");
    let bytes = std::fs::read(&out).unwrap();
    assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G']));
    let _ = std::fs::remove_file(&out);
}
