//! Surface data of an imported GLB (UVs, colours, tangents, normals, materials, textures) must
//! survive rigging and export.

use bonedry_cli::BoneDryEngine;
use bonedry_core::{Transform, Vec3};
use bonedry_export::import_glb_bytes;
use serde_json::{json, Value};
use std::path::PathBuf;

const PNG_A: &[u8] = b"\x89PNG not really, but BoneDry must not care";
const PNG_B: &[u8] = b"\x89PNG second image";

const RIGID: &str = r#"clip = load() | rig_from_parts(name="r") | animate(name="spin", duration=1.0, fps=4) | turntable(turns=1)"#;
const SKINNED: &str = r#"
body = load()
rig = skeleton("s")
  | bone("a", head=(0,0,0), tail=(0,0,0.5))
  | bone("b", parent="a", head=(0,0,0.5), tail=(0,0,1))
  | bind_skin(mesh="body", res=16, mode="lbs")
clip = rig | animate(name="spin", duration=1.0, fps=4) | turntable(turns=1)
"#;

fn glb(mut j: Value, mut bin: Vec<u8>) -> Vec<u8> {
    bin.resize(bin.len().next_multiple_of(4), 0);
    j["asset"] = json!({ "version": "2.0" });
    j["buffers"] = json!([{ "byteLength": bin.len() }]);
    let mut text = serde_json::to_vec(&j).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut out = b"glTF\x02\0\0\0".to_vec();
    out.extend(((28 + text.len() + bin.len()) as u32).to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(text);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    out
}

fn parse(glb: &[u8]) -> (Value, Vec<u8>) {
    let n = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    (serde_json::from_slice(&glb[20..20 + n]).unwrap(), glb[28 + n..].to_vec())
}

struct Builder {
    j: Value,
    bin: Vec<u8>,
}

impl Builder {
    fn view(&mut self, bytes: &[u8]) -> usize {
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        let views = self.j["bufferViews"].as_array_mut().unwrap();
        views.push(json!({ "buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len() }));
        self.bin.extend(bytes);
        views.len() - 1
    }

    fn accessor(&mut self, bytes: &[u8], component: u32, kind: &str, count: usize) -> usize {
        let view = self.view(bytes);
        let accessors = self.j["accessors"].as_array_mut().unwrap();
        accessors.push(json!({ "bufferView": view, "componentType": component, "type": kind, "count": count }));
        accessors.len() - 1
    }

    fn floats(&mut self, rows: &[&[f32]]) -> usize {
        let bytes: Vec<u8> = rows.iter().flat_map(|r| r.iter()).flat_map(|v| v.to_le_bytes()).collect();
        self.accessor(&bytes, 5126, ["", "SCALAR", "VEC2", "VEC3", "VEC4"][rows[0].len()], rows.len())
    }
}

/// A unit-high box side strip in two primitives with different materials. Vertices 0/1 of the second
/// primitive coincide with 2/3 of the first (a UV seam) and share a smooth normal there.
fn textured() -> Builder {
    let mut b = Builder {
        j: json!({ "accessors": [], "bufferViews": [], "scenes": [{ "nodes": [0] }], "nodes": [{ "name": "body", "mesh": 0 }] }),
        bin: Vec::new(),
    };
    let (img_a, img_b) = (b.view(PNG_A), b.view(PNG_B));
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let mut primitives = Vec::new();
    // (positions, normals, uvs) in glTF Y-up
    let strips: [([[f32; 3]; 4], [[f32; 3]; 4], [[f32; 2]; 4]); 2] = [
        (
            [[-0.1, 0.0, 0.1], [-0.1, 1.0, 0.1], [0.1, 0.0, 0.1], [0.1, 1.0, 0.1]],
            [[-s, 0.0, s], [-s, 0.0, s], [s, 0.0, s], [s, 0.0, s]],
            [[0.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 1.0]],
        ),
        (
            [[0.1, 0.0, 0.1], [0.1, 1.0, 0.1], [0.1, 0.0, -0.1], [0.1, 1.0, -0.1]],
            [[s, 0.0, s], [s, 0.0, s], [s, 0.0, -s], [s, 0.0, -s]],
            [[0.6, 0.1], [0.6, 0.9], [0.9, 0.1], [0.9, 0.9]],
        ),
    ];
    for (material, (p, n, uv)) in strips.iter().enumerate() {
        let mut attributes = json!({
            "POSITION": b.floats(&p.iter().map(|v| &v[..]).collect::<Vec<_>>()),
            "NORMAL": b.floats(&n.iter().map(|v| &v[..]).collect::<Vec<_>>()),
            "TEXCOORD_0": b.floats(&uv.iter().map(|v| &v[..]).collect::<Vec<_>>()),
        });
        if material == 0 {
            attributes["TANGENT"] = json!(b.floats(&[&[s, 0.0, s, -1.0][..]; 4]));
            // Normalized RGB bytes: 3-byte elements that need padding to a 4-byte stride.
            let view = b.view(&[1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 12, 0]);
            b.j["bufferViews"][view]["byteStride"] = json!(4);
            let accessors = b.j["accessors"].as_array_mut().unwrap();
            accessors.push(json!({ "bufferView": view, "componentType": 5121, "normalized": true, "type": "VEC3", "count": 4 }));
            attributes["COLOR_0"] = json!(accessors.len() - 1);
        }
        let idx: Vec<u8> = [0u16, 2, 1, 1, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
        let indices = b.accessor(&idx, 5123, "SCALAR", 6);
        primitives.push(json!({ "attributes": attributes, "indices": indices, "material": material }));
    }
    b.j["meshes"] = json!([{ "primitives": primitives }]);
    b.j["images"] = json!([
        { "name": "a", "mimeType": "image/png", "bufferView": img_a },
        { "name": "b", "mimeType": "image/png", "bufferView": img_b }
    ]);
    b.j["samplers"] = json!([{ "wrapS": 33071 }]);
    b.j["textures"] = json!([{ "source": 1, "sampler": 0 }, { "source": 0 }]);
    b.j["extensionsUsed"] = json!(["KHR_texture_transform", "KHR_materials_clearcoat"]);
    b.j["materials"] = json!([
        { "name": "cloth", "doubleSided": true, "alphaMode": "MASK",
          "pbrMetallicRoughness": { "baseColorTexture": { "index": 1, "extensions": { "KHR_texture_transform": { "scale": [2, 2] } } } },
          "normalTexture": { "index": 0, "scale": 0.5 } },
        { "name": "metal", "pbrMetallicRoughness": { "metallicFactor": 0.9 },
          "extensions": { "KHR_materials_clearcoat": { "clearcoatTexture": { "index": 0 } } } }
    ]);
    b
}

fn export(source: Vec<u8>, script: &str, path: &str) -> (Value, Vec<u8>) {
    let mut engine = BoneDryEngine::new_in_memory();
    engine.mount_file("-", source);
    engine.eval_script(script, false, &[PathBuf::from(path)], None).unwrap();
    let arts = engine.take_captured_outputs();
    let art = arts.iter().find(|a| a.path.to_string_lossy().ends_with(".glb")).expect("a .glb artifact");
    let (j, bin) = parse(&art.bytes);
    assert!(!has_null(&j), "glTF does not allow null: {j}");
    (j, bin)
}

fn has_null(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Array(a) => a.iter().any(has_null),
        Value::Object(o) => o.values().any(has_null),
        _ => false,
    }
}

/// Tightly packed bytes of an accessor.
fn bytes(j: &Value, bin: &[u8], accessor: &Value) -> Vec<u8> {
    let a = &j["accessors"][accessor.as_u64().expect("accessor index") as usize];
    let v = &j["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
    let width = match a["type"].as_str().unwrap() { "SCALAR" => 1, "VEC2" => 2, "VEC3" => 3, _ => 4 };
    let size = width * match a["componentType"].as_u64().unwrap() { 5121 => 1, 5123 => 2, _ => 4 };
    let start = (v["byteOffset"].as_u64().unwrap_or(0) + a["byteOffset"].as_u64().unwrap_or(0)) as usize;
    let stride = v["byteStride"].as_u64().unwrap_or(size) as usize;
    (0..a["count"].as_u64().unwrap() as usize).flat_map(|i| bin[start + i * stride..][..size as usize].to_vec()).collect()
}

fn floats(j: &Value, bin: &[u8], accessor: &Value) -> Vec<f32> {
    bytes(j, bin, accessor).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn assert_close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6), "{what}: {a:?} != {b:?}");
}

/// Names of the images behind every texture slot of a material, following textures and sources.
fn image_bytes(j: &Value, bin: &[u8], slot: &Value) -> Vec<u8> {
    let texture = &j["textures"][slot["index"].as_u64().expect("texture index") as usize];
    let image = &j["images"][texture["source"].as_u64().expect("image index") as usize];
    let v = &j["bufferViews"][image["bufferView"].as_u64().expect("embedded image") as usize];
    bin[v["byteOffset"].as_u64().unwrap() as usize..][..v["byteLength"].as_u64().unwrap() as usize].to_vec()
}

fn only_mesh(j: &Value) -> &Vec<Value> {
    let meshes = j["meshes"].as_array().unwrap();
    assert_eq!(meshes.len(), 1);
    meshes[0]["primitives"].as_array().unwrap()
}

fn assert_surface_kept(source: &Builder, j: &Value, bin: &[u8]) {
    let (sp, op) = (source.j["meshes"][0]["primitives"].as_array().unwrap(), only_mesh(j));
    assert_eq!(op.len(), 2, "one primitive per material");
    for (s, o) in sp.iter().zip(op) {
        for (name, accessor) in s["attributes"].as_object().unwrap() {
            let out = &o["attributes"][name];
            assert!(out.is_u64(), "{name} was lost");
            if name == "COLOR_0" {
                assert_eq!(bytes(&source.j, &source.bin, accessor), bytes(j, bin, out), "{name}");
                assert_eq!(j["accessors"][out.as_u64().unwrap() as usize]["normalized"], true);
            } else {
                assert_close(&floats(&source.j, &source.bin, accessor), &floats(j, bin, out), name);
            }
        }
        let idx = bytes(j, bin, &o["indices"]);
        let idx: Vec<u32> = idx.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(idx, [0, 2, 1, 1, 2, 3]);
    }
    let mats: Vec<&Value> = op.iter().map(|p| &j["materials"][p["material"].as_u64().unwrap() as usize]).collect();
    assert_eq!(mats[0]["name"], "cloth");
    assert_eq!(mats[0]["doubleSided"], true);
    assert_eq!(mats[0]["alphaMode"], "MASK");
    assert_eq!(mats[0]["normalTexture"]["scale"], 0.5);
    let base = &mats[0]["pbrMetallicRoughness"]["baseColorTexture"];
    assert_eq!(base["extensions"]["KHR_texture_transform"]["scale"], json!([2, 2]));
    assert_eq!(image_bytes(j, bin, base), PNG_A);
    assert_eq!(image_bytes(j, bin, &mats[0]["normalTexture"]), PNG_B);
    assert_eq!(mats[1]["name"], "metal");
    assert_eq!(image_bytes(j, bin, &mats[1]["extensions"]["KHR_materials_clearcoat"]["clearcoatTexture"]), PNG_B);
    assert_eq!(j["images"].as_array().unwrap().len(), 2, "shared images are written once");
    let normal_texture = &j["textures"][mats[0]["normalTexture"]["index"].as_u64().unwrap() as usize];
    assert_eq!(j["samplers"][normal_texture["sampler"].as_u64().unwrap() as usize]["wrapS"], 33071);
    let mut used: Vec<&str> = j["extensionsUsed"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    used.sort_unstable();
    assert_eq!(used, ["KHR_materials_clearcoat", "KHR_texture_transform"]);
}

#[test]
fn rigid_export_keeps_surface_data() {
    let b = textured();
    let (j, bin) = export(glb(b.j.clone(), b.bin.clone()), RIGID, "out.glb");
    assert_surface_kept(&b, &j, &bin);
    assert_eq!(j["animations"].as_array().unwrap().len(), 1);
}

#[test]
fn skinned_export_keeps_surface_data_for_every_engine_target() {
    let b = textured();
    for path in ["out.glb", "out.unity.glb", "out.godot.glb", "out.ue.glb"] {
        let (j, bin) = export(glb(b.j.clone(), b.bin.clone()), SKINNED, path);
        assert_surface_kept(&b, &j, &bin);
        assert_eq!(j["skins"].as_array().unwrap().len(), 1, "{path}");
        for p in only_mesh(&j) {
            let w = floats(&j, &bin, &p["attributes"]["WEIGHTS_0"]);
            assert_eq!(w.len(), 16);
            assert!(w.chunks_exact(4).all(|c| (c.iter().sum::<f32>() - 1.0).abs() < 1e-4));
            assert_eq!(bytes(&j, &bin, &p["attributes"]["JOINTS_0"]).len(), 32);
        }
    }
}

#[test]
fn second_round_trip_is_lossless() {
    let b = textured();
    let (j, bin) = export(glb(b.j.clone(), b.bin.clone()), RIGID, "out.glb");
    let (j2, bin2) = export(glb(j, bin), RIGID, "out.glb");
    assert_eq!(j2["images"].as_array().unwrap().len(), 2);
    let base = &j2["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"];
    assert_eq!(image_bytes(&j2, &bin2, base), PNG_A);
}

#[test]
fn malformed_optional_surface_data_is_dropped_not_fatal() {
    let edits: [(&str, fn(&mut Value)); 8] = [
        ("wrong count", |j| j["accessors"][2]["count"] = json!(3)),
        ("range", |j| j["accessors"][2]["byteOffset"] = json!(1u64 << 40)),
        ("overflow", |j| j["accessors"][2]["byteOffset"] = json!(u64::MAX)),
        ("unknown component type", |j| j["accessors"][2]["componentType"] = json!(1)),
        ("missing accessor", |j| j["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = json!(999)),
        ("needs KHR_mesh_quantization", |j| j["accessors"][2]["componentType"] = json!(5123)),
        ("wrong type", |j| j["accessors"][2]["type"] = json!("VEC3")),
        ("sparse", |j| j["accessors"][2]["sparse"] = json!({ "count": 1 })),
    ];
    for (what, edit) in edits {
        let mut b = textured();
        edit(&mut b.j);
        let (j, _) = export(glb(b.j, b.bin), RIGID, "out.glb");
        let p = only_mesh(&j);
        assert!(p[0]["attributes"].get("TEXCOORD_0").is_none(), "{what}");
        assert!(p[1]["attributes"].get("TEXCOORD_0").is_some(), "{what}");
    }

    let mut b = textured();
    b.j["images"][0]["bufferView"] = json!(999); // used by cloth's base colour
    b.j["materials"][1]["extensions"]["KHR_materials_clearcoat"]["clearcoatTexture"]["index"] = json!(77);
    let (j, _) = export(glb(b.j, b.bin), RIGID, "out.glb");
    assert!(j["materials"][0]["pbrMetallicRoughness"].get("baseColorTexture").is_none());
    assert!(j["materials"][0].get("normalTexture").is_some());
    assert!(j["materials"][1]["extensions"]["KHR_materials_clearcoat"].get("clearcoatTexture").is_none());
}

#[test]
fn missing_or_invalid_normals_are_recomputed() {
    for value in [0.0f32, f32::NAN] {
        let mut b = textured();
        let view = b.j["accessors"][1]["bufferView"].as_u64().unwrap() as usize;
        let start = b.j["bufferViews"][view]["byteOffset"].as_u64().unwrap() as usize;
        for c in b.bin[start..start + 48].chunks_exact_mut(4) {
            c.copy_from_slice(&value.to_le_bytes());
        }
        let (j, bin) = export(glb(b.j, b.bin), RIGID, "out.glb");
        let n = floats(&j, &bin, &only_mesh(&j)[0]["attributes"]["NORMAL"]);
        assert_close(&n, &[0.0, 0.0, 1.0].repeat(4), "face normal");
    }
}

#[test]
fn node_scale_keeps_normals_correct() {
    // A non-uniform scale bends normals by the inverse scale; tangents would be wrong, so they are dropped.
    let mut b = textured();
    b.j["nodes"][0]["scale"] = json!([2.0, 1.0, 1.0]);
    let (j, bin) = export(glb(b.j, b.bin), RIGID, "out.glb");
    let p = &only_mesh(&j)[0]["attributes"];
    let l = 5.0f32.sqrt();
    assert_close(&floats(&j, &bin, &p["NORMAL"])[..3], &[-1.0 / l, 0.0, 2.0 / l], "normal");
    assert!(p.get("TANGENT").is_none());
    assert!(p.get("TEXCOORD_0").is_some());

    let mut b = textured();
    b.j["nodes"][0]["scale"] = json!([2.0, 2.0, 2.0]);
    let (j, _) = export(glb(b.j, b.bin), RIGID, "out.glb");
    assert!(only_mesh(&j)[0]["attributes"].get("TANGENT").is_some());
}

#[test]
fn facial_morph_targets_cover_every_primitive() {
    let b = textured();
    let script = SKINNED.replace("turntable(turns=1)", "turntable(turns=1) | blink_cycle()");
    let (j, _) = export(glb(b.j, b.bin), &script, "out.glb");
    let counts: Vec<usize> = only_mesh(&j).iter().map(|p| p["targets"].as_array().map_or(0, Vec::len)).collect();
    assert_eq!(counts, [3, 3], "glTF requires the same number of targets on all primitives");
}

#[test]
fn recoloured_prop_uses_the_new_colour() {
    let b = textured();
    let script = r#"
prop = load()
rig = skeleton("s") | bone("a", head=(0,0,0), tail=(0,0,0.5)) | socket("hand", parent="a") | equip("body", socket="hand", color=(1,0,0))
clip = rig | animate(name="spin", duration=1.0, fps=4) | turntable(turns=1)
"#;
    let (j, _) = export(glb(b.j, b.bin), script, "out.glb");
    for p in only_mesh(&j) {
        let m = &j["materials"][p["material"].as_u64().unwrap() as usize];
        assert_eq!(m["pbrMetallicRoughness"]["baseColorFactor"], json!([1.0, 0.0, 0.0, 1.0]));
        assert!(m["pbrMetallicRoughness"].get("baseColorTexture").is_none());
    }
}

#[test]
fn mesh_without_normals_still_exports() {
    let mut mesh = bonedry_core::TriMesh::make_box("body", 1.0, 1.0, 1.0);
    mesh.normals.clear();
    let parts = import_glb_bytes(&glb(textured().j, textured().bin)).unwrap();
    let mut rig = rigid_rig(&parts[0].mesh);
    rig.links[0].mesh = Some(std::sync::Arc::new(mesh));
    assert!(bonedry_export::export_glb_bytes(&rig, None).is_ok());
}

fn rigid_rig(mesh: &bonedry_core::TriMesh) -> bonedry_core::RigGraph {
    let part = bonedry_bind::PartInput {
        name: "body".into(),
        mesh: std::sync::Arc::new(mesh.clone()),
        rest_world: Transform::IDENTITY,
        tags: Vec::new(),
    };
    bonedry_bind::bind_rigid_assembly("r", &[part], None, 1000.0).unwrap()
}

#[test]
fn transformed_mesh_drops_only_its_tangents() {
    let b = textured();
    let mesh = import_glb_bytes(&glb(b.j, b.bin)).unwrap().remove(0).mesh;
    let moved = mesh.transformed(&Transform::from_pos(Vec3::new(1.0, 0.0, 0.0)));
    let names = |m: &bonedry_core::TriMesh| -> Vec<String> {
        m.surface.as_ref().unwrap().primitives[0].attributes.iter().map(|a| a.name.clone()).collect()
    };
    assert!(names(&mesh).contains(&"TANGENT".to_string()));
    assert!(!names(&moved).contains(&"TANGENT".to_string()));
    assert!(names(&moved).contains(&"TEXCOORD_0".to_string()));
}
