use bonedry_core::{
    DeformMode, Quat, RigGraph, SkinBinding, SkinnedMesh, Transform, TriMesh, Vec3,
};
use bonedry_export::{attach_skin_to_glb, export_glb_bytes, import_glb_bytes, SkinAttachOptions};
use serde_json::{json, Value};
use std::sync::Arc;

const CHECKER_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd, 0xd4, 0x9a,
    0x73, 0x00, 0x00, 0x00, 0x10, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xff, 0xff, 0x3f,
    0x03, 0x04, 0x00, 0x59, 0x00, 0x29, 0xe4, 0x05, 0xfb, 0x5e, 0x20, 0xf7, 0x4b, 0x00, 0x00, 0x00,
    0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

#[derive(Default)]
struct FixtureBuffer {
    bytes: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl FixtureBuffer {
    fn push_view(&mut self, bytes: &[u8]) -> usize {
        while self.bytes.len() % 4 != 0 {
            self.bytes.push(0);
        }
        let index = self.views.len();
        self.views.push(json!({
            "buffer": 0, "byteOffset": self.bytes.len(), "byteLength": bytes.len()
        }));
        self.bytes.extend_from_slice(bytes);
        index
    }

    fn push_floats<const N: usize>(&mut self, rows: &[[f32; N]]) -> usize {
        let bytes: Vec<_> = rows
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let view = self.push_view(&bytes);
        let index = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view, "componentType": 5126, "count": rows.len(), "type": format!("VEC{N}")
        }));
        index
    }

    fn add_primitive(&mut self, x: f32, mirrored: bool) -> Value {
        let position = self.push_floats(&[[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]);
        self.accessors[position]["min"] = json!([x, 0., 0.]);
        self.accessors[position]["max"] = json!([x + 1., 1., 0.]);
        let normal = self.push_floats(&[[0., 0., 1.]; 3]);
        let (uv, tangent) = if mirrored {
            ([[0., 0.], [0., 1.], [1., 0.]], [0., 1., 0., -1.])
        } else {
            ([[0., 0.], [1., 0.], [0., 1.]], [1., 0., 0., 1.])
        };
        let uv = self.push_floats(&uv);
        let tangent = self.push_floats(&[tangent; 3]);
        let color = if mirrored {
            let view = self.push_view(&[255, 0, 0, 0, 0, 128, 0, 0, 0, 0, 255, 0]);
            self.views[view]["byteStride"] = json!(4);
            let index = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view, "componentType": 5121, "normalized": true,
                "count": 3, "type": "VEC3"
            }));
            index
        } else {
            self.push_floats(&[
                [0.2, 0.4, 0.6, 1.],
                [0.9, 0.3, 0.6, 0.5],
                [0.1, 0.2, 0.9, 0.8],
            ])
        };
        let view = self.push_view(&[0, 0, 1, 0, 2, 0]);
        let indices = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view, "componentType": 5123, "count": 3, "type": "SCALAR"
        }));
        json!({
            "attributes": {
                "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv, "TANGENT": tangent, "COLOR_0": color
            },
            "indices": indices, "material": usize::from(mirrored), "mode": 4
        })
    }
}

fn fixture() -> Vec<u8> {
    let mut bin = FixtureBuffer::default();
    let primitives = [bin.add_primitive(0., false), bin.add_primitive(2., true)];
    let image_view = bin.push_view(CHECKER_PNG);
    let gltf = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"translation": [3, -1, 2], "children": [1]},
            {"name": "painted_checker", "mesh": 0, "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,2,0,1]}
        ],
        "meshes": [{"primitives": primitives}],
        "materials": [
            {"name": "checker", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
            {"name": "mirrored checker", "doubleSided": true, "pbrMetallicRoughness": {
                "baseColorFactor": [0.5, 1., 0.5, 1.], "baseColorTexture": {"index": 0}
            }}
        ],
        "textures": [{"sampler": 0, "source": 0}],
        "images": [{"bufferView": image_view, "mimeType": "image/png"}],
        "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33648, "wrapT": 10497}],
        "buffers": [{"byteLength": bin.bytes.len()}],
        "bufferViews": bin.views,
        "accessors": bin.accessors
    });
    encode(&gltf, &bin.bytes)
}

fn encode(gltf: &Value, bin: &[u8]) -> Vec<u8> {
    let mut bytes = b"glTF\x02\x00\x00\x00\x00\x00\x00\x00".to_vec();
    for (kind, payload, pad) in [
        (b"JSON", serde_json::to_vec(gltf).unwrap(), b' '),
        (b"BIN\0", bin.to_vec(), 0),
    ] {
        let length = (payload.len() + 3) & !3;
        bytes.extend_from_slice(&(length as u32).to_le_bytes());
        bytes.extend_from_slice(kind);
        bytes.extend_from_slice(&payload);
        bytes.resize(bytes.len() + length - payload.len(), pad);
    }
    let length = bytes.len() as u32;
    bytes[8..12].copy_from_slice(&length.to_le_bytes());
    bytes
}

fn decode(bytes: &[u8]) -> (Value, &[u8]) {
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(word(bytes, 8), bytes.len());
    let json_end = 20 + word(bytes, 12);
    let bin_end = json_end + 8 + word(bytes, json_end);
    assert_eq!(&bytes[16..20], b"JSON");
    assert_eq!(&bytes[json_end + 4..json_end + 8], b"BIN\0");
    (
        serde_json::from_slice(&bytes[20..json_end]).unwrap(),
        &bytes[json_end + 8..bin_end],
    )
}

fn word(bytes: &[u8], offset: usize) -> usize {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize
}

fn index(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
}

fn accessor_data<'a>(doc: &Value, bin: &'a [u8], accessor: &Value) -> &'a [u8] {
    let view = &doc["bufferViews"][index(&accessor["bufferView"])];
    let start = index(&view["byteOffset"]);
    &bin[start..start + index(&view["byteLength"])]
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn skeleton() -> RigGraph {
    let mut rig = RigGraph::new("checker_rig");
    let root = rig.add_bone_world("root", None, Vec3::ZERO, Vec3::Z, None);
    let parent = Transform::from_pos_rot(
        Vec3::new(10., 20., 30.),
        Quat::from_axis_angle(Vec3::Z, std::f64::consts::FRAC_PI_2),
    );
    rig.links[root.0].rest_world = parent;
    let child = rig.add_bone_world("child", Some(root), Vec3::ZERO, Vec3::Z, None);
    rig.links[child.0].rest_world = parent.compose(&Transform {
        pos: Vec3::new(1., 2., 3.),
        rot: Quat::from_axis_angle(Vec3::X, std::f64::consts::FRAC_PI_6),
        scale: Vec3::new(2., 3., 4.),
    });
    rig.add_bone_world("third", Some(root), Vec3::Y, Vec3::Y + Vec3::Z, None);
    rig.add_bone_world("fourth", Some(root), Vec3::X, Vec3::X + Vec3::Z, None);
    rig
}

fn binding() -> SkinBinding {
    SkinBinding::Skinned {
        joints: vec![
            [3, 2, 1, 0],
            [3, 2, 1, 0],
            [3, 2, 1, 0],
            [2, 3, 0, 1],
            [2, 3, 0, 1],
            [2, 3, 0, 1],
        ],
        weights: vec![[0.4, 0.25, 0.25, 0.1]; 6],
        cor_centers: None,
    }
}

fn attach(bytes: &[u8], max_influences: Option<usize>) -> Vec<u8> {
    attach_skin_to_glb(
        bytes,
        &skeleton(),
        &binding(),
        SkinAttachOptions { max_influences },
    )
    .unwrap()
}

fn values<const N: usize>(value: &Value) -> [f64; N] {
    std::array::from_fn(|i| value[i].as_f64().unwrap())
}

fn node_trs(doc: &Value, index: usize) -> Transform {
    let node = &doc["nodes"][index];
    let [x, y, z, w] = values(&node["rotation"]);
    Transform {
        pos: Vec3::from_array(values(&node["translation"])),
        rot: Quat::from_xyzw(x, y, z, w),
        scale: Vec3::from_array(values(&node["scale"])),
    }
}

fn assert_near(actual: Vec3, expected: Vec3) {
    assert!(
        (actual - expected).length() < 1e-5,
        "{actual:?} != {expected:?}"
    );
}

fn skin_position(position: Vec3, matrix: &[f32]) -> Vec3 {
    let at = |i| f64::from(matrix[i]);
    Vec3::new(at(0), at(1), at(2)) * position.x
        + Vec3::new(at(4), at(5), at(6)) * position.y
        + Vec3::new(at(8), at(9), at(10)) * position.z
        + Vec3::new(at(12), at(13), at(14))
}

#[test]
fn preserves_textured_primitives_and_bind_pose() {
    let source = fixture();
    let output = attach(&source, None);
    let (before, original_bin) = decode(&source);
    let (after, bin) = decode(&output);
    assert_eq!(&bin[..original_bin.len()], original_bin);
    for key in ["materials", "images", "textures", "samplers"] {
        assert_eq!(after[key], before[key], "{key}");
    }
    for key in ["bufferViews", "accessors"] {
        let original = before[key].as_array().unwrap();
        assert_eq!(
            &after[key].as_array().unwrap()[..original.len()],
            original,
            "{key}"
        );
    }
    assert_eq!(after["nodes"][0], before["nodes"][0]);
    assert_eq!(after["nodes"][1]["matrix"], before["nodes"][1]["matrix"]);
    let skin = &after["skins"][index(&after["nodes"][1]["skin"])];
    let matrices = floats(accessor_data(
        &after,
        bin,
        &after["accessors"][index(&skin["inverseBindMatrices"])],
    ));
    let root = node_trs(&after, index(&skin["joints"][0]));
    let mut strip_skin_attributes = after["meshes"].clone();

    for (i, original) in before["meshes"][0]["primitives"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let primitive = &after["meshes"][0]["primitives"][i];
        let attrs = &primitive["attributes"];
        let position_acc = &after["accessors"][index(&attrs["POSITION"])];
        let joint_acc = &after["accessors"][index(&attrs["JOINTS_0"])];
        let weight_acc = &after["accessors"][index(&attrs["WEIGHTS_0"])];
        assert_eq!(joint_acc["type"], "VEC4");
        assert_eq!(joint_acc["componentType"], 5123);
        assert_eq!(weight_acc["type"], "VEC4");
        assert_eq!(weight_acc["componentType"], 5126);
        assert_eq!(joint_acc["count"], position_acc["count"]);
        assert_eq!(weight_acc["count"], position_acc["count"]);
        let joint_bytes = accessor_data(&after, bin, joint_acc);
        let weights = floats(accessor_data(&after, bin, weight_acc));
        let positions = floats(accessor_data(&after, bin, position_acc));
        for (vertex, position) in positions.chunks_exact(3).enumerate() {
            let position = Vec3::new(position[0].into(), position[1].into(), position[2].into());
            let mut skinned = Vec3::ZERO;
            for slot in 0..4 {
                let offset = (vertex * 4 + slot) * 2;
                let joint =
                    u16::from_le_bytes([joint_bytes[offset], joint_bytes[offset + 1]]) as usize;
                let joint_world = if joint == 0 {
                    root
                } else {
                    root.compose(&node_trs(&after, index(&skin["joints"][joint])))
                };
                let local = skin_position(position, &matrices[joint * 16..(joint + 1) * 16]);
                skinned +=
                    joint_world.transform_point(local) * f64::from(weights[vertex * 4 + slot]);
            }
            assert_near(skinned, position + Vec3::new(3., 1., 2.));
        }
        let attrs = strip_skin_attributes[0]["primitives"][i]["attributes"]
            .as_object_mut()
            .unwrap();
        attrs.remove("JOINTS_0");
        attrs.remove("WEIGHTS_0");
        assert_eq!(&strip_skin_attributes[0]["primitives"][i], original);
    }
    assert_eq!(strip_skin_attributes, before["meshes"]);
}

#[test]
fn attaches_joint_tree_with_parent_relative_trs() {
    let output = attach(&fixture(), None);
    let (doc, _) = decode(&output);
    let skin = &doc["skins"][0];
    let root = index(&skin["skeleton"]);
    assert_eq!(skin["joints"], json!([2, 3, 4, 5]));
    assert_eq!(doc["scenes"][0]["nodes"], json!([0, root]));
    assert_eq!(doc["nodes"][root]["children"], json!([3, 4, 5]));
    assert_near(node_trs(&doc, root).pos, Vec3::new(10., 30., -20.));
    let child = node_trs(&doc, 3);
    assert_near(child.pos, Vec3::new(1., 3., -2.));
    assert_near(child.scale, Vec3::new(2., 4., 3.));
    let expected = Quat::from_axis_angle(Vec3::X, std::f64::consts::FRAC_PI_6);
    assert!(child.rot.angle_between(expected) < 1e-7);
}

#[test]
fn truncates_influences_deterministically_in_primitive_order() {
    let source = fixture();
    let output = attach(&source, Some(2));
    assert_eq!(output, attach(&source, Some(2)));
    let (doc, bin) = decode(&output);
    for (primitive, expected_joints) in [[3, 1], [2, 0]].into_iter().enumerate() {
        let attrs = &doc["meshes"][0]["primitives"][primitive]["attributes"];
        let joint_acc = &doc["accessors"][index(&attrs["JOINTS_0"])];
        let weight_acc = &doc["accessors"][index(&attrs["WEIGHTS_0"])];
        for row in accessor_data(&doc, bin, joint_acc).chunks_exact(8) {
            assert_eq!(
                row,
                [expected_joints[0], 0, expected_joints[1], 0, 0, 0, 0, 0]
            );
        }
        for row in floats(accessor_data(&doc, bin, weight_acc)).chunks_exact(4) {
            assert_eq!(row, [0.4 / 0.65, 0.25 / 0.65, 0., 0.]);
            assert!((row.iter().sum::<f32>() - 1.0).abs() < f32::EPSILON);
        }
    }
}

#[test]
fn rejects_vertex_count_mismatches() {
    let source = fixture();
    let mut binding = binding();
    let SkinBinding::Skinned { weights, .. } = &mut binding else {
        unreachable!()
    };
    weights.pop();
    let err = attach_skin_to_glb(&source, &skeleton(), &binding, SkinAttachOptions::default())
        .unwrap_err();
    assert!(err.contains("vertex count mismatch"));
    assert!(err.contains("6 vertices"));
    assert!(err.contains("5 weight rows"));
}

#[test]
fn rejects_inconsistent_primitive_attribute_counts() {
    let source = fixture();
    let (mut doc, bin) = decode(&source);
    let tangent = index(&doc["meshes"][0]["primitives"][1]["attributes"]["TANGENT"]);
    doc["accessors"][tangent]["count"] = json!(2);
    let err = attach_skin_to_glb(
        &encode(&doc, bin),
        &skeleton(),
        &binding(),
        SkinAttachOptions::default(),
    )
    .unwrap_err();
    assert!(err.contains("primitive 1 TANGENT vertex count differs from POSITION"));
}

#[test]
fn trimesh_round_trip_preserves_surface_attributes() {
    let mut parts = import_glb_bytes(&fixture()).unwrap();
    let part = parts.remove(0);
    let mesh = part.mesh;
    assert_eq!(
        mesh.texcoords,
        [[0., 0.], [1., 0.], [0., 1.], [0., 0.], [0., 1.], [1., 0.]]
    );
    assert_eq!(&mesh.tangents[..3], &[[1., 0., 0., 1.]; 3]);
    assert_eq!(&mesh.tangents[3..], &[[0., 0., 1., -1.]; 3]);
    assert_eq!(mesh.colors[1], [0.9, 0.3, 0.6, 0.5]);
    assert_eq!(mesh.colors[4], [0., 128. / 255., 0., 1.]);

    let mut rig = skeleton();
    rig.links[0].mesh = Some(Arc::new(mesh.clone()));
    rig.skinned_meshes.push(SkinnedMesh {
        name: "skinned_checker".into(),
        mesh: Arc::new(mesh.clone()),
        rest_world: Transform::IDENTITY,
        joint_links: vec![rig.links[0].id],
        inverse_bind_transforms: vec![rig.links[0].rest_world.inverse_rigid()],
        joints: vec![[0; 4]; mesh.positions.len()],
        weights: vec![[1., 0., 0., 0.]; mesh.positions.len()],
        cor_centers: None,
        deform_mode: DeformMode::Lbs,
    });
    let exported = export_glb_bytes(&rig, None).unwrap();
    let reimported = import_glb_bytes(&exported).unwrap();
    assert_eq!(reimported.len(), 2);
    for part in reimported {
        assert_eq!(part.mesh.texcoords, mesh.texcoords);
        assert_eq!(part.mesh.tangents, mesh.tangents);
        assert_eq!(part.mesh.colors, mesh.colors);
    }

    let mut legacy = serde_json::to_value(&mesh).unwrap();
    for key in ["texcoords", "tangents", "colors"] {
        legacy.as_object_mut().unwrap().remove(key);
    }
    let parsed: TriMesh = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(serde_json::to_value(parsed).unwrap(), legacy);
}
