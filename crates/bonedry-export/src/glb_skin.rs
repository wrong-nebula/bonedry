use crate::coords::z_up_to_gltf_transform;
use crate::glb_export::{pack_glb, BinBuilder};
use crate::glb_import::parse_node_local_tf;
use bonedry_core::{Mat3, Quat, RigGraph, SkinBinding, Transform, Vec3};
use serde_json::{json, Value};
use std::ops::Range;

#[derive(Debug, Clone, Copy, Default)]
pub struct SkinAttachOptions {
    /// Keep this many influences per vertex, from 1 through 4. None means 4.
    pub max_influences: Option<usize>,
}

/// Attach a skin to the unskinned meshes referenced by GLB nodes, preserving their primitives
/// and source buffers. Joint indices in the binding refer to entries in `rig.links`.
///
/// Supply one binding row per POSITION element, in mesh index, primitive index, then
/// accessor row order. Shared accessors consume a separate range for each primitive.
/// Mesh instances share binding rows. Meshes used only by existing skins and unreferenced
/// meshes are skipped. A mesh referenced by both skinned and unskinned nodes is ambiguous
/// and returns an error.
///
/// Binding rows carry no geometry, so callers must retain source vertex order. The number
/// of rows is checked against the GLB topology. A rigid binding assigns every vertex to its
/// link. For a skinned binding, equal weights are ordered by ascending joint index.
pub fn attach_skin_to_glb(
    bytes: &[u8],
    rig: &RigGraph,
    binding: &SkinBinding,
    options: SkinAttachOptions,
) -> Result<Vec<u8>, String> {
    let max_influences = options.max_influences.unwrap_or(4);
    if !(1..=4).contains(&max_influences) {
        return Err("max_influences must be in 1..=4".into());
    }

    let (mut gltf, mut bin, extra_chunks) = unpack_glb(bytes)?;
    let nodes = array(&gltf, "nodes")?;
    let meshes = array(&gltf, "meshes")?;
    let (targets, ranges, vertex_count) =
        binding_layout(nodes, meshes, array(&gltf, "accessors")?)?;
    let (joints, weights) =
        pack_influences(binding, vertex_count, rig.links.len(), max_influences)?;

    let world = node_world_transforms(nodes)?;
    let (joint_nodes, skeleton, inverse_joints) = build_skeleton(rig, nodes.len())?;
    let joint_indices: Vec<_> = (nodes.len()..nodes.len() + rig.links.len()).collect();

    for (mesh, primitive, rows) in ranges {
        let attributes = &mut gltf["meshes"][mesh]["primitives"][primitive]["attributes"];
        attributes["JOINTS_0"] = json!(bin.push_vec4_u16(&joints[rows.clone()], Some(34962)));
        attributes["WEIGHTS_0"] = json!(bin.push_float_vectors(&weights[rows], Some(34962)));
    }

    let mut scene_roots = vec![false; world.len()];
    let mut skins = array(&gltf, "skins")?.to_vec();
    let mut skins_by_transform = Vec::new();
    for node_index in targets {
        let (mesh_world, root) = world[node_index];
        scene_roots[root] = true;
        let skin =
            if let Some((_, skin)) = skins_by_transform.iter().find(|(tf, _)| *tf == mesh_world) {
                *skin
            } else {
                let matrices = inverse_joints
                    .iter()
                    .map(|joint| joint.compose(mesh_world).to_f32_matrix())
                    .collect::<Result<Vec<_>, _>>()?;
                let skin = skins.len();
                skins.push(json!({
                    "name": format!("{}_skin", rig.name),
                    "skeleton": skeleton,
                    "joints": joint_indices,
                    "inverseBindMatrices": bin.push_mat4_f32(&matrices)
                }));
                skins_by_transform.push((mesh_world, skin));
                skin
            };
        gltf["nodes"][node_index]["skin"] = json!(skin);
    }
    gltf["nodes"].as_array_mut().unwrap().extend(joint_nodes);
    if let Some(scenes) = gltf["scenes"].as_array_mut() {
        for scene in scenes {
            if let Some(roots) = scene["nodes"].as_array_mut() {
                if roots.iter().any(|root| {
                    root.as_u64()
                        .and_then(|index| scene_roots.get(index as usize))
                        == Some(&true)
                }) {
                    roots.push(json!(skeleton));
                }
            }
        }
    }

    gltf["skins"] = json!(skins);
    gltf["buffers"][0]["byteLength"] = json!(bin.data.len());
    gltf["bufferViews"] = json!(bin.buffer_views);
    gltf["accessors"] = json!(bin.accessors);
    pack_glb(&gltf, &bin.data, &extra_chunks)
}

fn array<'a>(value: &'a Value, key: &str) -> Result<&'a [Value], String> {
    match value.get(key) {
        Some(value) => value
            .as_array()
            .map(Vec::as_slice)
            .ok_or_else(|| format!("invalid GLB {key} array")),
        None => Ok(&[]),
    }
}

type GlbChunks<'a> = (Value, BinBuilder, Vec<(u32, &'a [u8])>);

fn unpack_glb(bytes: &[u8]) -> Result<GlbChunks<'_>, String> {
    const JSON: u32 = 0x4E4F_534A;
    const BIN: u32 = 0x004E_4942;
    fn read_word(word: &[u8]) -> u32 {
        u32::from_le_bytes(word.try_into().unwrap())
    }
    if bytes.len() < 12
        || &bytes[..4] != b"glTF"
        || read_word(&bytes[4..8]) != 2
        || read_word(&bytes[8..12]) as usize != bytes.len()
    {
        return Err("invalid glTF 2.0 GLB header".into());
    }
    fn next_chunk(payload: &[u8]) -> Result<(u32, &[u8], &[u8]), &'static str> {
        let header = payload.get(..8).ok_or("truncated GLB chunk header")?;
        let len = read_word(&header[..4]) as usize;
        let kind = read_word(&header[4..]);
        if len % 4 != 0 || len > payload.len() - 8 {
            return Err("invalid GLB chunk length");
        }
        let (chunk, rest) = payload[8..].split_at(len);
        Ok((kind, chunk, rest))
    }
    let (kind, json_bytes, mut payload) = next_chunk(&bytes[12..])?;
    if kind != JSON {
        return Err("GLB must start with a JSON chunk".into());
    }
    let mut gltf: Value =
        serde_json::from_slice(json_bytes).map_err(|err| format!("invalid GLB JSON: {err}"))?;
    if gltf["asset"]["version"].as_str() != Some("2.0") {
        return Err("GLB asset must use glTF 2.0".into());
    }
    let mut data = None;
    let mut extra_chunks = Vec::new();
    while !payload.is_empty() {
        let (kind, chunk, rest) = next_chunk(payload)?;
        match kind {
            BIN if data.is_none() && extra_chunks.is_empty() => data = Some(chunk),
            BIN | JSON => return Err("unexpected JSON or BIN chunk in GLB".into()),
            _ => extra_chunks.push((kind, chunk)),
        }
        payload = rest;
    }

    let buffers = array(&gltf, "buffers")?;
    let data = data.unwrap_or_default();
    if let Some(buffer) = buffers.first() {
        let length = buffer["byteLength"]
            .as_u64()
            .ok_or("missing GLB buffer byteLength")?;
        if buffer.get("uri").is_some()
            || length > data.len() as u64
            || data.len() as u64 - length > 3
        {
            return Err("GLB buffer 0 must reference the embedded BIN chunk".into());
        }
    } else if data.is_empty() {
        gltf["buffers"] = json!([{"byteLength": 0}]);
    } else {
        return Err("GLB BIN chunk has no buffer declaration".into());
    }
    let bin = BinBuilder {
        data: data.to_vec(),
        buffer_views: array(&gltf, "bufferViews")?.to_vec(),
        accessors: array(&gltf, "accessors")?.to_vec(),
    };
    Ok((gltf, bin, extra_chunks))
}

type PrimitiveRows = (usize, usize, Range<usize>);
type BindingLayout = (Vec<usize>, Vec<PrimitiveRows>, usize);

fn binding_layout(
    nodes: &[Value],
    meshes: &[Value],
    accessors: &[Value],
) -> Result<BindingLayout, String> {
    let mut targets = Vec::new();
    let mut unskinned = vec![false; meshes.len()];
    let mut skinned = vec![false; meshes.len()];
    for (index, node) in nodes.iter().enumerate() {
        if let Some(mesh) = node.get("mesh") {
            let mesh = mesh
                .as_u64()
                .filter(|&mesh| mesh < meshes.len() as u64)
                .ok_or_else(|| format!("node {index} references a missing mesh"))?
                as usize;
            if node.get("skin").is_some() {
                skinned[mesh] = true;
            } else {
                unskinned[mesh] = true;
                targets.push(index);
            }
        }
    }
    if targets.is_empty() {
        return Err("GLB contains no unskinned mesh nodes".into());
    }

    let mut total = 0usize;
    let mut ranges = Vec::new();
    for (mesh, value) in meshes.iter().enumerate().filter(|(i, _)| unskinned[*i]) {
        if skinned[mesh] {
            return Err(format!(
                "mesh {mesh} is shared by skinned and unskinned nodes"
            ));
        }
        let primitives = array(value, "primitives")?;
        if primitives.is_empty() {
            return Err(format!("mesh {mesh} has no primitives"));
        }
        for (primitive, value) in primitives.iter().enumerate() {
            let attributes = value["attributes"]
                .as_object()
                .ok_or_else(|| format!("mesh {mesh} primitive {primitive} missing attributes"))?;
            let count = |semantic: &str| {
                attributes
                    .get(semantic)
                    .and_then(Value::as_u64)
                    .and_then(|index| accessors.get(index as usize))
                    .and_then(|accessor| accessor["count"].as_u64())
                    .and_then(|count| usize::try_from(count).ok())
            };
            let vertices = count("POSITION")
                .filter(|&count| count > 0)
                .ok_or_else(|| {
                    format!(
                        "mesh {mesh} primitive {primitive} missing a nonempty POSITION accessor"
                    )
                })?;
            for semantic in attributes.keys() {
                if semantic.starts_with("JOINTS_") || semantic.starts_with("WEIGHTS_") {
                    return Err(format!(
                        "mesh {mesh} primitive {primitive} already has skin attributes"
                    ));
                }
                if count(semantic) != Some(vertices) {
                    return Err(format!("mesh {mesh} primitive {primitive} {semantic} vertex count differs from POSITION"));
                }
            }
            let end = total
                .checked_add(vertices)
                .ok_or("GLB vertex count overflow")?;
            ranges.push((mesh, primitive, total..end));
            total = end;
        }
    }
    Ok((targets, ranges, total))
}

type PackedInfluences = (Vec<[u16; 4]>, Vec<[f32; 4]>);

fn pack_influences(
    binding: &SkinBinding,
    vertex_count: usize,
    joint_count: usize,
    limit: usize,
) -> Result<PackedInfluences, String> {
    if joint_count == 0 || joint_count > usize::from(u16::MAX) + 1 {
        return Err("skin requires between 1 and 65536 rig links".into());
    }
    match binding {
        SkinBinding::Rigid { link_id } => {
            if link_id.0 >= joint_count {
                return Err("rigid binding references a missing rig link".into());
            }
            Ok((
                vec![[link_id.0 as u16, 0, 0, 0]; vertex_count],
                vec![[1., 0., 0., 0.]; vertex_count],
            ))
        }
        SkinBinding::Skinned {
            joints, weights, ..
        } => {
            if joints.len() != vertex_count || weights.len() != vertex_count {
                return Err(format!(
                    "skin binding vertex count mismatch: GLB has {vertex_count} vertices, binding has {} joint rows and {} weight rows",
                    joints.len(), weights.len()
                ));
            }
            let mut packed_joints = Vec::with_capacity(vertex_count);
            let mut packed_weights = Vec::with_capacity(vertex_count);
            for (vertex, (joints, weights)) in joints.iter().zip(weights).enumerate() {
                let mut row = [(0, 0.0f32); 4];
                for (i, (&joint, &weight)) in joints.iter().zip(weights).enumerate() {
                    if !weight.is_finite() || weight < 0.0 {
                        return Err(format!("vertex {vertex} has an invalid skin weight"));
                    }
                    if weight > 0.0 {
                        if usize::from(joint) >= joint_count {
                            return Err(format!(
                                "vertex {vertex} references missing joint {joint}"
                            ));
                        }
                        if row[..i].iter().any(|&(j, w)| j == joint && w > 0.0) {
                            return Err(format!("vertex {vertex} has duplicate joint {joint}"));
                        }
                        row[i] = (joint, weight);
                    }
                }
                row.sort_unstable_by(|(ja, wa), (jb, wb)| {
                    wb.total_cmp(wa).then_with(|| ja.cmp(jb))
                });
                let sum: f64 = row[..limit].iter().map(|&(_, w)| f64::from(w)).sum();
                if sum == 0.0 {
                    return Err(format!("vertex {vertex} has no positive skin weights"));
                }
                let mut joints = [0; 4];
                let mut weights = [0.0; 4];
                for (i, &(joint, weight)) in row[..limit].iter().enumerate() {
                    weights[i] = (f64::from(weight) / sum) as f32;
                    if weights[i] > 0.0 {
                        joints[i] = joint;
                    }
                }
                packed_joints.push(joints);
                packed_weights.push(weights);
            }
            Ok((packed_joints, packed_weights))
        }
    }
}

// Keep the full affine matrix through world and inverse-bind calculations. A
// non-uniform scale composed with a rotation can produce shear.
#[derive(Clone, Copy, PartialEq)]
struct Affine {
    basis: Mat3,
    position: Vec3,
}

impl Affine {
    fn from_trs(tf: Transform) -> Self {
        Self {
            basis: tf.rot.to_mat3().mul_mat3(&Mat3::from_diagonal(tf.scale)),
            position: tf.pos,
        }
    }

    fn from_node(node: &Value) -> Result<Self, String> {
        let Some(matrix) = node.get("matrix") else {
            return Ok(Self::from_trs(parse_node_local_tf(node)));
        };
        let [x, y, z, _, u, v, w, _, a, b, c, _, px, py, pz, _] = matrix
            .as_array()
            .map(Vec::as_slice)
            .ok_or("invalid GLB node matrix")?
        else {
            return Err("invalid GLB node matrix length".into());
        };
        let vec3 = |x: &Value, y: &Value, z: &Value| -> Result<Vec3, String> {
            let number = |value: &Value| value.as_f64().ok_or("invalid GLB node matrix component");
            Ok(Vec3::new(number(x)?, number(y)?, number(z)?))
        };
        Ok(Self {
            basis: Mat3::from_cols(vec3(x, y, z)?, vec3(u, v, w)?, vec3(a, b, c)?),
            position: vec3(px, py, pz)?,
        })
    }

    fn compose(self, child: Self) -> Self {
        Self {
            basis: self.basis.mul_mat3(&child.basis),
            position: self.position + self.basis.mul_vec3(child.position),
        }
    }

    fn inverse(self) -> Result<Self, String> {
        let [x, y, z] = self.basis.cols;
        let det = self.basis.det();
        if !det.is_finite() || det == 0.0 {
            return Err("rig contains a singular joint rest transform".into());
        }
        let basis = Mat3::from_rows(y.cross(z) / det, z.cross(x) / det, x.cross(y) / det);
        Ok(Self {
            basis,
            position: basis.mul_vec3(-self.position),
        })
    }

    fn to_trs(self) -> Result<Transform, String> {
        let [x, y, z] = self.basis.cols;
        let scale = Vec3::new(
            x.length().copysign(self.basis.det()),
            y.length(),
            z.length(),
        );
        let rotation = Mat3::from_cols(x / scale.x, y / scale.y, z / scale.z);
        let [x, y, z] = rotation.cols;
        if x.dot(y).abs().max(y.dot(z).abs()).max(x.dot(z).abs()) > 1e-8 {
            return Err("joint rest transform requires shear relative to its parent".into());
        }
        let rot = Quat::from_mat3(&rotation);
        Ok(Transform {
            pos: self.position,
            rot,
            scale,
        })
    }

    fn to_f32_matrix(self) -> Result<[f32; 16], String> {
        let [x, y, z] = self.basis.cols;
        let p = self.position;
        let matrix = [
            x.x as f32, x.y as f32, x.z as f32, 0., y.x as f32, y.y as f32, y.z as f32, 0.,
            z.x as f32, z.y as f32, z.z as f32, 0., p.x as f32, p.y as f32, p.z as f32, 1.,
        ];
        if matrix.iter().any(|v| !v.is_finite()) {
            return Err("inverse bind matrix exceeds the glTF FLOAT range".into());
        }
        Ok(matrix)
    }
}

fn node_world_transforms(nodes: &[Value]) -> Result<Vec<(Affine, usize)>, String> {
    let mut parents = vec![None; nodes.len()];
    let mut children = vec![Vec::new(); nodes.len()];
    for (index, node) in nodes.iter().enumerate() {
        for child in array(node, "children")? {
            let child = child
                .as_u64()
                .filter(|&child| child < nodes.len() as u64)
                .ok_or("invalid GLB child node index")? as usize;
            if parents[child].replace(index).is_some() {
                return Err(format!("GLB node {child} has multiple parents"));
            }
            children[index].push(child);
        }
    }
    let identity = Affine::from_trs(Transform::IDENTITY);
    let mut world = vec![(identity, 0); nodes.len()];
    let mut stack: Vec<_> = parents
        .iter()
        .enumerate()
        .filter_map(|(i, parent)| parent.is_none().then_some((i, identity, i)))
        .collect();
    let mut visited = 0;
    while let Some((index, parent, root)) = stack.pop() {
        let transform = parent.compose(Affine::from_node(&nodes[index])?);
        world[index] = (transform, root);
        visited += 1;
        stack.extend(
            children[index]
                .iter()
                .map(|&child| (child, transform, root)),
        );
    }
    if visited != nodes.len() {
        return Err("GLB node hierarchy contains a cycle".into());
    }
    Ok(world)
}

fn build_skeleton(
    rig: &RigGraph,
    first_node: usize,
) -> Result<(Vec<Value>, usize, Vec<Affine>), String> {
    let mut parents = vec![None; rig.links.len()];
    let mut children = vec![Vec::new(); rig.links.len()];
    for joint in rig.joints.iter().filter(|joint| !joint.is_loop_closure) {
        let (parent, child) = (joint.parent.0, joint.child.0);
        if parent >= parents.len() || child >= parents.len() {
            return Err("rig joint references a missing link".into());
        }
        if parents[child].replace(parent).is_some() {
            return Err(format!("rig link {child} has multiple parents"));
        }
        children[parent].push(child);
    }
    let roots: Vec<_> = parents
        .iter()
        .enumerate()
        .filter_map(|(i, parent)| parent.is_none().then_some(i))
        .collect();
    let mut stack = roots.clone();
    let mut visited = 0;
    while let Some(index) = stack.pop() {
        visited += 1;
        stack.extend(children[index].iter().copied());
    }
    if visited != rig.links.len() {
        return Err("rig joint hierarchy contains a cycle".into());
    }

    let world: Vec<_> = rig
        .links
        .iter()
        .map(|link| Affine::from_trs(z_up_to_gltf_transform(&link.rest_world)))
        .collect();
    let inverse = world
        .iter()
        .map(|tf| tf.inverse())
        .collect::<Result<Vec<_>, _>>()?;
    let mut nodes = Vec::new();
    for (index, link) in rig.links.iter().enumerate() {
        let relative = parents[index].map_or(world[index], |p| inverse[p].compose(world[index]));
        let local = relative.to_trs()?;
        if !local.pos.x.is_finite() || !local.pos.y.is_finite() || !local.pos.z.is_finite() {
            return Err("rig joint translation is not finite".into());
        }
        let mut node = json!({
            "name": link.name,
            "translation": local.pos.to_array(),
            "rotation": local.rot.normalize().to_xyzw(),
            "scale": local.scale.to_array()
        });
        if !children[index].is_empty() {
            node["children"] = json!(children[index]
                .iter()
                .map(|i| first_node + i)
                .collect::<Vec<_>>());
        }
        nodes.push(node);
    }
    let skeleton = if let [root] = roots.as_slice() {
        first_node + root
    } else {
        let index = first_node + nodes.len();
        nodes.push(json!({
            "name": rig.name,
            "children": roots.iter().map(|i| first_node + i).collect::<Vec<_>>()
        }));
        index
    };
    Ok((nodes, skeleton, inverse))
}
