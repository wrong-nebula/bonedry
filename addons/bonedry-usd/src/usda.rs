use bonedry_core::{
    Clip, EqualityConstraint, ExportArtifact, ExportContext, ExporterAddon, JointKind, LinkId,
    Quat, RigGraph, Transform, TriMesh, Vec3,
};
use std::collections::HashMap;
use std::fmt::Write;

#[derive(Debug, Clone)]
pub struct UsdExportOptions {
    /// Meters per USD unit (`1.0` for Isaac Lab / Newton / standard USD; `0.01` for Unreal Engine 5 cm).
    pub meters_per_unit: f64,
    /// Multiply linear positions by this factor (`1.0` for meters, `100.0` for cm).
    pub length_scale: f64,
    /// Emit `UsdPhysics` & `mjcPhysics` API schemas on rigid assemblies.
    pub include_physics: bool,
    /// Emit `UsdSkel` `SkelRoot` / `Skeleton` / `SkelAnimation` on skinned rigs.
    pub include_skel: bool,
}

impl Default for UsdExportOptions {
    fn default() -> Self {
        Self {
            meters_per_unit: 1.0,
            length_scale: 1.0,
            include_physics: true,
            include_skel: true,
        }
    }
}

/// Sanitize arbitrary link/joint names into valid USD SdfPath tokens (`[A-Za-z_][A-Za-z0-9_]*`).
pub fn usd_token(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 1);
    for (i, ch) in raw.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "prim".into()
    } else {
        out
    }
}

#[inline]
fn clean0(x: f64) -> f64 {
    if x.abs() < 5e-7 { 0.0 } else { x }
}

fn fmt_vec3(v: Vec3) -> String {
    format!("({:.6}, {:.6}, {:.6})", clean0(v.x), clean0(v.y), clean0(v.z))
}

fn fmt_quatf(q: Quat) -> String {
    let q = q.normalize();
    // USD quatf is (real, i, j, k) = (w, x, y, z)
    format!(
        "({:.6}, {:.6}, {:.6}, {:.6})",
        clean0(q.w),
        clean0(q.x),
        clean0(q.y),
        clean0(q.z)
    )
}

/// Format a Transform as a USD row-vector 4x4 matrix4d (translation in row 3).
fn fmt_matrix4d(tf: &Transform, scale_len: f64) -> String {
    let r = tf.rot.to_mat3();
    let p = tf.pos * scale_len;
    let s = tf.scale;
    // USD uses row-vector convention: p' = p * M, so rotation basis vectors are rows 0..2 and translation is row 3.
    let r0 = Vec3::new(r.get(0, 0), r.get(1, 0), r.get(2, 0)) * s.x;
    let r1 = Vec3::new(r.get(0, 1), r.get(1, 1), r.get(2, 1)) * s.y;
    let r2 = Vec3::new(r.get(0, 2), r.get(1, 2), r.get(2, 2)) * s.z;
    format!(
        "( ({:.6}, {:.6}, {:.6}, 0), ({:.6}, {:.6}, {:.6}, 0), ({:.6}, {:.6}, {:.6}, 0), ({:.6}, {:.6}, {:.6}, 1) )",
        r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z, p.x, p.y, p.z
    )
}

fn write_mesh_prim(
    out: &mut String,
    indent: &str,
    prim_name: &str,
    mesh: &TriMesh,
    scale_len: f64,
    extra_api: Option<&str>,
    extra_body: Option<&str>,
) {
    let _ = writeln!(out, "{indent}def Mesh \"{prim_name}\" (");
    if let Some(api) = extra_api {
        let _ = writeln!(out, "{indent}    prepend apiSchemas = [{api}]");
    }
    let _ = writeln!(out, "{indent}) {{");
    let counts: Vec<&str> = vec!["3"; mesh.indices.len()];
    let _ = writeln!(
        out,
        "{indent}    int[] faceVertexCounts = [{}]",
        counts.join(", ")
    );
    let idx_strs: Vec<String> = mesh
        .indices
        .iter()
        .map(|t| format!("{}, {}, {}", t[0], t[1], t[2]))
        .collect();
    let _ = writeln!(
        out,
        "{indent}    int[] faceVertexIndices = [{}]",
        idx_strs.join(", ")
    );
    let pts: Vec<String> = mesh
        .positions
        .iter()
        .map(|&p| fmt_vec3(p * scale_len))
        .collect();
    let _ = writeln!(out, "{indent}    point3f[] points = [{}]", pts.join(", "));
    let c = mesh.material.base_color;
    let _ = writeln!(
        out,
        "{indent}    color3f[] primvars:displayColor = [({:.3}, {:.3}, {:.3})]",
        c[0], c[1], c[2]
    );
    if let Some(body) = extra_body {
        out.push_str(body);
    }
    let _ = writeln!(out, "{indent}}}");
}

/// Build hierarchical USD joint token paths (e.g., `"pelvis"`, `"pelvis/spine"`, `"pelvis/spine/chest"`)
/// in topological parent-before-child order required by `UsdSkel`.
fn build_skel_paths(rig: &RigGraph, joint_links: &[LinkId]) -> (Vec<String>, Vec<Option<LinkId>>) {
    let mut parent_map: HashMap<LinkId, LinkId> = HashMap::new();
    let (tree_joints, _) = rig.partition_spanning_tree();
    for jid in tree_joints {
        let j = &rig.joints[jid.0];
        parent_map.insert(j.child, j.parent);
    }

    let mut paths = Vec::with_capacity(joint_links.len());
    let mut parents = Vec::with_capacity(joint_links.len());

    for &lid in joint_links {
        let mut chain = Vec::new();
        let mut cur = lid;
        let mut guard = 0;
        loop {
            chain.push(usd_token(&rig.links[cur.0].name));
            if let Some(&p) = parent_map.get(&cur) {
                cur = p;
                guard += 1;
                if guard > rig.links.len() {
                    break;
                }
            } else {
                break;
            }
        }
        chain.reverse();
        paths.push(chain.join("/"));
        parents.push(parent_map.get(&lid).copied());
    }
    (paths, parents)
}

/// Emit a complete OpenUSD `.usda` file containing `UsdPhysics` + `mjcPhysics` for rigid mechanisms
/// and `UsdSkel` (`SkelRoot`, `Skeleton`, `SkelAnimation`, `SkelBindingAPI`) for organic skinned rigs.
pub fn emit_usda(rig: &RigGraph, clip: Option<&Clip>, opts: &UsdExportOptions) -> String {
    let mut out = String::with_capacity(8192);
    let root_tok = usd_token(&rig.name);
    let fps = clip.map(|c| c.fps).unwrap_or(60.0);
    let end_frame = clip.map(|c| c.num_frames().saturating_sub(1)).unwrap_or(0);
    let sc = opts.length_scale;

    let _ = writeln!(out, "#usda 1.0");
    let _ = writeln!(out, "(");
    let _ = writeln!(out, "    defaultPrim = \"{root_tok}\"");
    let _ = writeln!(out, "    doc = \"Generated by BoneDry 0.1.0 (OpenUSD UsdPhysics + mjcPhysics + UsdSkel)\"");
    let _ = writeln!(out, "    metersPerUnit = {:.6}", opts.meters_per_unit);
    let _ = writeln!(out, "    upAxis = \"Z\"");
    let _ = writeln!(out, "    startTimeCode = 0");
    let _ = writeln!(out, "    endTimeCode = {end_frame}");
    let _ = writeln!(out, "    timeCodesPerSecond = {:.3}", fps);
    let _ = writeln!(out, ")\n");

    let has_skel = opts.include_skel && !rig.skinned_meshes.is_empty();
    let root_type = if has_skel { "SkelRoot" } else { "Xform" };

    let _ = writeln!(out, "def {root_type} \"{root_tok}\" {{");

    // -------------------------------------------------------------------------
    // A. UsdSkel Section (Organic Skinned Characters)
    // -------------------------------------------------------------------------
    if has_skel {
        for (si, sm) in rig.skinned_meshes.iter().enumerate() {
            let skel_name = format!("Skeleton_{si}");
            let anim_name = format!("Anim_{si}");
            let (joint_paths, joint_parents) = build_skel_paths(rig, &sm.joint_links);

            let _ = writeln!(out, "    def Skeleton \"{skel_name}\" {{");
            let j_tokens: Vec<String> = joint_paths.iter().map(|p| format!("\"{p}\"")).collect();
            let _ = writeln!(out, "        uniform token[] joints = [{}]", j_tokens.join(", "));

            // bindTransforms (world space in SkelRoot) & restTransforms (parent-local)
            let mut bind_mats = Vec::with_capacity(sm.joint_links.len());
            let mut rest_mats = Vec::with_capacity(sm.joint_links.len());
            for (ji, &lid) in sm.joint_links.iter().enumerate() {
                let w_tf = rig.links[lid.0].rest_world;
                bind_mats.push(fmt_matrix4d(&w_tf, sc));
                let local_tf = if let Some(pid) = joint_parents[ji] {
                    rig.links[pid.0].rest_world.inverse_rigid().compose(&w_tf)
                } else {
                    w_tf
                };
                rest_mats.push(fmt_matrix4d(&local_tf, sc));
            }
            let _ = writeln!(
                out,
                "        uniform matrix4d[] bindTransforms = [\n            {}\n        ]",
                bind_mats.join(",\n            ")
            );
            let _ = writeln!(
                out,
                "        uniform matrix4d[] restTransforms = [\n            {}\n        ]",
                rest_mats.join(",\n            ")
            );

            // Optional SkelAnimation
            if let Some(c) = clip {
                let _ = writeln!(out, "        rel skel:animationSource = </{root_tok}/{skel_name}/{anim_name}>");
                let _ = writeln!(out, "        def SkelAnimation \"{anim_name}\" {{");
                let _ = writeln!(out, "            uniform token[] joints = [{}]", j_tokens.join(", "));

                let n_frames = c.num_frames();
                let mut t_samples = Vec::with_capacity(n_frames);
                let mut r_samples = Vec::with_capacity(n_frames);
                let mut s_samples = Vec::with_capacity(n_frames);

                for fi in 0..n_frames {
                    let t = c.times[fi];
                    let world_poses = c.sample_all_links(rig, t);
                    let mut frame_t = Vec::with_capacity(sm.joint_links.len());
                    let mut frame_r = Vec::with_capacity(sm.joint_links.len());
                    let mut frame_s = Vec::with_capacity(sm.joint_links.len());

                    for (ji, &lid) in sm.joint_links.iter().enumerate() {
                        let w_tf = world_poses[lid.0];
                        let loc = if let Some(pid) = joint_parents[ji] {
                            world_poses[pid.0].inverse_rigid().compose(&w_tf)
                        } else {
                            w_tf
                        };
                        frame_t.push(fmt_vec3(loc.pos * sc));
                        frame_r.push(fmt_quatf(loc.rot));
                        frame_s.push(fmt_vec3(loc.scale));
                    }
                    t_samples.push(format!("                {fi}: [{}],", frame_t.join(", ")));
                    r_samples.push(format!("                {fi}: [{}],", frame_r.join(", ")));
                    s_samples.push(format!("                {fi}: [{}],", frame_s.join(", ")));
                }
                let _ = writeln!(out, "            float3[] translations.timeSamples = {{\n{}\n            }}", t_samples.join("\n"));
                let _ = writeln!(out, "            quatf[] rotations.timeSamples = {{\n{}\n            }}", r_samples.join("\n"));
                let _ = writeln!(out, "            half3[] scales.timeSamples = {{\n{}\n            }}", s_samples.join("\n"));
                let _ = writeln!(out, "        }}");
            }
            let _ = writeln!(out, "    }}");

            // Skinned Mesh with SkelBindingAPI
            let mut extra = String::new();
            let _ = writeln!(extra, "        rel skel:skeleton = </{root_tok}/{skel_name}>");
            let j_flat: Vec<String> = sm
                .joints
                .iter()
                .map(|j| format!("{}, {}, {}, {}", j[0], j[1], j[2], j[3]))
                .collect();
            let w_flat: Vec<String> = sm
                .weights
                .iter()
                .map(|w| format!("{:.5}, {:.5}, {:.5}, {:.5}", w[0], w[1], w[2], w[3]))
                .collect();
            let _ = writeln!(
                extra,
                "        int[] primvars:skel:jointIndices = [{}] (\n            elementSize = 4\n            interpolation = \"vertex\"\n        )",
                j_flat.join(", ")
            );
            let _ = writeln!(
                extra,
                "        float[] primvars:skel:jointWeights = [{}] (\n            elementSize = 4\n            interpolation = \"vertex\"\n        )",
                w_flat.join(", ")
            );
            let _ = writeln!(
                extra,
                "        matrix4d primvars:skel:geomBindTransform = {}",
                fmt_matrix4d(&sm.rest_world, sc)
            );
            let sm_tok = usd_token(&sm.name);
            write_mesh_prim(
                &mut out,
                "    ",
                &sm_tok,
                &sm.mesh,
                sc,
                Some("\"SkelBindingAPI\""),
                Some(&extra),
            );
        }
    }

    // -------------------------------------------------------------------------
    // B. UsdPhysics + mjcPhysics Section (Rigid Mechanical & Robotics)
    // -------------------------------------------------------------------------
    if opts.include_physics && rig.skinned_meshes.is_empty() {
        let _ = writeln!(out, "    def PhysicsScene \"PhysicsScene\" {{");
        let _ = writeln!(out, "        vector3f physics:gravityDirection = (0, 0, -1)");
        let _ = writeln!(out, "        float physics:gravityMagnitude = 9.81");
        let _ = writeln!(out, "    }}");

        // Rigid links
        for link in &rig.links {
            let ltok = usd_token(&link.name);
            let mp = &link.inertial;
            let _ = writeln!(out, "    def Xform \"{ltok}\" (");
            let _ = writeln!(
                out,
                "        prepend apiSchemas = [\"PhysicsRigidBodyAPI\", \"PhysicsMassAPI\"]"
            );
            let _ = writeln!(out, "    ) {{");
            let _ = writeln!(out, "        bool physics:kinematicEnabled = {}", link.is_static);
            let _ = writeln!(out, "        float physics:mass = {:.6}", mp.mass.max(1e-6));
            let _ = writeln!(
                out,
                "        point3f physics:centerOfMass = {}",
                fmt_vec3(mp.com_local * sc)
            );
            let sc2 = sc * sc;
            let _ = writeln!(
                out,
                "        float3 physics:diagonalInertia = {}",
                fmt_vec3(mp.diag_inertia * sc2)
            );
            let _ = writeln!(
                out,
                "        quatf physics:principalAxes = {}",
                fmt_quatf(mp.principal_quat)
            );

            // Rest or time-sampled transform
            let _ = writeln!(
                out,
                "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]"
            );
            if let Some(c) = clip {
                if let Some(tr) = c.link_tracks.iter().find(|t| t.link_id == link.id) {
                    let mut t_s = Vec::with_capacity(tr.positions.len());
                    let mut r_s = Vec::with_capacity(tr.rotations.len());
                    for (fi, (&p, &q)) in tr.positions.iter().zip(tr.rotations.iter()).enumerate() {
                        t_s.push(format!("            {fi}: {},", fmt_vec3(p * sc)));
                        r_s.push(format!("            {fi}: {},", fmt_quatf(q)));
                    }
                    let _ = writeln!(out, "        double3 xformOp:translate.timeSamples = {{\n{}\n        }}", t_s.join("\n"));
                    let _ = writeln!(out, "        quatf xformOp:orient.timeSamples = {{\n{}\n        }}", r_s.join("\n"));
                } else {
                    let _ = writeln!(out, "        double3 xformOp:translate = {}", fmt_vec3(link.rest_world.pos * sc));
                    let _ = writeln!(out, "        quatf xformOp:orient = {}", fmt_quatf(link.rest_world.rot));
                }
            } else {
                let _ = writeln!(out, "        double3 xformOp:translate = {}", fmt_vec3(link.rest_world.pos * sc));
                let _ = writeln!(out, "        quatf xformOp:orient = {}", fmt_quatf(link.rest_world.rot));
            }

            if let Some(ref mesh) = link.mesh {
                if link.collision_hulls.is_empty() {
                    write_mesh_prim(
                        &mut out,
                        "        ",
                        &format!("mesh_{ltok}"),
                        mesh,
                        sc,
                        Some("\"PhysicsCollisionAPI\""),
                        None,
                    );
                } else {
                    // Pure visual mesh + explicit Hullyeah UCX_* convex hull collision prims
                    write_mesh_prim(
                        &mut out,
                        "        ",
                        &format!("mesh_{ltok}"),
                        mesh,
                        sc,
                        None,
                        None,
                    );
                    for (hi, hull) in link.collision_hulls.iter().enumerate() {
                        let extra = "            uniform token physics:approximation = \"convexHull\"\n            uniform token purpose = \"guide\"\n";
                        write_mesh_prim(
                            &mut out,
                            "        ",
                            &format!("UCX_{ltok}_{hi:02}"),
                            hull,
                            sc,
                            Some("\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\""),
                            Some(extra),
                        );
                    }
                }
            }
            let _ = writeln!(out, "    }}");
        }

        // Joints (including closed-loop joints — natively supported by UsdPhysics!)
        let _ = writeln!(out, "    def Scope \"Joints\" {{");
        for j in &rig.joints {
            let jtok = usd_token(&j.name);
            let p_tok = usd_token(&rig.links[j.parent.0].name);
            let c_tok = usd_token(&rig.links[j.child.0].name);

            let (usd_jtype, axis_tok, limits) = match j.kind {
                JointKind::Fixed => ("PhysicsFixedJoint", None, None),
                JointKind::Hinge { axis, range } => {
                    let ax = dominant_axis_token(axis);
                    (
                        "PhysicsRevoluteJoint",
                        Some(ax),
                        range.map(|(lo, hi)| (lo.to_degrees(), hi.to_degrees())),
                    )
                }
                JointKind::Slider { axis, range } => {
                    let ax = dominant_axis_token(axis);
                    (
                        "PhysicsPrismaticJoint",
                        Some(ax),
                        range.map(|(lo, hi)| (lo * sc, hi * sc)),
                    )
                }
                JointKind::Ball { swing_limit, .. } => (
                    "PhysicsSphericalJoint",
                    Some("Z"),
                    swing_limit.map(|s| (-s.to_degrees(), s.to_degrees())),
                ),
            };

            let _ = writeln!(out, "        def {usd_jtype} \"{jtok}\" {{");
            let _ = writeln!(out, "            rel physics:body0 = </{root_tok}/{p_tok}>");
            let _ = writeln!(out, "            rel physics:body1 = </{root_tok}/{c_tok}>");
            let _ = writeln!(
                out,
                "            point3f physics:localPos0 = {}",
                fmt_vec3(j.anchor_parent * sc)
            );
            let _ = writeln!(
                out,
                "            point3f physics:localPos1 = {}",
                fmt_vec3(j.anchor_child * sc)
            );
            if let Some(ax) = axis_tok {
                let _ = writeln!(out, "            uniform token physics:axis = \"{ax}\"");
            }
            if let Some((lo, hi)) = limits {
                let _ = writeln!(out, "            float physics:lowerLimit = {:.6}", lo);
                let _ = writeln!(out, "            float physics:upperLimit = {:.6}", hi);
            }
            let _ = writeln!(out, "            custom float mjc:damping = {:.4}", j.damping);
            if j.armature > 0.0 {
                let _ = writeln!(out, "            custom float mjc:armature = {:.6}", j.armature);
            }
            if j.is_loop_closure {
                let _ = writeln!(out, "            custom bool bonedry:isLoopClosure = true");
            }
            let _ = writeln!(out, "        }}");
        }

        // Equality constraints & mjcPhysics gear ratios / closed-loop connects
        for eq in &rig.equalities {
            match eq {
                EqualityConstraint::Connect { name, link_a, anchor_a, link_b, anchor_b, .. } => {
                    let etok = usd_token(name);
                    let atok = usd_token(&rig.links[link_a.0].name);
                    let btok = usd_token(&rig.links[link_b.0].name);
                    let _ = writeln!(out, "        def PhysicsSphericalJoint \"eq_{etok}\" {{");
                    let _ = writeln!(out, "            rel physics:body0 = </{root_tok}/{atok}>");
                    let _ = writeln!(out, "            rel physics:body1 = </{root_tok}/{btok}>");
                    let _ = writeln!(out, "            point3f physics:localPos0 = {}", fmt_vec3(*anchor_a * sc));
                    let _ = writeln!(out, "            point3f physics:localPos1 = {}", fmt_vec3(*anchor_b * sc));
                    let _ = writeln!(out, "            custom bool bonedry:isLoopClosure = true");
                    let _ = writeln!(out, "        }}");
                }
                EqualityConstraint::Weld { name, link_a, anchor_a, link_b, anchor_b, .. } => {
                    let etok = usd_token(name);
                    let atok = usd_token(&rig.links[link_a.0].name);
                    let btok = usd_token(&rig.links[link_b.0].name);
                    let _ = writeln!(out, "        def PhysicsFixedJoint \"eq_{etok}\" {{");
                    let _ = writeln!(out, "            rel physics:body0 = </{root_tok}/{atok}>");
                    let _ = writeln!(out, "            rel physics:body1 = </{root_tok}/{btok}>");
                    let _ = writeln!(out, "            point3f physics:localPos0 = {}", fmt_vec3(*anchor_a * sc));
                    let _ = writeln!(out, "            point3f physics:localPos1 = {}", fmt_vec3(*anchor_b * sc));
                    let _ = writeln!(out, "        }}");
                }
                EqualityConstraint::GearCouple {
                    name,
                    master_joint,
                    slave_joint,
                    ratio,
                    phase_offset,
                    ..
                } => {
                    let etok = usd_token(name);
                    let mtok = usd_token(&rig.joints[master_joint.0].name);
                    let stok = usd_token(&rig.joints[slave_joint.0].name);
                    let _ = writeln!(out, "        def \"mjc_gear_{etok}\" {{");
                    let _ = writeln!(out, "            rel mjc:masterJoint = </{root_tok}/Joints/{mtok}>");
                    let _ = writeln!(out, "            rel mjc:slaveJoint = </{root_tok}/Joints/{stok}>");
                    let _ = writeln!(out, "            custom float mjc:gearRatio = {:.6}", ratio);
                    let _ = writeln!(out, "            custom float mjc:phaseOffset = {:.6}", phase_offset);
                    let _ = writeln!(out, "        }}");
                }
            }
        }

        // Spatial tendons (mjcPhysics)
        for td in &rig.tendons {
            let ttok = usd_token(&td.name);
            let via_bodies: Vec<String> = td
                .via_sites
                .iter()
                .map(|(lid, _)| format!("</{root_tok}/{}>", usd_token(&rig.links[lid.0].name)))
                .collect();
            let _ = writeln!(out, "        def \"mjc_tendon_{ttok}\" {{");
            let _ = writeln!(out, "            rel mjc:tendon:viaBodies = [{}]", via_bodies.join(", "));
            let _ = writeln!(out, "            custom float mjc:stiffness = {:.4}", td.stiffness);
            let _ = writeln!(out, "            custom float mjc:damping = {:.4}", td.damping);
            let _ = writeln!(out, "        }}");
        }
        let _ = writeln!(out, "    }}");
    }

    // Export 3D XPBD cloth garments as double-sided UsdGeomMesh with time-sampled points
    for cloth in &rig.cloths {
        let cname = usd_token(&cloth.name);
        let counts: Vec<&str> = cloth.triangles.iter().map(|_| "3").collect();
        let indices: Vec<String> = cloth
            .triangles
            .iter()
            .flat_map(|t| [t[0].to_string(), t[1].to_string(), t[2].to_string()])
            .collect();
        let _ = writeln!(out, "    def Mesh \"cloth_{cname}\" {{");
        let _ = writeln!(out, "        uniform bool doubleSided = 1");
        let _ = writeln!(out, "        int[] faceVertexCounts = [{}]", counts.join(", "));
        let _ = writeln!(out, "        int[] faceVertexIndices = [{}]", indices.join(", "));
        let _ = writeln!(
            out,
            "        color3f[] primvars:displayColor = [({:.4}, {:.4}, {:.4})]",
            cloth.color[0], cloth.color[1], cloth.color[2]
        );
        if let Some(track) = clip.and_then(|c| {
            c.cloth_tracks
                .iter()
                .find(|ct| ct.garment_name == cloth.name)
        }) {
            let mut samples = Vec::with_capacity(track.frames.len());
            for (fi, frame) in track.frames.iter().enumerate() {
                let pts: Vec<String> = frame.iter().map(|&p| fmt_vec3(p * sc)).collect();
                samples.push(format!("            {fi}: [{}],", pts.join(", ")));
            }
            let _ = writeln!(
                out,
                "        point3f[] points.timeSamples = {{\n{}\n        }}",
                samples.join("\n")
            );
        } else {
            let pts: Vec<String> = cloth
                .rest_positions
                .iter()
                .map(|&p| fmt_vec3(p * sc))
                .collect();
            let _ = writeln!(out, "        point3f[] points = [{}]", pts.join(", "));
        }
        let _ = writeln!(out, "    }}");
    }

    let _ = writeln!(out, "}}");
    out
}

fn dominant_axis_token(axis: Vec3) -> &'static str {
    let a = axis.abs();
    if a.x >= a.y && a.x >= a.z {
        "X"
    } else if a.y >= a.z {
        "Y"
    } else {
        "Z"
    }
}

pub struct UsdaExporter;

impl ExporterAddon for UsdaExporter {
    fn id(&self) -> &str {
        "usd.usda"
    }

    fn extensions(&self) -> &[&str] {
        &[".usda", ".usd"]
    }

    fn export(&self, ctx: &ExportContext<'_>) -> Result<Vec<ExportArtifact>, String> {
        let usda = emit_usda(ctx.rig, ctx.clip, &UsdExportOptions::default());
        Ok(vec![ExportArtifact {
            path: ctx.requested_path.clone(),
            bytes: usda.into_bytes(),
            mime: "text/plain".into(),
        }])
    }
}
