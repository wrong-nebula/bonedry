//! 3D Interactive World Props & Articulated Ropes (`rope_3d`, `prop_chest`, `prop_door`).

use crate::rigid::{bind_rigid_assembly, PartInput};
use bonedry_core::{
    Axis, EqualityConstraint, JointKind, Quat, RigGraph, Socket3D, Transform, TriMesh, Vec3,
};
use std::sync::Arc;

fn color_mesh(mut m: TriMesh, rgb: [f32; 3]) -> Arc<TriMesh> {
    m.material.base_color = [rgb[0], rgb[1], rgb[2], 1.0];
    Arc::new(m)
}

/// Build an articulated N-segment 3D rope/chain/bridge from `from` to `to` (pinning `to` when `pin_end` is true).
pub fn build_rope_3d(
    name: impl Into<String>,
    from: Vec3,
    to: Vec3,
    segments: usize,
    radius: f64,
    pin_end: bool,
) -> Result<RigGraph, String> {
    let segs = segments.clamp(2, 24);
    let r = radius.clamp(0.008, 0.12);
    let span = to - from;
    let total_len = span.length().max(0.2);
    let seg_len = total_len / (segs as f64);
    let dir = if span.length_sq() > 1e-12 { span / total_len } else { Vec3::X };
    let rot = Quat::from_rotation_arc(Vec3::Z, dir);

    let mut parts = Vec::with_capacity(segs + 2);
    let a_box = r * 3.0;
    parts.push(PartInput {
        name: "anchor_a".into(),
        mesh: color_mesh(TriMesh::make_box("anchor_a", a_box, a_box, a_box), [0.30, 0.34, 0.40]),
        rest_world: Transform::from_pos(from),
        tags: vec!["anchor".into()],
    });
    for i in 0..segs {
        let mid = from + dir * ((i as f64 + 0.5) * seg_len);
        let col = if i % 2 == 0 { [0.76, 0.58, 0.32] } else { [0.64, 0.46, 0.24] };
        let body_len = (seg_len * 0.85 - 2.0 * r).max(0.02);
        parts.push(PartInput {
            name: format!("seg_{i}"),
            mesh: color_mesh(
                TriMesh::make_capsule(format!("seg_{i}"), r, body_len, 10, 4, Axis::Z),
                col,
            ),
            rest_world: Transform::from_pos_rot(mid, rot),
            tags: vec!["rope".into()],
        });
    }
    if pin_end {
        parts.push(PartInput {
            name: "anchor_b".into(),
            mesh: color_mesh(TriMesh::make_box("anchor_b", a_box, a_box, a_box), [0.30, 0.34, 0.40]),
            rest_world: Transform::from_pos(to),
            tags: vec!["anchor".into()],
        });
    }

    let mut rig = bind_rigid_assembly(name, &parts, Some("anchor_a"), 900.0)?;
    let a_id = rig.link_id("anchor_a").unwrap();
    let mut prev = a_id;
    for i in 0..segs {
        let cur = rig.link_id(&format!("seg_{i}")).unwrap();
        let joint_w = from + dir * ((i as f64) * seg_len);
        rig.add_joint_world(
            format!("j_rope_{i}"),
            prev,
            cur,
            JointKind::Ball {
                swing_limit: Some(1.2),
                twist_limit: Some((-0.8, 0.8)),
            },
            joint_w,
            dir,
            0.08,
        );
        prev = cur;
    }
    if pin_end {
        let b_id = rig.link_id("anchor_b").unwrap();
        rig.links[b_id.0].is_static = true;
        let last_seg = rig.link_id(&format!("seg_{}", segs - 1)).unwrap();
        rig.equalities.push(EqualityConstraint::Connect {
            name: "pin_end".into(),
            link_a: last_seg,
            anchor_a: rig.links[last_seg.0].rest_world.inverse_rigid().transform_point(to),
            link_b: b_id,
            anchor_b: Vec3::ZERO,
            compliance: 0.0,
        });
    }
    Ok(rig)
}

/// Build an articulated 3D treasure chest prop with hinged lid and `loot_spawn` socket.
pub fn build_chest_prop_3d(name: impl Into<String>) -> Result<RigGraph, String> {
    let parts = vec![
        PartInput {
            name: "chest_base".into(),
            mesh: color_mesh(TriMesh::make_box("chest_base", 0.46, 0.72, 0.34), [0.46, 0.28, 0.14]),
            rest_world: Transform::from_pos(Vec3::new(0.0, 0.0, 0.17)),
            tags: vec!["prop".into()],
        },
        PartInput {
            name: "chest_lid".into(),
            mesh: color_mesh(TriMesh::make_box("chest_lid", 0.48, 0.74, 0.16), [0.76, 0.56, 0.20]),
            rest_world: Transform::from_pos(Vec3::new(0.0, 0.0, 0.42)),
            tags: vec!["prop".into(), "lid".into()],
        },
    ];
    let mut rig = bind_rigid_assembly(name, &parts, Some("chest_base"), 650.0)?;
    let base = rig.link_id("chest_base").unwrap();
    let lid = rig.link_id("chest_lid").unwrap();
    rig.add_joint_world(
        "j_lid",
        base,
        lid,
        JointKind::Hinge {
            axis: Vec3::Y,
            range: Some((-2.0, 0.05)),
        },
        Vec3::new(-0.23, 0.0, 0.34),
        Vec3::Y,
        0.15,
    );
    rig.sockets.push(Socket3D {
        name: "loot_spawn".into(),
        parent: base,
        local_offset: Vec3::new(0.0, 0.0, 0.14),
        local_rot: Quat::IDENTITY,
        scale: Vec3::ONE,
    });
    Ok(rig)
}

/// Build an articulated 3D hinged game door + frame with `handle` socket.
pub fn build_door_prop_3d(name: impl Into<String>) -> Result<RigGraph, String> {
    let parts = vec![
        PartInput {
            name: "door_frame".into(),
            mesh: color_mesh(TriMesh::make_box("door_frame", 0.14, 0.10, 2.05), [0.34, 0.36, 0.42]),
            rest_world: Transform::from_pos(Vec3::new(0.0, -0.48, 1.025)),
            tags: vec!["prop".into()],
        },
        PartInput {
            name: "door_panel".into(),
            mesh: color_mesh(TriMesh::make_box("door_panel", 0.06, 0.90, 2.00), [0.58, 0.38, 0.20]),
            rest_world: Transform::from_pos(Vec3::new(0.0, 0.02, 1.00)),
            tags: vec!["prop".into(), "door".into()],
        },
    ];
    let mut rig = bind_rigid_assembly(name, &parts, Some("door_frame"), 550.0)?;
    let frame = rig.link_id("door_frame").unwrap();
    let panel = rig.link_id("door_panel").unwrap();
    rig.add_joint_world(
        "j_hinge",
        frame,
        panel,
        JointKind::Hinge {
            axis: Vec3::Z,
            range: Some((-0.15, 2.1)),
        },
        Vec3::new(0.0, -0.43, 1.00),
        Vec3::Z,
        0.15,
    );
    rig.sockets.push(Socket3D {
        name: "handle".into(),
        parent: panel,
        local_offset: Vec3::new(0.05, 0.36, -0.05),
        local_rot: Quat::IDENTITY,
        scale: Vec3::ONE,
    });
    Ok(rig)
}
