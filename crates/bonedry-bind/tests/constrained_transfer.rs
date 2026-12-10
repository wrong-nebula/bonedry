use bonedry_bind::{
    bind_geodesic_voxel_constrained, refine_skin, transfer_skin, unify_seams, GvbConfig,
    RefineConfig, SkinConstraints, TransferConfig,
};
use bonedry_core::{DeformMode, LinkId, RigGraph, SkinnedMesh, Transform, TriMesh, Vec3};
use std::sync::Arc;

fn cylinder(sides: usize, rings: usize, radius: f64, origin: Vec3, height: f64) -> TriMesh {
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for r in 0..rings {
        for i in 0..sides {
            let angle = std::f64::consts::TAU * i as f64 / sides as f64;
            let z = height * r as f64 / (rings - 1) as f64;
            points.push(origin + Vec3::new(radius * angle.cos(), radius * angle.sin(), z));
            if r + 1 < rings {
                let a = (r * sides + i) as u32;
                let b = (r * sides + (i + 1) % sides) as u32;
                faces.extend([
                    [a, b, a + sides as u32],
                    [b, b + sides as u32, a + sides as u32],
                ]);
            }
        }
    }
    TriMesh::new("cylinder", points, faces)
}

fn append(mut first: TriMesh, second: TriMesh) -> Arc<TriMesh> {
    let offset = first.positions.len() as u32;
    first.positions.extend(second.positions);
    first
        .indices
        .extend(second.indices.into_iter().map(|f| f.map(|i| i + offset)));
    first.recompute_normals();
    Arc::new(first)
}

fn bone(rig: &mut RigGraph, start: Vec3) -> LinkId {
    rig.add_bone_world("bone", None, start, start + Vec3::Z, None)
}

fn skin(rig: &RigGraph, mesh: Arc<TriMesh>, links: &[LinkId], rest: Transform) -> SkinnedMesh {
    SkinnedMesh {
        name: mesh.name.clone(),
        joints: vec![[0; 4]; mesh.positions.len()],
        weights: vec![[1.0, 0.0, 0.0, 0.0]; mesh.positions.len()],
        mesh,
        rest_world: rest,
        inverse_bind_transforms: links
            .iter()
            .map(|id| rig.links[id.0].rest_world.inverse_rigid().compose(&rest))
            .collect(),
        joint_links: links.to_vec(),
        deform_mode: DeformMode::Lbs,
        cor_centers: None,
    }
}

#[test]
fn parallel_cylinders_have_zero_contralateral_weight() {
    let right = Vec3::X * 0.202;
    let mesh = append(
        cylinder(12, 3, 0.1, Vec3::ZERO, 1.0),
        cylinder(12, 3, 0.1, right, 1.0),
    );
    let mut rig = RigGraph::new("parallel");
    let left_bone = bone(&mut rig, Vec3::ZERO);
    let right_bone = bone(&mut rig, right);
    let excluded = bone(&mut rig, right);
    let links = [excluded, right_bone, left_bone];
    let mut lists = vec![vec![left_bone, excluded]; 36];
    lists.extend(vec![vec![right_bone, excluded]; 36]);
    let mut constraints = SkinConstraints {
        allowed_joints: Some(vec![left_bone, right_bone]),
        per_vertex_allowed: Some(lists),
        ..Default::default()
    };
    let cfg = GvbConfig {
        resolution: 16,
        ..Default::default()
    };
    let bind = |c: &SkinConstraints| {
        bind_geodesic_voxel_constrained(&rig, mesh.clone(), Transform::IDENTITY, &links, &cfg, c)
    };
    let (skin, cache) = bind(&constraints).unwrap();
    assert_eq!(cache.joint_links, links);
    for (v, (j, w)) in skin.joints.iter().zip(&skin.weights).enumerate() {
        assert_eq!(j[0], if v < 36 { 2 } else { 1 });
        assert_eq!(*w, [1.0, 0.0, 0.0, 0.0]);
    }
    constraints.per_vertex_allowed.as_mut().unwrap()[3] = vec![excluded];
    assert!(bind(&constraints).unwrap_err().contains("vertex 3"));
}

#[test]
fn cuff_weights_are_identical_and_remain_locked() {
    let sides = 12;
    let mesh = append(
        cylinder(sides, 3, 0.1, Vec3::ZERO, 1.0),
        cylinder(sides, 3, 0.1, Vec3::Z, 1.0),
    );
    let mut rig = RigGraph::new("cuff");
    let links = [bone(&mut rig, Vec3::ZERO), bone(&mut rig, Vec3::Z)];
    let mut skin = skin(&rig, mesh, &links, Transform::IDENTITY);
    skin.joints[3 * sides..].fill([1, 0, 0, 0]);
    assert_eq!(unify_seams(&mut skin, 1e-5, 2), sides);
    let mut locked = vec![false; skin.joints.len()];
    for a in 2 * sides..3 * sides {
        let b = a + sides;
        assert_eq!(skin.joints[a], [0, 1, 0, 0]);
        assert_eq!(skin.weights[a], [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(skin.joints[a], skin.joints[b]);
        assert_eq!(
            skin.weights[a].map(f32::to_bits),
            skin.weights[b].map(f32::to_bits)
        );
        locked[a] = true;
        locked[b] = true;
    }
    let cfg = RefineConfig {
        locked_vertices: Some(locked.clone()),
        gate: false,
        max_iterations: 2,
        ..Default::default()
    };
    let (out, report) = refine_skin(&rig, &skin, &cfg);
    assert!(report.applied);
    assert_ne!(out.weights[sides], skin.weights[sides]);
    for (i, locked) in locked.into_iter().enumerate() {
        if locked {
            assert_eq!(out.joints[i], skin.joints[i]);
            assert_eq!(
                out.weights[i].map(f32::to_bits),
                skin.weights[i].map(f32::to_bits)
            );
        }
    }
}

#[test]
fn transfer_preserves_an_axial_ramp_across_lods_and_an_offset_garment() {
    let mut rig = RigGraph::new("axial ramp");
    let links = [Vec3::ZERO, Vec3::Z, Vec3::X, Vec3::Y].map(|p| bone(&mut rig, p));
    let rest = Transform::from_pos(Vec3::new(1.0, 2.0, 3.0));
    let mut source = skin(
        &rig,
        Arc::new(cylinder(48, 9, 1.0, Vec3::ZERO, 1.0)),
        &links,
        rest,
    );
    for (i, p) in source.mesh.positions.iter().enumerate() {
        source.joints[i] = [0, 1, 2, 3];
        source.weights[i] = [(0.9 * (1.0 - p.z)) as f32, (0.9 * p.z) as f32, 0.05, 0.05];
    }
    let cfg = TransferConfig {
        max_influences: 2,
        ..Default::default()
    };
    let target_rest = Transform::from_pos(rest.pos + Vec3::Z * 0.2);
    for (sides, radius) in [(15, 1.0), (7, 1.0), (19, 1.04)] {
        let target = Arc::new(cylinder(sides, 6, radius, Vec3::ZERO, 0.6));
        let transfer = || transfer_skin(&rig, &source, target.clone(), target_rest, &cfg).unwrap();
        let out = transfer();
        let repeat = transfer();
        assert_eq!(out.joint_links, links);
        for (i, id) in links.iter().enumerate() {
            assert_eq!(
                out.inverse_bind_transforms[i],
                rig.links[id.0]
                    .rest_world
                    .inverse_rigid()
                    .compose(&target_rest)
            );
        }
        assert_eq!(out.joints, repeat.joints);
        for (v, (&j, &w)) in out.joints.iter().zip(&out.weights).enumerate() {
            assert_eq!(w.map(f32::to_bits), repeat.weights[v].map(f32::to_bits));
            assert_eq!(w[2..], [0.0; 2]);
            assert!(w[0] >= w[1] && w[1] > 0.0);
            assert!((w.iter().copied().map(f64::from).sum::<f64>() - 1.0).abs() < 1e-12);
            let upper = j[..2].iter().position(|&j| j == 1).unwrap();
            assert_eq!(j[1 - upper], 0);
            assert!((f64::from(w[upper]) - (target.positions[v].z + 0.2)).abs() < 1e-7);
        }
    }
}

#[test]
fn alignment_prefers_the_matching_face_and_falls_back_to_nearest() {
    let mut rig = RigGraph::new("layers");
    let links = [Vec3::X, Vec3::Y, Vec3::X * 8.0, Vec3::ZERO].map(|p| bone(&mut rig, p));
    let lower = [Vec3::ZERO, Vec3::Y, Vec3::X];
    let mut positions = lower.to_vec();
    positions.extend(lower.map(|p| p + Vec3::Z * 0.05));
    let mesh = Arc::new(TriMesh::new(
        "layers",
        positions,
        vec![[0, 1, 2], [3, 5, 4]],
    ));
    let mut source = skin(&rig, mesh, &links, Transform::IDENTITY);
    source.joints[3..].fill([1, 0, 0, 0]);
    let p = Vec3::new(0.2, 0.3, 0.001);
    let target = Arc::new(TriMesh {
        positions: vec![p; 3],
        normals: vec![Vec3::Z, Vec3::X, Vec3::ZERO],
        ..Default::default()
    });
    let cfg = TransferConfig {
        normal_alignment_min: 0.9,
        ..Default::default()
    };
    let run = |cfg: &TransferConfig| {
        transfer_skin(&rig, &source, target.clone(), Transform::IDENTITY, cfg)
    };
    let out = run(&cfg).unwrap();
    assert_eq!(
        out.joints.iter().map(|row| row[0]).collect::<Vec<_>>(),
        [1, 0, 0]
    );
    // Express the same surface in different local units. Alignment is a world-space test.
    let scale = 1e-8;
    let scaled_mesh = Arc::new(TriMesh {
        positions: vec![p / scale; 3],
        ..(*target).clone()
    });
    let scaled_rest = Transform {
        scale: Vec3::splat(scale),
        ..Transform::IDENTITY
    };
    let scaled = transfer_skin(&rig, &source, scaled_mesh, scaled_rest, &cfg).unwrap();
    assert_eq!(scaled.joints, out.joints);
    // Mirrored non-uniform transform must preserve outward normal orientation.
    let mirror_scale = Vec3::new(-2.0, 0.5, 3.0);
    let mirrored_mesh = Arc::new(TriMesh {
        positions: vec![Vec3::new(p.x / mirror_scale.x, p.y / mirror_scale.y, p.z / mirror_scale.z); 3],
        normals: vec![
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::ZERO,
        ],
        ..Default::default()
    });
    let mirrored_rest = Transform {
        scale: mirror_scale,
        ..Transform::IDENTITY
    };
    let mirrored = transfer_skin(&rig, &source, mirrored_mesh, mirrored_rest, &cfg).unwrap();
    assert_eq!(mirrored.joints, out.joints);
    let fallback = run(&TransferConfig {
        allowed_joints: Some(links[2..].to_vec()),
        ..cfg
    })
    .unwrap();
    assert!(fallback.joints.iter().all(|j| j[0] == 3));
    assert!(fallback.weights.iter().all(|&w| w == [1.0, 0.0, 0.0, 0.0]));
}

#[test]
fn unify_seams_refreshes_cor_centers_and_exact_zero_eps_welds() {
    let mut rig = RigGraph::new("cor_weld");
    let a = bone(&mut rig, Vec3::ZERO);
    let b = bone(&mut rig, Vec3::Z);
    let mesh = Arc::new(TriMesh::new(
        "split_quad",
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    ));
    let mut skinned = skin(&rig, mesh.clone(), &[a, b], Transform::IDENTITY);
    for v in 0..3 {
        skinned.joints[v] = [0, 0, 0, 0];
        skinned.weights[v] = [1.0, 0.0, 0.0, 0.0];
    }
    for v in 3..6 {
        skinned.joints[v] = [1, 0, 0, 0];
        skinned.weights[v] = [1.0, 0.0, 0.0, 0.0];
    }
    // Give vertex 0 a slight mix so its CoR center is well-defined before welding and changes after.
    skinned.joints[0] = [0, 1, 0, 0];
    skinned.weights[0] = [0.8, 0.2, 0.0, 0.0];
    skinned.cor_centers = Some(bonedry_bind::compute_cor_centers(&skinned));
    let before = skinned.cor_centers.clone().unwrap();
    assert_eq!(unify_seams(&mut skinned, 0.0, 4), 2);
    let expected_cor = bonedry_bind::compute_cor_centers(&skinned);
    assert_eq!(skinned.joints[0], skinned.joints[3]);
    assert_eq!(skinned.weights[0], skinned.weights[3]);
    assert_eq!(skinned.cor_centers.as_ref().unwrap(), &expected_cor);
    assert_ne!(before[0], expected_cor[0]);

    // Constrained GVB honors `seam_weld_eps: Some(0.0)` consistently and fails fast on empty allowlists.
    let err = bind_geodesic_voxel_constrained(
        &rig,
        mesh.clone(),
        Transform::IDENTITY,
        &[a, b],
        &GvbConfig { resolution: 8, ..Default::default() },
        &SkinConstraints {
            allowed_joints: Some(vec![]),
            ..Default::default()
        },
    );
    assert!(err.is_err());

    let (bound, _) = bind_geodesic_voxel_constrained(
        &rig,
        mesh,
        Transform::IDENTITY,
        &[a, b],
        &GvbConfig { resolution: 8, ..Default::default() },
        &SkinConstraints {
            seam_weld_eps: Some(0.0),
            max_influences: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(bound.joints[0], bound.joints[3]);
    assert_eq!(bound.weights[0], bound.weights[3]);
}

#[test]
fn transitive_weld_uses_the_intersection_before_pruning() {
    let mut rig = RigGraph::new("weld");
    let links: Vec<_> = (0..5).map(|_| bone(&mut rig, Vec3::ZERO)).collect();
    let mesh = Arc::new(TriMesh::new(
        "chain",
        vec![Vec3::X * 0.09, Vec3::X * 0.18, Vec3::X * 0.27],
        vec![[0, 1, 2]],
    ));
    let cfg = GvbConfig {
        resolution: 12,
        ..Default::default()
    };
    let mut constraints = SkinConstraints {
        per_vertex_allowed: Some(vec![
            links.clone(),
            links[1..].to_vec(),
            links[4..].to_vec(),
        ]),
        seam_weld_eps: Some(0.1),
        max_influences: 1,
        ..Default::default()
    };
    let bind = |c: &SkinConstraints| {
        bind_geodesic_voxel_constrained(&rig, mesh.clone(), Transform::IDENTITY, &links, &cfg, c)
    };
    let (out, _) = bind(&constraints).unwrap();
    for (v, &w) in out.weights.iter().enumerate() {
        assert_eq!(w, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(out.joints[v][0], 4);
    }
    assert_eq!(out.cor_centers.unwrap(), mesh.positions);
    constraints.per_vertex_allowed.as_mut().unwrap()[0].pop();
    assert!(bind(&constraints).is_err());
}
