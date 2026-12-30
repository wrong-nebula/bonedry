use bonedry_bind::{
    bake_twist_bones, bind_geodesic_voxel, build_standard_biped_rig, deform_cor, deform_dqs,
    deform_lbs, GvbConfig, TwistBakeSpec,
};
use bonedry_cli::BoneDryEngine;
use bonedry_core::{
    Axis, Clip, DeformMode, LinkId, LinkTrack, Quat, RigGraph, Transform, TriMesh, Vec3,
};
use bonedry_export::export_glb_bytes;
use bonedry_lint::{lint_rig_and_clip, LintConfig};
use bonedry_motion::{
    apply_foot_lock_3d, generate_idle_breathe_3d, generate_swing_attack_3d, generate_walk_cycle,
    transition_inertial_quintic, QuinticInertializer, StrideWheelConfig,
};
use bonedry_solve::{solve_fabrik_chain, solve_fabrik_multi_branch, FabrikConfig};
use std::sync::Arc;

#[test]
fn gvb_cor_eliminates_lbs_candy_wrapper_and_twist_bake_fixes_lbs() {
    // Build a 2-bone limb capsule along +Z from z=0 to z=0.80, radius=0.09
    let mut rig = RigGraph::new("twist_arm");
    let b0 = rig.add_bone_world("upper", None, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.40), None);
    let b1 = rig.add_bone_world("lower", Some(b0), Vec3::new(0.0, 0.0, 0.40), Vec3::new(0.0, 0.0, 0.80), None);

    let radius = 0.09;
    let mesh = Arc::new(
        TriMesh::make_capsule("arm_cap", radius, 0.64, 24, 5, Axis::Z)
            .transformed(&Transform::from_pos(Vec3::new(0.0, 0.0, 0.40))),
    );
    let cfg = GvbConfig {
        resolution: 40,
        stiffness: 0.35, // Smooth blend zone at midpoint z ~ 0.40
        compute_cor: true,
        deform_mode: DeformMode::Cor,
    };
    let (skinned, cache) =
        bind_geodesic_voxel(&rig, Arc::clone(&mesh), Transform::IDENTITY, &[b0, b1], &cfg).unwrap();

    // Verify exact partition of unity on every vertex
    for w in &skinned.weights {
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "weight sum drift: {sum}");
    }
    assert!(skinned.cor_centers.is_some());

    // Verify decoupled O(V) stiffness retuning works without re-running Dijkstra
    let (_, w_soft) = bonedry_bind::gvb::evaluate_weights_from_cache(&cache, 0.05);
    let (_, w_stiff) = bonedry_bind::gvb::evaluate_weights_from_cache(&cache, 0.95);
    let soft_max_avg: f32 = w_soft.iter().map(|w| w[0]).sum::<f32>() / (w_soft.len() as f32);
    let stiff_max_avg: f32 = w_stiff.iter().map(|w| w[0]).sum::<f32>() / (w_stiff.len() as f32);
    assert!(stiff_max_avg >= soft_max_avg);

    // Twist lower bone by 170 degrees around +Z (classic candy-wrapper stress test!)
    let twist_q = Quat::from_axis_angle(Vec3::Z, 170.0f64.to_radians());
    let poses = vec![
        rig.links[b0.0].rest_world,
        Transform::from_pos_rot(rig.links[b1.0].rest_world.pos, twist_q.mul(rig.links[b1.0].rest_world.rot)),
    ];

    let def_lbs = deform_lbs(&skinned, &poses);
    let def_dqs = deform_dqs(&skinned, &poses);
    let def_cor = deform_cor(&skinned, &poses);

    // Measure minimum radial cross-section in the middle blend zone (0.32 <= z <= 0.48)
    let min_mid_r = |verts: &[Vec3]| -> f64 {
        mesh.positions
            .iter()
            .enumerate()
            .filter(|(_, p)| p.z >= 0.34 && p.z <= 0.46)
            .map(|(i, _)| (verts[i].x * verts[i].x + verts[i].y * verts[i].y).sqrt())
            .fold(f64::INFINITY, f64::min)
    };

    let r_lbs = min_mid_r(&def_lbs);
    let r_dqs = min_mid_r(&def_dqs);
    let r_cor = min_mid_r(&def_cor);

    // LBS MUST exhibit severe candy-wrapper pinch (< 35% of rest radius),
    // while CoR & DQS preserve > 92% of original radius!
    assert!(r_lbs < 0.35 * radius, "expected LBS candy-wrapper collapse, got r_lbs={r_lbs:.4}");
    assert!(r_cor > 0.92 * radius, "CoR collapsed unexpectedly: r_cor={r_cor:.4}");
    assert!(r_dqs > 0.92 * radius, "DQS collapsed unexpectedly: r_dqs={r_dqs:.4}");

    // Verify SKIN_COLLAPSE lint catches LBS collapse and clears CoR!
    let mut rig_lbs = rig.clone();
    let mut sm_lbs = skinned.clone();
    sm_lbs.deform_mode = DeformMode::Lbs;
    rig_lbs.skinned_meshes.push(sm_lbs);

    let mut twist_clip = Clip::new("twist", 1.0, 10.0, false);
    let n = twist_clip.num_frames();
    twist_clip.link_tracks = vec![
        LinkTrack {
            link_id: b0,
            link_name: "upper".into(),
            positions: vec![rig.links[b0.0].rest_world.pos; n],
            rotations: vec![rig.links[b0.0].rest_world.rot; n],
            scales: vec![Vec3::ONE; n],
        },
        LinkTrack {
            link_id: b1,
            link_name: "lower".into(),
            positions: vec![rig.links[b1.0].rest_world.pos; n],
            rotations: (0..n)
                .map(|i| {
                    let ang = 170.0f64.to_radians() * (i as f64) / ((n - 1) as f64);
                    Quat::from_axis_angle(Vec3::Z, ang).mul(rig.links[b1.0].rest_world.rot)
                })
                .collect(),
            scales: vec![Vec3::ONE; n],
        },
    ];

    let rep_lbs = lint_rig_and_clip(&rig_lbs, Some(&twist_clip), &LintConfig::default(), &[]);
    assert!(
        rep_lbs.issues.iter().any(|i| i.code == "SKIN_COLLAPSE"),
        "expected SKIN_COLLAPSE warning on 170-deg LBS twist"
    );

    let mut rig_cor = rig.clone();
    rig_cor.skinned_meshes.push(skinned);
    let rep_cor = lint_rig_and_clip(&rig_cor, Some(&twist_clip), &LintConfig::default(), &[]);
    assert!(
        !rep_cor.issues.iter().any(|i| i.code == "SKIN_COLLAPSE"),
        "CoR should not trigger SKIN_COLLAPSE: {}",
        rep_cor.format_compact()
    );

    // Verify Swing-Twist bone baking distributes twist into 3 twist bones
    let mut clip_baked = twist_clip.clone();
    let twist_ids = bake_twist_bones(
        &mut rig_lbs,
        Some(&mut clip_baked),
        &TwistBakeSpec { limb_link: b1, count: 3 },
    )
    .unwrap();
    assert_eq!(twist_ids.len(), 3);
    // Final frame twist bones should have monotonically increasing fractional twist around Z
    let last_t = clip_baked.duration;
    let mut prev_ang = 0.0f64;
    for tid in &twist_ids {
        let tf = clip_baked.sample_link_pose(*tid, last_t).unwrap();
        let ang = tf.rot.angle_between(rig_lbs.links[tid.0].rest_world.rot);
        assert!(ang > prev_ang + 0.1, "twist bone angles should increase along limb");
        prev_ang = ang;
    }
}

#[test]
fn fabrik_single_chain_cone_limits_and_multi_branch() {
    // 1. Single 4-bone chain with exact bone length preservation
    let init = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.3),
        Vec3::new(0.0, 0.0, 0.6),
        Vec3::new(0.0, 0.0, 0.9),
        Vec3::new(0.0, 0.0, 1.2),
    ];
    let target = Vec3::new(0.75, 0.25, 0.55);
    let res = solve_fabrik_chain(&init, target, &FabrikConfig::default());
    assert!(res.reachable);
    assert!(res.final_error_m < 1e-4, "FABRIK error too high: {}", res.final_error_m);
    for i in 0..4 {
        let l = (res.positions[i + 1] - res.positions[i]).length();
        assert!((l - 0.3).abs() < 1e-8, "FABRIK altered bone length: {l}");
    }

    // 2. Cone-limited FABRIK: max 25 deg per joint cannot reach 180-deg fold-back
    let cone_cfg = FabrikConfig {
        max_iterations: 40,
        tolerance_m: 1e-5,
        cone_limits_rad: Some(vec![25.0f64.to_radians(); 4]),
    };
    let res_cone = solve_fabrik_chain(&init, Vec3::new(0.0, 0.0, -0.5), &cone_cfg);
    for i in 1..4 {
        let d_prev = (res_cone.positions[i] - res_cone.positions[i - 1]).normalize_or_zero();
        let d_cur = (res_cone.positions[i + 1] - res_cone.positions[i]).normalize_or_zero();
        let ang = d_prev.dot(d_cur).clamp(-1.0, 1.0).acos();
        assert!(ang <= 25.5f64.to_radians(), "FABRIK violated cone limit: {:.2} deg", ang.to_degrees());
    }

    // 3. Multi-branch FABRIK sharing a torso sub-base
    let branches = vec![
        vec![Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.3, 1.0), Vec3::new(0.0, 0.6, 1.0)],
        vec![Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, -0.3, 1.0), Vec3::new(0.0, -0.6, 1.0)],
    ];
    let targets = vec![Vec3::new(0.4, 0.35, 1.15), Vec3::new(0.35, -0.40, 0.90)];
    let (sub_base, solved) = solve_fabrik_multi_branch(Vec3::new(0.0, 0.0, 1.0), &branches, &targets, 32, 1e-4);
    assert!((solved[0][0] - sub_base).length() < 1e-9);
    assert!((solved[1][0] - sub_base).length() < 1e-9);
    assert!((solved[0][2] - targets[0]).length() < 2e-2);
    assert!((solved[1][2] - targets[1]).length() < 2e-2);
}

#[test]
fn bollo_quintic_inertializer_never_overshoots_over_200_cases() {
    let mut seed = 0xB011_0516u64;
    let mut next_f = || -> f64 {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        ((seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    };

    for case in 0..200 {
        let x0 = 0.01 + 5.0 * next_f();
        let v0 = -40.0 + 80.0 * next_f();
        let dur = 0.05 + 1.0 * next_f();
        let iq = QuinticInertializer::new(x0, v0, dur);

        assert!((iq.eval(0.0) - x0).abs() < 1e-9);
        assert!((iq.eval_vel(0.0) - v0).abs() < 1e-9);
        assert!(iq.eval(iq.t1).abs() < 1e-9);
        assert!(iq.eval_vel(iq.t1).abs() < 1e-9);
        assert_eq!(iq.eval(iq.t1 + 0.1), 0.0);

        for s in 0..=100 {
            let t = iq.t1 * (s as f64) / 100.0;
            let val = iq.eval(t);
            assert!(
                val >= -1e-9,
                "case {case}: Bollo quintic overshot below zero! val={val:.6e} (x0={x0:.3}, v0={v0:.3}, t1={:.3})",
                iq.t1
            );
        }
    }
}

#[test]
fn overgrowth_walk_cycle_zero_foot_slide_and_gltf_skins_export() {
    let rig = build_standard_biped_rig("walker", &GvbConfig { resolution: 32, ..GvbConfig::default() })
        .expect("biped rig should build");
    let cfg = StrideWheelConfig {
        stride_length_m: 0.90,
        speed_mps: 1.25,
        step_height_m: 0.11,
        lean_gain: 0.08,
        bounce_m: 0.03,
        arm_swing_rad: 0.40,
        secondary_halflife: 0.08,
        duty: 0.5,
        sway_m: 0.018,
        grounded_stance: false,
        seam_phase: 0.25,
    };
    let clip = generate_walk_cycle(&rig, "walk", 60.0, &cfg);

    // 1. Check zero FOOT_SLIDE, zero FLOOR_PENETRATION, zero SKIN_WEIGHT_SUM, zero SKIN_COLLAPSE!
    let rep = lint_rig_and_clip(
        &rig,
        Some(&clip),
        &LintConfig { check_swept_collision: false, ..LintConfig::default() },
        &[],
    );
    assert!(
        !rep.issues.iter().any(|i| matches!(
            i.code.as_str(),
            "FOOT_SLIDE" | "FLOOR_PENETRATION" | "SKIN_WEIGHT_SUM" | "SKIN_COLLAPSE" | "QUAT_HEMISPHERE_FLIP"
        )),
        "walk cycle failed organic lint:\n{}",
        rep.format_compact()
    );

    // 2. Deliberately corrupt declared_speed_mps -> FOOT_SLIDE MUST fire!
    let mut bad_clip = clip.clone();
    bad_clip.declared_speed_mps = Some(0.50); // Actual stance speed is 1.25 -> 0.75 m/s slide!
    let rep_bad = lint_rig_and_clip(
        &rig,
        Some(&bad_clip),
        &LintConfig { check_swept_collision: false, ..LintConfig::default() },
        &[],
    );
    assert!(
        rep_bad.issues.iter().any(|i| i.code == "FOOT_SLIDE"),
        "FOOT_SLIDE lint failed to catch 0.75 m/s speed mismatch!"
    );

    // 3. Test Bollo quintic transition between slow walk and fast run
    let run_clip = generate_walk_cycle(
        &rig,
        "run",
        60.0,
        &StrideWheelConfig { stride_length_m: 1.2, speed_mps: 2.2, ..cfg.clone() },
    );
    let spliced = transition_inertial_quintic(&clip, &run_clip, 0.25, "walk_to_run");
    assert!(spliced.num_frames() > clip.num_frames());

    // 4. Export skinned animated .glb and verify glTF 2.0 `skins` + `JOINTS_0` + `WEIGHTS_0` + `inverseBindMatrices`
    let glb = export_glb_bytes(&rig, Some(&clip)).expect("skinned GLB export failed");
    assert_eq!(&glb[0..4], b"glTF");
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json_str = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
    let gltf: serde_json::Value = serde_json::from_str(json_str).unwrap();
    assert!(gltf["skins"].as_array().map_or(false, |s| s.len() == 1));
    assert!(gltf["skins"][0]["inverseBindMatrices"].is_u64());
    assert_eq!(gltf["skins"][0]["joints"].as_array().unwrap().len(), rig.links.len());
    assert!(gltf["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"].is_u64());
    assert!(gltf["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"].is_u64());
    assert!(gltf["animations"].as_array().map_or(false, |a| a.len() == 1));
}

#[test]
fn grounded_walk_cycle_stance_feet_never_float() {
    // Grounded stance clamp: with `grounded_stance = true` every stance foot track
    // stays pinned at the ground line (rest height) and the leg never over-extends
    // toward its ankle target (no IK float at touchdown/liftoff, no skin tear).
    let rig = build_standard_biped_rig(
        "walker_grounded",
        &GvbConfig { resolution: 16, ..GvbConfig::default() },
    )
    .expect("biped rig should build");
    let cfg = StrideWheelConfig {
        stride_length_m: 1.17333,
        speed_mps: 2.2,
        step_height_m: 0.10,
        lean_gain: 0.07,
        bounce_m: 0.032,
        arm_swing_rad: 0.84,
        secondary_halflife: 0.09,
        duty: 0.65,
        sway_m: 0.018,
        grounded_stance: true,
        seam_phase: 0.25,
    };
    let clip = generate_walk_cycle(&rig, "walk", 30.0, &cfg);

    let th_l = rig.link_id("thigh_L").unwrap();
    let sh_l = rig.link_id("shin_L").unwrap();
    let ft_l = rig.link_id("foot_L").unwrap();
    let th_r = rig.link_id("thigh_R").unwrap();
    let sh_r = rig.link_id("shin_R").unwrap();
    let ft_r = rig.link_id("foot_R").unwrap();
    let l1 = (rig.links[sh_l.0].rest_world.pos - rig.links[th_l.0].rest_world.pos).length();
    let l2 = (rig.links[ft_l.0].rest_world.pos - rig.links[sh_l.0].rest_world.pos).length();
    let reach = (l1 + l2) * 1.001;
    let rest_ft_z_l = rig.links[ft_l.0].rest_world.pos.z;
    let rest_ft_z_r = rig.links[ft_r.0].rest_world.pos.z;

    let dur = clip.duration;
    let mut checked = 0usize;
    for (phase_off, (ft_id, th_id, sh_id), rest_ft_z) in [
        (0.25f64, (ft_l, th_l, sh_l), rest_ft_z_l),
        (0.75f64, (ft_r, th_r, sh_r), rest_ft_z_r),
    ] {
        let tr = clip.link_tracks.iter().find(|t| t.link_id == ft_id).unwrap();
        let tr_th = clip.link_tracks.iter().find(|t| t.link_id == th_id).unwrap();
        let tr_sh = clip.link_tracks.iter().find(|t| t.link_id == sh_id).unwrap();
        for fi in 0..clip.num_frames() {
            let u_leg = ((fi as f64 / clip.fps) / dur + phase_off).rem_euclid(1.0);
            if u_leg >= cfg.duty {
                continue;
            }
            checked += 1;
            let fp = tr.positions[fi];
            assert!(
                (fp.z - rest_ft_z).abs() < 2e-3,
                "stance foot floats: frame {fi} z={} vs rest {rest_ft_z}", fp.z
            );
            let hip = tr_th.positions[fi];
            let knee = tr_sh.positions[fi];
            let d = (fp - hip).length();
            assert!(d <= reach, "leg over-extended at frame {fi}: d={d:.4} reach={reach:.4}");
            let shin_len = (fp - knee).length();
            assert!(
                (shin_len - l2).abs() < 5e-3,
                "shin stretched at frame {fi}: {shin_len:.4} vs {l2:.4}"
            );
        }
    }
    assert!(checked > 10, "no stance frames checked");

    let rep = lint_rig_and_clip(
        &rig,
        Some(&clip),
        &LintConfig { check_swept_collision: false, ..LintConfig::default() },
        &[],
    );
    assert!(
        !rep.issues.iter().any(|i| matches!(i.code.as_str(), "FOOT_SLIDE" | "FLOOR_PENETRATION")),
        "grounded walk failed lint:
{}",
        rep.format_compact()
    );
}

/// Max angular distance (rad) between two quaternions (sign-invariant).
fn quat_angle(a: Quat, b: Quat) -> f64 {
    let d = (a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w).abs().clamp(0.0, 1.0);
    2.0 * d.acos()
}

fn rename_bones_3d(rig: &mut RigGraph, renames: &[(&str, &str)]) {
    for l in &mut rig.links {
        if let Some((_, to)) = renames.iter().find(|(from, _)| *from == l.name) {
            l.name = (*to).into();
        }
    }
}

fn lowercase_strike_legs(rig: &mut RigGraph) {
    rename_bones_3d(
        rig,
        &[
            ("thigh_L", "thigh_l"),
            ("shin_L", "shin_l"),
            ("foot_L", "foot_l"),
            ("thigh_R", "thigh_r"),
            ("shin_R", "shin_r"),
            ("foot_R", "foot_r"),
        ],
    );
}

/// Max LOCAL rotation delta (rad) of `bone` across the clip: the track's world
/// rotation is un-twisted by the parent bone's animated track world rotation
/// (`q_local = parent_track.rot.conjugate() * bone_track.rot`) and compared
/// against the bone's rest-local rotation. Unlike a world-space delta, this
/// isolates the bone's OWN animation from the inherited torso twist
/// (pelvis/spine/chest), so a resolver miss measures exactly 0.
fn max_local_rot_delta(clip: &Clip, rig: &RigGraph, bone: LinkId, parent: LinkId) -> f64 {
    let tr = clip.link_tracks.iter().find(|t| t.link_id == bone).unwrap();
    let tr_p = clip.link_tracks.iter().find(|t| t.link_id == parent).unwrap();
    let rest_local = rig.links[parent.0]
        .rest_world
        .rot
        .conjugate()
        .mul(rig.links[bone.0].rest_world.rot)
        .normalize();
    tr.rotations
        .iter()
        .zip(tr_p.rotations.iter())
        .map(|(q, qp)| quat_angle(qp.conjugate().mul(*q).normalize(), rest_local))
        .fold(0.0_f64, f64::max)
}

#[test]
fn swing_attack_flex_link_animates_lowercase_arm() {
    // Pre-patch, `swing_attack` resolved the strike chain by exact case-sensitive
    // names only (`upper_arm_R`): a rig with `upper_arm_r`/`forearm_r` silently got
    // NO arm animation. The flex_link resolver falls back to case-insensitive
    // matching before semantic tags.
    let mut rig = build_standard_biped_rig(
        "flex_lower",
        &GvbConfig { resolution: 16, ..GvbConfig::default() },
    )
    .expect("biped rig should build");
    rename_bones_3d(
        &mut rig,
        &[("upper_arm_R", "upper_arm_r"), ("forearm_R", "forearm_r")],
    );
    let clip = generate_swing_attack_3d(&rig, "slash_lower", 0.8, 30.0, "right", 25.0, 0.24);

    let uarm = rig.links.iter().find(|l| l.name == "upper_arm_r").unwrap().id;
    let farm = rig.links.iter().find(|l| l.name == "forearm_r").unwrap().id;
    assert_ne!(uarm, farm, "strike and off-chain bones must not coincide");
    // LOCAL rotation delta (un-twisted by the parents' tracks): the world-space
    // delta is dominated by inherited pelvis/spine/chest twist, which animates
    // even when the resolver misses — an unanimated bone measures exactly 0.
    let chest = rig.link_id("chest").unwrap();
    let max_u = max_local_rot_delta(&clip, &rig, uarm, chest);
    let max_f = max_local_rot_delta(&clip, &rig, farm, uarm);
    // rev.2 measures 2.012 rad (strike) / 0.950 rad (elbow); a resolver miss
    // measures 0. Thresholds sit at half the animated values.
    assert!(max_u > 1.0, "lowercase upper_arm_r never animated locally: {max_u:.4} rad");
    assert!(max_f > 0.45, "lowercase forearm_r never animated locally: {max_f:.4} rad");
}

#[test]
fn swing_attack_flex_link_tag_only_hint_preference() {
    // Tag-only rig: neither exact nor case-insensitive names match, so semantic
    // tags resolve the chain; the `hint` prefers the name containing "upper" for
    // the strike shoulder and "fore" for the forearm (both share the `arm_R` tag).
    let mut rig = build_standard_biped_rig(
        "flex_tags",
        &GvbConfig { resolution: 16, ..GvbConfig::default() },
    )
    .expect("biped rig should build");
    rename_bones_3d(
        &mut rig,
        &[
            ("upper_arm_R", "right_upper_limb"),
            ("forearm_R", "right_fore_limb"),
        ],
    );
    let clip = generate_swing_attack_3d(&rig, "slash_tags", 0.8, 30.0, "right", 25.0, 0.24);

    let uarm = rig.links.iter().find(|l| l.name == "right_upper_limb").unwrap().id;
    let farm = rig.links.iter().find(|l| l.name == "right_fore_limb").unwrap().id;
    // LOCAL rotation delta (see max_local_rot_delta): an unanimated bone
    // measures exactly 0 even though the torso twist shows up world-space.
    let chest = rig.link_id("chest").unwrap();
    let max_u = max_local_rot_delta(&clip, &rig, uarm, chest);
    let max_f = max_local_rot_delta(&clip, &rig, farm, uarm);
    // rev.2 measures 2.012 rad (strike) / 0.950 rad (elbow); a resolver miss
    // measures 0. Thresholds sit at half the animated values.
    // If the hint failed, the strike shoulder would resolve to the forearm
    // candidate (cands[0]) and right_upper_limb would stay at rest.
    assert!(max_u > 1.0, "tag+hint did not resolve the strike upper arm: {max_u:.4} rad");
    assert!(max_f > 0.45, "tag+hint did not resolve the strike forearm: {max_f:.4} rad");
}

#[test]
fn swing_attack_flex_link_avoid_excludes_resolved_upper_arm() {
    // Two same-tag candidates whose names contain neither hint ("upper"/"fore"):
    // the strike shoulder resolves to the first tag candidate (limb_a_r), and the
    // forearm lookup must NOT reuse it — `avoid` excludes the resolved bone, so
    // the forearm falls to the remaining candidate (limb_b_r) via cands[0].
    let mut rig = build_standard_biped_rig(
        "flex_avoid",
        &GvbConfig { resolution: 16, ..GvbConfig::default() },
    )
    .expect("biped rig should build");
    rename_bones_3d(
        &mut rig,
        &[("upper_arm_R", "limb_a_r"), ("forearm_R", "limb_b_r")],
    );
    let clip = generate_swing_attack_3d(&rig, "slash_avoid", 0.8, 30.0, "right", 25.0, 0.24);

    let a = rig.links.iter().find(|l| l.name == "limb_a_r").unwrap().id;
    let b = rig.links.iter().find(|l| l.name == "limb_b_r").unwrap().id;
    // LOCAL rotation delta (see max_local_rot_delta): an unanimated bone
    // measures exactly 0 even though the torso twist shows up world-space.
    let chest = rig.link_id("chest").unwrap();
    let max_a = max_local_rot_delta(&clip, &rig, a, chest);
    let max_b = max_local_rot_delta(&clip, &rig, b, a);
    // limb_a_r must carry the STRIKE (upper-arm) motion (2.012 rad), not the
    // smaller elbow motion (0.950 rad): if `avoid` failed, the forearm lookup
    // would resolve limb_a_r too and its elbow rotation would overwrite the
    // strike rotation every frame. Both failure modes and the resolver miss
    // (0 rad) sit below the 1.0 rad threshold; the threshold is half the
    // animated strike value.
    assert!(max_a > 1.0, "strike upper arm animation missing on limb_a_r: {max_a:.4} rad");
    assert!(max_b > 0.45, "avoid exclusion failed, limb_b_r never animated: {max_b:.4} rad");
}

#[test]
fn swing_attack_flex_link_multi_candidate_deterministic() {
    // Multi-candidate resolution (two `arm_R` bones, no hint match) must be
    // deterministic: same rig built twice -> bit-identical clips.
    let build = || {
        let mut rig = build_standard_biped_rig(
            "flex_det",
            &GvbConfig { resolution: 16, ..GvbConfig::default() },
        )
        .expect("biped rig should build");
        rename_bones_3d(
            &mut rig,
            &[("upper_arm_R", "limb_a_r"), ("forearm_R", "limb_b_r")],
        );
        rig
    };
    let rig1 = build();
    let rig2 = build();
    let c1 = generate_swing_attack_3d(&rig1, "slash_det", 0.8, 30.0, "right", 25.0, 0.24);
    let c2 = generate_swing_attack_3d(&rig2, "slash_det", 0.8, 30.0, "right", 25.0, 0.24);
    assert_eq!(c1.link_tracks.len(), c2.link_tracks.len());
    for (t1, t2) in c1.link_tracks.iter().zip(c2.link_tracks.iter()) {
        assert_eq!(t1.link_id, t2.link_id);
        assert_eq!(t1.positions, t2.positions, "positions diverged for {}", t1.link_name);
        assert_eq!(t1.rotations, t2.rotations, "rotations diverged for {}", t1.link_name);
    }
}

#[test]
fn apply_foot_lock_3d_bites_on_lowercase_rig() {
    // Pre-patch, `apply_foot_lock_3d` looked up `thigh_L`/`shin_L`/`foot_L` with
    // exact case-sensitive names: on a lowercase rig (`thigh_l`) the pass was a
    // silent no-op (thigh/shin tracks frozen at rest, delta == 0). The
    // case-insensitive fallback must make the lock re-solve the legs.
    let mut rig = build_standard_biped_rig(
        "footlock_lower",
        &GvbConfig { resolution: 16, ..GvbConfig::default() },
    )
    .expect("biped rig should build");
    lowercase_strike_legs(&mut rig);
    let th_l = rig.links.iter().find(|l| l.name == "thigh_l").unwrap();
    let sh_l = rig.links.iter().find(|l| l.name == "shin_l").unwrap();
    let (th_l_id, sh_l_id) = (th_l.id, sh_l.id);
    let (th_l_rest_rot, sh_l_rest_pos) = (th_l.rest_world.rot, sh_l.rest_world.pos);

    // Hand-built clip: pelvis + thighs bob up 2 cm (hips follow rigidly), feet
    // frozen at rest -> the lock must bend the knees to re-ground the feet.
    let mut clip = Clip::new("idle_lower", 1.0, 30.0, true);
    let nf = clip.num_frames();
    let bob = |fi: usize| 0.02 * (std::f64::consts::PI * fi as f64 / (nf - 1) as f64).sin();
    clip.link_tracks = rig
        .links
        .iter()
        .map(|l| LinkTrack {
            link_id: l.id,
            link_name: l.name.clone(),
            positions: vec![l.rest_world.pos; nf],
            rotations: vec![l.rest_world.rot; nf],
            scales: vec![l.rest_world.scale; nf],
        })
        .collect();
    let bobbed: Vec<(LinkId, f64)> = rig
        .links
        .iter()
        .filter(|l| matches!(l.name.as_str(), "pelvis" | "thigh_l" | "thigh_r"))
        .map(|l| (l.id, l.rest_world.pos.z))
        .collect();
    for fi in 0..nf {
        let b = bob(fi);
        for (id, rest_z) in &bobbed {
            let tr = clip.link_tracks.iter_mut().find(|t| t.link_id == *id).unwrap();
            tr.positions[fi].z = rest_z + b;
        }
    }
    apply_foot_lock_3d(&rig, &mut clip, 0.12);

    let tr_th = clip.link_tracks.iter().find(|t| t.link_id == th_l_id).unwrap();
    let tr_sh = clip.link_tracks.iter().find(|t| t.link_id == sh_l_id).unwrap();
    let max_rot = tr_th.rotations.iter().map(|q| quat_angle(*q, th_l_rest_rot)).fold(0.0_f64, f64::max);
    let max_pos = tr_sh.positions.iter().map(|p| (*p - sh_l_rest_pos).length()).fold(0.0_f64, f64::max);
    assert!(max_rot > 1e-3, "foot lock no-op on lowercase rig: thigh_l rot delta {max_rot:.6} rad");
    assert!(max_pos > 1e-3, "foot lock no-op on lowercase rig: shin_l pos delta {max_pos:.6} m");

    // Integration: `idle_breathe` (which chains foot lock + polish internally) must
    // likewise keep the legs IK'd on the lowercase rig instead of leaving them at
    // rest while the chest breathes.
    let idle = generate_idle_breathe_3d(&rig, "idle_lower_int", 2.0, 30.0, 1.0);
    let tr_idle = idle.link_tracks.iter().find(|t| t.link_id == th_l_id).unwrap();
    let max_idle = tr_idle.rotations.iter().map(|q| quat_angle(*q, th_l_rest_rot)).fold(0.0_f64, f64::max);
    assert!(max_idle > 5e-4, "idle breathe leg IK missing on lowercase rig: {max_idle:.6} rad");
}

#[test]
fn dsl_end_to_end_biped_walk_cycle_and_transition() {
    let script = r#"
units("m")
hero = biped_rig("hero", res=32, stiffness=0.5, cor=true, mode="cor")
walk = animate(hero, fps=30, loop=true, name="walk")
  | walk_cycle(stride=0.90, speed=1.20, step_height=0.11, lean=0.09, bounce=0.03)
  | lint(swept_collision=false, foot_slide=true, skin_collapse=true, loop_closure=true)
"#;
    let mut engine = BoneDryEngine::new();
    let out = engine.eval_script(script, false, &[], None).expect("biped DSL eval failed");
    assert!(out.links >= 14);
    assert!(out.clip_frames.unwrap_or(0) >= 20);
}
