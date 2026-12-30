use bonedry_bind::build_biped_2d;
use bonedry_core::{Clip2D, LinkTrack2D, Rig2D, Vec2};
use bonedry_motion::{
    apply_foot_lock_2d, apply_squash_stretch_2d, generate_idle_breathe_2d,
    generate_jump_cycle_2d, generate_walk_cycle_2d, rollout_rig2d_policy, spring_decay_vec2,
    transition_inertial_quintic_2d, PolicyLayer, PolicyMetadata, PolicyMlp, RigRl2DEnv,
    RigRl2DSpec, WalkCycle2DConfig,
};

#[test]
fn apply_foot_lock_2d_bites_on_lowercase_rig() {
    // Pre-patch, `apply_foot_lock_2d` looked up `thigh_L`/`shin_L`/`foot_L` with
    // exact case-sensitive names: on a lowercase rig (`thigh_l`) the pass was a
    // silent no-op (thigh angle tracks frozen at rest, delta == 0). The
    // case-insensitive fallback must make the lock re-solve the legs.
    let mut rig = build_biped_2d("lower_2d", "side");
    for l in &mut rig.links {
        match l.name.as_str() {
            "thigh_L" => l.name = "thigh_l".into(),
            "shin_L" => l.name = "shin_l".into(),
            "foot_L" => l.name = "foot_l".into(),
            "thigh_R" => l.name = "thigh_r".into(),
            "shin_R" => l.name = "shin_r".into(),
            "foot_R" => l.name = "foot_r".into(),
            _ => {}
        }
    }
    let th_l_id = rig.links.iter().find(|l| l.name == "thigh_l").unwrap().id;
    let sh_l_id = rig.links.iter().find(|l| l.name == "shin_l").unwrap().id;
    let th_l_rest_ang = rig.links[th_l_id.0].rest_world.rot.angle();
    let sh_l_rest_pos = rig.links[sh_l_id.0].rest_world.pos;

    // Hand-built clip: pelvis + thighs bob up 1.2 cm (hips follow rigidly), feet
    // frozen at rest -> the lock must bend the knees to re-ground the feet.
    let mut clip = Clip2D::new("idle_lower_2d", 1.0, 30.0, true);
    let nf = clip.num_frames();
    let bob = |fi: usize| 0.012 * (std::f64::consts::PI * fi as f64 / (nf - 1) as f64).sin();
    clip.link_tracks = rig
        .links
        .iter()
        .map(|l| LinkTrack2D {
            link_id: l.id,
            link_name: l.name.clone(),
            positions: vec![l.rest_world.pos; nf],
            angles: vec![l.rest_world.rot.angle(); nf],
            scales: vec![Vec2::ONE; nf],
            shears: vec![Vec2::ZERO; nf],
        })
        .collect();
    let bobbed: Vec<(usize, f64)> = rig
        .links
        .iter()
        .enumerate()
        .filter(|(_, l)| matches!(l.name.as_str(), "pelvis" | "thigh_l" | "thigh_r"))
        .map(|(i, l)| (i, l.rest_world.pos.y))
        .collect();
    for fi in 0..nf {
        let b = bob(fi);
        for (i, rest_y) in &bobbed {
            clip.link_tracks[*i].positions[fi].y = rest_y + b;
        }
    }
    apply_foot_lock_2d(&rig, &mut clip, 0.12);

    let tr_th = &clip.link_tracks[th_l_id.0];
    let tr_sh = &clip.link_tracks[sh_l_id.0];
    let max_ang = tr_th.angles.iter().map(|a| (a - th_l_rest_ang).abs()).fold(0.0_f64, f64::max);
    let max_pos = tr_sh.positions.iter().map(|p| (*p - sh_l_rest_pos).length()).fold(0.0_f64, f64::max);
    assert!(max_ang > 1e-3, "foot lock no-op on lowercase rig: thigh_l angle delta {max_ang:.6} rad");
    assert!(max_pos > 1e-3, "foot lock no-op on lowercase rig: shin_l pos delta {max_pos:.6} m");

    // Integration: `idle_breathe` (which chains foot lock internally) must
    // likewise keep the legs IK'd on the lowercase rig instead of leaving them at
    // rest while the torso breathes.
    let idle = generate_idle_breathe_2d(&rig, "idle_lower_2d_int", 2.0, 30.0, 1.0);
    let tr_idle = idle.link_tracks.iter().find(|t| t.link_id == th_l_id).unwrap();
    let max_idle = tr_idle.angles.iter().map(|a| (a - th_l_rest_ang).abs()).fold(0.0_f64, f64::max);
    assert!(max_idle > 5e-4, "idle breathe leg IK missing on lowercase rig: {max_idle:.6} rad");
}

#[test]
fn holden_2d_spring_semigroup_invariance() {
    let x0 = Vec2::new(1.4, -0.75);
    let v0 = Vec2::new(-2.1, 3.2);
    let hl = 0.08;
    let total_dt = 0.12;

    let (x_one, v_one) = spring_decay_vec2(x0, v0, hl, total_dt);
    let mut x_sub = x0;
    let mut v_sub = v0;
    for dt in [0.01, 0.03, 0.025, 0.055] {
        let (nx, nv) = spring_decay_vec2(x_sub, v_sub, hl, dt);
        x_sub = nx;
        v_sub = nv;
    }
    assert!(x_one.distance(x_sub) < 1e-11);
    assert!(v_one.distance(v_sub) < 1e-10);
}

#[test]
fn walk_cycle_2d_squash_and_bollo_transition() {
    let rig = build_biped_2d("hero", "side");
    let mut walk = generate_walk_cycle_2d(
        &rig,
        "walk",
        1.0,
        30.0,
        true,
        &WalkCycle2DConfig::default(),
    );
    assert_eq!(walk.num_frames(), 31);

    // Loop closure on pelvis
    let pelvis_tr = walk.link_tracks.iter().find(|t| t.link_name == "pelvis").unwrap();
    assert!(pelvis_tr.positions[0].distance(*pelvis_tr.positions.last().unwrap()) < 1e-3);

    // Area-preserving squash & stretch
    let torso_id = rig.link_id("torso").unwrap();
    apply_squash_stretch_2d(&rig, &mut walk, &[torso_id], 0.15);
    let torso_tr = walk.link_tracks.iter().find(|t| t.link_id == torso_id).unwrap();
    for s in &torso_tr.scales {
        assert!((s.x * s.y - 1.0).abs() < 1e-9, "squash-stretch must conserve 2D area");
    }

    // Bollo quintic transition walk -> jump
    let jump = generate_jump_cycle_2d(&rig, "jump", 0.9, 30.0, 0.6);
    let blended = transition_inertial_quintic_2d(&walk, &jump, "walk_to_jump", 0.25);
    assert!(blended.duration > 1.8);
    assert!(blended.link_tracks.iter().all(|tr| tr.positions.iter().all(|p| p.is_finite())));
}

#[test]
fn rig_rl_2d_env_and_pure_rust_mlp_rollout() {
    let mut rig = Rig2D::new("rl_arm_2d");
    let b0 = rig.add_bone_world("base", None, Vec2::ZERO, Vec2::new(0.0, 0.1), 0, None);
    let b1 = rig.add_bone_world("l1", Some(b0), Vec2::new(0.0, 0.1), Vec2::new(0.4, 0.1), 0, None);
    let b2 = rig.add_bone_world("l2", Some(b1), Vec2::new(0.4, 0.1), Vec2::new(0.8, 0.1), 0, None);

    let spec = RigRl2DSpec::from_rig(&rig, Some(b2));
    assert_eq!(spec.act_dim(), 2);
    let mut env = RigRl2DEnv::new(spec.clone(), 42);
    let mut obs = vec![0.0f32; spec.obs_dim()];
    env.write_obs(&mut obs);
    let (rew, done) = env.step(&[0.5, -0.3]);
    assert!(rew.is_finite() && !done);

    let policy = PolicyMlp {
        format: "bonedry-policy-v1".into(),
        obs_dim: spec.obs_dim(),
        act_dim: spec.act_dim(),
        obs_mean: vec![0.0; spec.obs_dim()],
        obs_std: vec![1.0; spec.obs_dim()],
        layers: vec![PolicyLayer {
            in_dim: spec.obs_dim(),
            out_dim: spec.act_dim(),
            weights: vec![0.05; spec.obs_dim() * spec.act_dim()],
            bias: vec![0.0; spec.act_dim()],
            activation: "tanh".into(),
        }],
        metadata: PolicyMetadata {
            trainer: "test".into(),
            env_name: "rl_arm_2d".into(),
            task: "reach".into(),
            end_effector: "l2".into(),
            joint_names: vec!["j_l1".into(), "j_l2".into()],
            ..PolicyMetadata::default()
        },
    };
    let clip = rollout_rig2d_policy(
        &rig,
        &policy,
        "rl_2d",
        1.0,
        30.0,
        42,
        Some(b2),
        &[Vec2::new(0.5, 0.5)],
    );
    assert_eq!(clip.num_frames(), 31);
}
