//! 3D Action-Game Traversal & Quadruped Locomotion Suite:
//! `jump_arc`, `dodge_roll`, `crouch_walk`, `strafe_pack` (4/8-way blendspace), and `quadruped_gait`.

use crate::locomotion::{generate_walk_cycle, StrideWheelConfig};
use bonedry_core::{
    AnimEvent, Clip, HitboxKind, HitboxWindow3D, LinkId, LinkTrack, Quat, RigGraph, Transform, Vec3,
};
use std::collections::HashMap;
use std::f64::consts::PI;

#[inline]
fn smoothstep5(t: f64) -> f64 {
    let x = t.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

fn eval_tree_world_3d(rig: &RigGraph, deltas: &HashMap<LinkId, (Vec3, Quat)>) -> Vec<Transform> {
    let n = rig.links.len();
    let mut parent_of: Vec<Option<LinkId>> = vec![None; n];
    for j in &rig.joints {
        if !j.is_loop_closure {
            parent_of[j.child.0] = Some(j.parent);
        }
    }
    let mut world = vec![Transform::IDENTITY; n];
    let mut done = vec![false; n];
    fn solve(
        id: LinkId,
        rig: &RigGraph,
        parent_of: &[Option<LinkId>],
        deltas: &HashMap<LinkId, (Vec3, Quat)>,
        world: &mut [Transform],
        done: &mut [bool],
    ) {
        if done[id.0] {
            return;
        }
        let (dp, dr) = deltas.get(&id).copied().unwrap_or((Vec3::ZERO, Quat::IDENTITY));
        let rest = rig.links[id.0].rest_world;
        let tf = if let Some(pid) = parent_of[id.0] {
            solve(pid, rig, parent_of, deltas, world, done);
            let p_rest = rig.links[pid.0].rest_world;
            let rel_rest = p_rest.inverse_rigid().compose(&rest);
            let rel = Transform {
                pos: rel_rest.pos + dp,
                rot: dr.mul(rel_rest.rot).normalize(),
                scale: rel_rest.scale,
            };
            world[pid.0].compose(&rel)
        } else {
            Transform {
                pos: rest.pos + dp,
                rot: dr.mul(rest.rot).normalize(),
                scale: rest.scale,
            }
        };
        world[id.0] = tf;
        done[id.0] = true;
    }
    for i in 0..n {
        solve(LinkId(i), rig, &parent_of, deltas, &mut world, &mut done);
    }
    world
}

fn ground_clamp_3d(rig: &RigGraph, poses: &mut [Transform]) {
    let mut lift = 0.0_f64;
    for l in &rig.links {
        if l.name.contains("foot") || l.name.contains("shin") || l.tags.iter().any(|t| t.contains("foot")) {
            let rest_z = l.rest_world.pos.z;
            let cur_z = poses[l.id.0].pos.z;
            if cur_z < rest_z {
                lift = lift.max(rest_z - cur_z);
            }
        }
    }
    if lift > 0.0 {
        for p in poses.iter_mut() {
            p.pos.z += lift;
        }
    }
}

fn init_tracks(rig: &RigGraph, n: usize) -> Vec<LinkTrack> {
    rig.links
        .iter()
        .map(|l| LinkTrack {
            link_id: l.id,
            link_name: l.name.clone(),
            positions: Vec::with_capacity(n),
            rotations: Vec::with_capacity(n),
            scales: Vec::with_capacity(n),
        })
        .collect()
}

fn push_poses(tracks: &mut [LinkTrack], poses: &[Transform]) {
    for (tr, tf) in tracks.iter_mut().zip(poses.iter()) {
        tr.positions.push(tf.pos);
        tr.rotations.push(tf.rot);
        tr.scales.push(tf.scale);
    }
}

/// 4-phase 3D Jump Arc: anticipation crouch → explosive takeoff → airborne parabolic tuck → knee-absorbing land.
#[must_use]
pub fn generate_jump_arc_3d(
    rig: &RigGraph,
    name: impl Into<String>,
    duration: f64,
    fps: f64,
    height: f64,
    forward_dist: f64,
) -> Clip {
    let dur = duration.max(0.55);
    let h = height.clamp(0.15, 2.5);
    let mut clip = Clip::new(name, dur, fps, false);
    let n = clip.num_frames();
    let mut tracks = init_tracks(rig, n);

    let pelvis = rig.link_id("pelvis").unwrap_or(rig.root);
    let spine = rig.link_id("spine");
    let chest = rig.link_id("chest");
    let thigh_l = rig.link_id("thigh_L");
    let shin_l = rig.link_id("shin_L");
    let thigh_r = rig.link_id("thigh_R");
    let shin_r = rig.link_id("shin_R");
    let arm_l = rig.link_id("upper_arm_L");
    let arm_r = rig.link_id("upper_arm_R");

    let t_takeoff = 0.22;
    let t_land = 0.76;

    for fi in 0..n {
        let u = (fi as f64) / ((n - 1).max(1) as f64);
        let (dz, dx, crouch, tuck, arm_raise) = if u < t_takeoff {
            let k = smoothstep5(u / t_takeoff);
            let dip = (PI * k).sin();
            (-0.12 * dip, 0.04 * k * forward_dist, dip, 0.0, -0.5 * dip)
        } else if u < t_land {
            let s = (u - t_takeoff) / (t_land - t_takeoff);
            let parab = 4.0 * s * (1.0 - s); // 0 -> 1 -> 0
            let dx = forward_dist * (0.04 + 0.90 * s);
            (h * parab, dx, 0.0, parab, 1.15 * parab + 0.25)
        } else {
            let s = (u - t_land) / (1.0 - t_land);
            let absorb = (PI * s).sin();
            let dx = forward_dist * (0.94 + 0.06 * smoothstep5(s));
            (-0.14 * absorb, dx, absorb, 0.0, 0.25 * (1.0 - s))
        };

        let mut d: HashMap<LinkId, (Vec3, Quat)> = HashMap::new();
        d.insert(
            pelvis,
            (
                Vec3::new(dx, 0.0, dz),
                Quat::from_axis_angle(Vec3::Y, 0.16 * crouch - 0.10 * tuck),
            ),
        );
        if let Some(s) = spine {
            d.insert(s, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.14 * crouch - 0.06 * tuck)));
        }
        if let Some(c) = chest {
            d.insert(c, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.10 * crouch)));
        }
        let knee_bend = 0.85 * crouch + 0.95 * tuck;
        if let Some(tl) = thigh_l {
            d.insert(tl, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -0.58 * knee_bend)));
        }
        if let Some(sl) = shin_l {
            d.insert(sl, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.95 * knee_bend)));
        }
        if let Some(tr) = thigh_r {
            d.insert(tr, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -0.45 * knee_bend - 0.18 * tuck)));
        }
        if let Some(sr) = shin_r {
            d.insert(sr, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.85 * knee_bend + 0.20 * tuck)));
        }
        if let Some(al) = arm_l {
            d.insert(al, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -arm_raise)));
        }
        if let Some(ar) = arm_r {
            d.insert(ar, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -arm_raise)));
        }

        let mut poses = eval_tree_world_3d(rig, &d);
        if u < t_takeoff || u >= t_land {
            ground_clamp_3d(rig, &mut poses);
        }
        push_poses(&mut tracks, &poses);
    }

    clip.link_tracks = tracks;
    clip.events.push(AnimEvent {
        time: dur * t_takeoff,
        name: "sfx_jump".into(),
        value: None,
    });
    clip.events.push(AnimEvent {
        time: dur * t_land,
        name: "sfx_land".into(),
        value: None,
    });
    clip
}

/// 3D Combat Dodge Roll with 360° tuck pitch roll along `dir` and automatic i-frame window.
#[must_use]
pub fn generate_dodge_roll_3d(
    rig: &RigGraph,
    name: impl Into<String>,
    duration: f64,
    fps: f64,
    dir: Vec3,
    distance: f64,
) -> Clip {
    let dur = duration.max(0.45);
    let dist = distance.clamp(0.4, 3.5);
    let d_xy = Vec3::new(dir.x, dir.y, 0.0).normalize_or_zero();
    let dir_u = if d_xy.length_sq() > 1e-6 { d_xy } else { Vec3::X };
    let roll_axis = Vec3::Z.cross(dir_u).normalize_or_zero();
    let roll_axis = if roll_axis.length_sq() > 1e-6 { roll_axis } else { Vec3::Y };

    let mut clip = Clip::new(name, dur, fps, false);
    let n = clip.num_frames();
    let mut tracks = init_tracks(rig, n);

    let pelvis = rig.link_id("pelvis").unwrap_or(rig.root);
    let spine = rig.link_id("spine");
    let chest = rig.link_id("chest");
    let head = rig.link_id("head");
    let thigh_l = rig.link_id("thigh_L");
    let shin_l = rig.link_id("shin_L");
    let thigh_r = rig.link_id("thigh_R");
    let shin_r = rig.link_id("shin_R");

    for fi in 0..n {
        let u = (fi as f64) / ((n - 1).max(1) as f64);
        let travel = smoothstep5(u) * dist;
        let tuck = (PI * u).sin(); // 0 at start/end, 1 at mid-roll
        let roll_angle = if u < 0.14 {
            0.0
        } else if u > 0.86 {
            2.0 * PI
        } else {
            2.0 * PI * smoothstep5((u - 0.14) / 0.72)
        };
        let mut d: HashMap<LinkId, (Vec3, Quat)> = HashMap::new();
        d.insert(
            pelvis,
            (
                dir_u * travel + Vec3::new(0.0, 0.0, -0.32 * tuck),
                Quat::from_axis_angle(roll_axis, roll_angle),
            ),
        );
        if let Some(s) = spine {
            d.insert(s, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.55 * tuck)));
        }
        if let Some(c) = chest {
            d.insert(c, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.50 * tuck)));
        }
        if let Some(h) = head {
            d.insert(h, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.45 * tuck)));
        }
        for tid in [thigh_l, thigh_r].into_iter().flatten() {
            d.insert(tid, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -1.15 * tuck)));
        }
        for sid in [shin_l, shin_r].into_iter().flatten() {
            d.insert(sid, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 1.55 * tuck)));
        }
        let mut poses = eval_tree_world_3d(rig, &d);
        ground_clamp_3d(rig, &mut poses);
        push_poses(&mut tracks, &poses);
    }

    clip.link_tracks = tracks;
    clip.events.push(AnimEvent {
        time: dur * 0.12,
        name: "sfx_roll".into(),
        value: None,
    });
    clip.hitboxes.push(HitboxWindow3D {
        name: "dodge_iframes".into(),
        bone: pelvis,
        start_time: dur * 0.12,
        end_time: dur * 0.78,
        local_offset: Vec3::ZERO,
        radius: 0.32,
        damage: 0.0,
        kind: HitboxKind::IFrame,
    });
    clip
}

/// 3D Stealth Crouch-Walk Cycle with lowered pelvis and bent knees.
#[must_use]
pub fn generate_crouch_walk_3d(
    rig: &RigGraph,
    name: impl Into<String>,
    fps: f64,
    speed: f64,
    stride: f64,
) -> Clip {
    let mut clip = generate_walk_cycle(
        rig,
        name,
        fps,
        &StrideWheelConfig {
            speed_mps: speed.clamp(0.4, 1.4),
            stride_length_m: stride.clamp(0.35, 0.85),
            step_height_m: 0.07,
            bounce_m: 0.015,
            lean_gain: 0.24,
            arm_swing_rad: 0.26,
            ..StrideWheelConfig::default()
        },
    );
    // Lower upper body smoothly into a stealth crouch while keeping feet on floor
    let drop = 0.16;
    for tr in &mut clip.link_tracks {
        if !tr.link_name.contains("foot") {
            let factor = if tr.link_name.contains("shin") { 0.45 } else { 1.0 };
            for p in &mut tr.positions {
                p.z = (p.z - drop * factor).max(0.04);
            }
        }
    }
    clip.events.push(AnimEvent {
        time: clip.duration * 0.25,
        name: "footstep_stealth_L".into(),
        value: None,
    });
    clip.events.push(AnimEvent {
        time: clip.duration * 0.75,
        name: "footstep_stealth_R".into(),
        value: None,
    });
    clip
}

/// Generate a 4-way (`fwd`, `back`, `left`, `right`) or 8-way directional 3D strafe locomotion pack.
#[must_use]
pub fn generate_strafe_pack_3d(
    rig: &RigGraph,
    base_name: impl Into<String>,
    fps: f64,
    speed: f64,
    stride: f64,
    eight_way: bool,
) -> Clip {
    let base = base_name.into();
    let dirs: &[(&str, f64)] = if eight_way {
        &[
            ("fwd", 0.0),
            ("fwd_right", -45.0),
            ("right", -90.0),
            ("back_right", -135.0),
            ("back", 180.0),
            ("back_left", 135.0),
            ("left", 90.0),
            ("fwd_left", 45.0),
        ]
    } else {
        &[("fwd", 0.0), ("back", 180.0), ("left", 90.0), ("right", -90.0)]
    };

    let make_dir = |suffix: &str, deg: f64| -> Clip {
        let mut c = generate_walk_cycle(
            rig,
            format!("{base}_{suffix}"),
            fps,
            &StrideWheelConfig {
                speed_mps: speed.clamp(0.8, 3.2),
                stride_length_m: stride.clamp(0.5, 1.2),
                ..StrideWheelConfig::default()
            },
        );
        // Rotate lower-body travel yaw while counter-rotating chest/head forward to face target!
        let yaw = deg.to_radians();
        if yaw.abs() > 1e-4 {
            let q_leg = Quat::from_axis_angle(Vec3::Z, yaw * 0.35);
            let q_upper = Quat::from_axis_angle(Vec3::Z, -yaw * 0.20);
            for tr in &mut c.link_tracks {
                let q = if tr.link_name.contains("thigh")
                    || tr.link_name.contains("shin")
                    || tr.link_name.contains("foot")
                {
                    q_leg
                } else if tr.link_name.contains("chest") || tr.link_name.contains("head") {
                    q_upper
                } else {
                    Quat::IDENTITY
                };
                if q != Quat::IDENTITY {
                    for r in &mut tr.rotations {
                        *r = q.mul(*r).normalize();
                    }
                }
            }
        }
        c
    };

    let mut primary = make_dir(dirs[0].0, dirs[0].1);
    for &(suf, deg) in &dirs[1..] {
        primary.packed_clips.push(make_dir(suf, deg));
    }
    primary
}

/// Generate a looping 3D Quadruped `trot` (diagonal pairs) or `gallop` (rotary bounding) gait clip.
#[must_use]
pub fn generate_quadruped_gait_3d(
    rig: &RigGraph,
    name: impl Into<String>,
    duration: f64,
    fps: f64,
    gait: &str,
    speed: f64,
) -> Clip {
    let is_gallop = gait.eq_ignore_ascii_case("gallop") || gait.eq_ignore_ascii_case("run");
    let dur = duration.max(if is_gallop { 0.45 } else { 0.65 });
    let mut clip = Clip::new(name, dur, fps, true);
    clip.declared_speed_mps = Some(speed.max(if is_gallop { 4.2 } else { 2.0 }));
    let n = clip.num_frames();
    let mut tracks = init_tracks(rig, n);

    let pelvis = rig.link_id("pelvis").unwrap_or(rig.root);
    let spine = rig.link_id("spine");
    let chest = rig.link_id("chest");
    let neck = rig.link_id("neck");
    let head = rig.link_id("head");
    let tail1 = rig.link_id("tail_1");
    let tail2 = rig.link_id("tail_2");

    // Leg phase offsets in [0, 1):
    // Trot: diagonal pairs (FL+BR = 0.0, FR+BL = 0.5)
    // Gallop: rotary lead sequence (BL=0.0, BR=0.18, FL=0.52, FR=0.70)
    let legs: [(&str, &str, f64); 4] = if is_gallop {
        [
            ("thigh_BL", "shin_BL", 0.00),
            ("thigh_BR", "shin_BR", 0.18),
            ("thigh_FL", "shin_FL", 0.52),
            ("thigh_FR", "shin_FR", 0.70),
        ]
    } else {
        [
            ("thigh_FL", "shin_FL", 0.00),
            ("thigh_BR", "shin_BR", 0.00),
            ("thigh_FR", "shin_FR", 0.50),
            ("thigh_BL", "shin_BL", 0.50),
        ]
    };

    let amp = if is_gallop { 0.72 } else { 0.44 };
    let bounce = if is_gallop { 0.10 } else { 0.035 };

    for fi in 0..n {
        let u = (fi as f64) / ((n - 1).max(1) as f64);
        let th = 2.0 * PI * u;
        let spine_pitch = if is_gallop { 0.24 * th.sin() } else { 0.05 * (2.0 * th).sin() };
        let body_z = if is_gallop { bounce * th.cos() } else { bounce * (2.0 * th).sin() };

        let mut d: HashMap<LinkId, (Vec3, Quat)> = HashMap::new();
        d.insert(
            pelvis,
            (
                Vec3::new(0.0, 0.0, body_z),
                Quat::from_axis_angle(Vec3::Y, -spine_pitch * 0.5),
            ),
        );
        if let Some(s) = spine {
            d.insert(s, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, spine_pitch)));
        }
        if let Some(c) = chest {
            d.insert(c, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, spine_pitch * 0.65)));
        }
        if let Some(nk) = neck {
            d.insert(nk, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -spine_pitch * 0.85)));
        }
        if let Some(hd) = head {
            d.insert(hd, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -spine_pitch * 0.35)));
        }
        if let Some(t1) = tail1 {
            d.insert(t1, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -0.35 * (th - 0.6).sin())));
        }
        if let Some(t2) = tail2 {
            d.insert(t2, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, -0.45 * (th - 1.2).sin())));
        }

        for &(th_name, sh_name, ph) in &legs {
            let p = 2.0 * PI * (u + ph);
            let swing = amp * p.sin();
            // Smooth C-infinity knee lift avoids derivative kinks at loop seams!
            let lift = 0.5 * (1.0 + p.cos());
            let lift_smooth = lift * lift;
            if let Some(tid) = rig.link_id(th_name) {
                d.insert(tid, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, swing)));
            }
            if let Some(sid) = rig.link_id(sh_name) {
                d.insert(sid, (Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.72 * lift_smooth)));
            }
        }

        let mut poses = eval_tree_world_3d(rig, &d);
        ground_clamp_3d(rig, &mut poses);
        push_poses(&mut tracks, &poses);
    }

    clip.link_tracks = tracks;
    clip.events.push(AnimEvent {
        time: dur * 0.25,
        name: "footstep_front".into(),
        value: Some(gait.to_string()),
    });
    clip.events.push(AnimEvent {
        time: dur * 0.75,
        name: "footstep_back".into(),
        value: Some(gait.to_string()),
    });
    clip
}
