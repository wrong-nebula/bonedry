//! Gamedev Animation & Rigging IR: Attachment Sockets, Gameplay Events, Hitbox/Hurtbox/I-Frame
//! Windows, 2D Slot Swaps, Weapon Smear Arcs, and Root Motion modes.

use crate::d2::math::Vec2;
use crate::math::{Quat, Vec3};
use crate::rig::LinkId;
use serde::{Deserialize, Serialize};

/// Attachment socket on a 3D [`crate::RigGraph`] (UE5 Socket / Godot BoneAttachment3D / Unity Transform).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Socket3D {
    pub name: String,
    pub parent: LinkId,
    pub local_offset: Vec3,
    pub local_rot: Quat,
    pub scale: Vec3,
}

/// Attachment socket on a 2D [`crate::Rig2D`] (Spine slot / Godot Marker2D / Unity Transform).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Socket2D {
    pub name: String,
    pub parent: LinkId,
    pub local_offset: Vec2,
    /// Local CCW orientation offset in radians.
    pub local_angle: f64,
    pub scale: Vec2,
}

/// Frame-accurate gameplay cue event (footstep SFX, VFX spawn, weapon trail, cancel window).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimEvent {
    pub time: f64,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
}

/// Gameplay collision window kind for combat animations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HitboxKind {
    #[default]
    Hitbox,
    Hurtbox,
    IFrame,
}

/// Active 3D combat hitbox / hurtbox / i-frame window bound to a rig bone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HitboxWindow3D {
    pub name: String,
    pub bone: LinkId,
    pub start_time: f64,
    pub end_time: f64,
    pub local_offset: Vec3,
    pub radius: f64,
    pub damage: f64,
    pub kind: HitboxKind,
}

/// Active 2D combat hitbox / hurtbox / i-frame window bound to a 2D rig bone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HitboxWindow2D {
    pub name: String,
    pub bone: LinkId,
    pub start_time: f64,
    pub end_time: f64,
    pub local_offset: Vec2,
    pub radius: f64,
    pub damage: f64,
    pub kind: HitboxKind,
}

/// Keyed 2D slot attachment swap (eye blink, fist/open hand, facial expression, weapon swap).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotSwap2D {
    pub time: f64,
    pub slot: String,
    pub attachment: String,
}

/// Procedural weapon/limb motion-smear ribbon swept across `[start_time, end_time]` in 2D.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmearArc2D {
    pub name: String,
    pub bone: LinkId,
    pub start_time: f64,
    pub end_time: f64,
    pub base_local: Vec2,
    pub tip_local: Vec2,
    pub color: [f32; 4],
}

/// Procedural weapon/limb motion-smear ribbon swept across `[start_time, end_time]` in 3D.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmearArc3D {
    pub name: String,
    pub bone: LinkId,
    pub start_time: f64,
    pub end_time: f64,
    pub base_local: Vec3,
    pub tip_local: Vec3,
    pub color: [f32; 4],
}

/// Root-motion baking strategy for game character controllers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RootMotionMode {
    #[default]
    None,
    /// Zero horizontal root drift while preserving vertical bounce/bob.
    InPlace,
    /// Bake world-space travel displacement (`declared_speed_mps`) cleanly onto the root track.
    Extract,
}
