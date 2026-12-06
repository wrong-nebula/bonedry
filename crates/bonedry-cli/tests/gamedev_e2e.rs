use bonedry_cli::BoneDryEngine;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn parse_glb_json(glb: &[u8]) -> serde_json::Value {
    assert!(glb.len() > 20 && &glb[0..4] == b"glTF");
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&glb[20..20 + json_len]).expect("valid glTF JSON chunk")
}

#[test]
fn gamedev_2d_character_pack_multiclip_exports() {
    let script = std::fs::read_to_string(repo_root().join("examples/gamedev_2d_character_pack.bd"))
        .expect("read gamedev_2d_character_pack.bd");
    let mut engine = BoneDryEngine::new();
    engine.memory_only = true;
    let outs = vec![
        PathBuf::from("hero.spine.json"),
        PathBuf::from("hero.godot2d.tscn"),
        PathBuf::from("hero.unity2d.json"),
        PathBuf::from("hero.png"),
        PathBuf::from("hero.anim.svg"),
    ];
    let out = engine
        .eval_script(&script, true, &outs, None)
        .expect("strict eval gamedev_2d_character_pack.bd");
    assert!(out.links >= 13);

    let arts = engine.take_captured_outputs();
    assert_eq!(arts.len(), 5);

    let find_art = |suffix: &str| -> &[u8] {
        &arts
            .iter()
            .find(|a| a.path.to_string_lossy().ends_with(suffix))
            .unwrap_or_else(|| panic!("missing artifact ending with '{suffix}'"))
            .bytes
    };

    // 1. Spine 4.2 JSON: 4 animations, socket bone, events, slot swap, cloth deform
    let spine_bytes = find_art(".spine.json");
    let spine: serde_json::Value = serde_json::from_slice(spine_bytes).unwrap();
    let anims = spine["animations"].as_object().unwrap();
    assert_eq!(anims.len(), 4, "expected 4 packed clips in Spine JSON");
    for clip_name in ["slash_attack", "idle", "walk", "run"] {
        assert!(anims.contains_key(clip_name), "missing Spine clip '{clip_name}'");
    }
    assert!(
        spine["bones"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["name"] == "socket_weapon_R"),
        "missing socket_weapon_R bone in Spine JSON"
    );
    assert!(
        spine["events"].as_object().map(|m| !m.is_empty()).unwrap_or(false),
        "expected Spine event definitions"
    );
    assert!(
        anims["slash_attack"]["events"].as_array().map(|a| !a.is_empty()).unwrap_or(false),
        "expected slash_attack events timeline in Spine JSON"
    );
    assert!(
        anims["slash_attack"]["slots"]["slot_head"]["attachment"]
            .as_array()
            .map(|a| !a.is_empty())
            .unwrap_or(false),
        "expected slot_head attachment swap timeline in Spine JSON"
    );

    // 2. Godot 4 2D scene: 4 Animation sub-resources, Marker2D socket, Area2D hitbox, method call event track
    let godot = String::from_utf8(find_art(".godot2d.tscn").to_vec()).unwrap();
    assert!(godot.contains("type=\"Marker2D\""), "expected Marker2D socket in Godot 2D");
    assert!(godot.contains("name=\"socket_weapon_R\""), "expected socket_weapon_R in Godot 2D");
    assert!(godot.contains("type=\"Area2D\""), "expected Area2D hitbox in Godot 2D");
    assert!(godot.contains("monitoring"), "expected Area2D monitoring track in Godot 2D");
    assert!(godot.contains("on_bonedry_event"), "expected on_bonedry_event method track in Godot 2D");
    assert!(godot.contains("\"slash_attack\": SubResource("));
    assert!(godot.contains("\"idle\": SubResource("));
    assert!(godot.contains("\"walk\": SubResource("));
    assert!(godot.contains("\"run\": SubResource("));

    // 3. Unity 2D JSON: sockets + 4 clips
    let unity: serde_json::Value = serde_json::from_slice(find_art(".unity2d.json")).unwrap();
    assert_eq!(unity["clips"].as_array().unwrap().len(), 4);
    assert_eq!(unity["sockets"].as_array().unwrap().len(), 1);

    // 4. PNG & anim.svg non-empty
    assert!(find_art(".png").len() > 4000);
    assert!(find_art(".anim.svg").len() > 2000);
}

#[test]
fn gamedev_3d_combat_hero_multiclip_glb_and_usda() {
    let script = std::fs::read_to_string(repo_root().join("examples/gamedev_3d_combat_hero.bd"))
        .expect("read gamedev_3d_combat_hero.bd");
    let mut engine = BoneDryEngine::new();
    engine.memory_only = true;
    let outs = vec![
        PathBuf::from("hero3d.glb"),
        PathBuf::from("hero3d.usda"),
        PathBuf::from("hero3d.png"),
    ];
    let _out = engine
        .eval_script(&script, true, &outs, None)
        .expect("strict eval gamedev_3d_combat_hero.bd");

    let arts = engine.take_captured_outputs();
    let glb_bytes = &arts
        .iter()
        .find(|a| a.path.to_string_lossy().ends_with(".glb"))
        .unwrap()
        .bytes;
    let gltf = parse_glb_json(glb_bytes);

    let anims = gltf["animations"].as_array().unwrap();
    assert_eq!(anims.len(), 3, "expected 3 packed clips in 3D GLB");
    let names: Vec<&str> = anims.iter().map(|a| a["name"].as_str().unwrap()).collect();
    assert_eq!(names, vec!["run_slash", "idle", "hit_react"]);

    assert!(
        gltf["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n["name"] == "SOCKET_weapon_R"),
        "expected SOCKET_weapon_R node in 3D GLB"
    );
    let extras = &anims[0]["extras"]["bonedry"];
    assert!(extras["events"].as_array().map(|a| !a.is_empty()).unwrap_or(false));
    assert!(extras["hitboxes"].as_array().map(|a| !a.is_empty()).unwrap_or(false));

    let png_bytes = &arts
        .iter()
        .find(|a| a.path.to_string_lossy().ends_with(".png"))
        .unwrap()
        .bytes;
    assert!(png_bytes.len() > 4000);
}

#[test]
fn gamedev_props_ropes_mirror_and_root_motion() {
    // 1. 2D rope bridge
    let bridge = std::fs::read_to_string(repo_root().join("examples/gamedev_2d_rope_bridge.bd"))
        .expect("read gamedev_2d_rope_bridge.bd");
    let mut engine = BoneDryEngine::new();
    engine.memory_only = true;
    let res = engine
        .eval_script(&bridge, true, &[PathBuf::from("bridge.png")], None)
        .expect("eval 2D rope bridge");
    assert_eq!(res.links, 12); // anchor_a + 10 segs + anchor_b

    // 2. 3D props (chest, door, rope_3d) + mirror_clip + root_motion
    let script_3d = r#"
chest = prop_chest("loot_chest")
door  = prop_door("tavern_door")
rope  = rope_3d("chain", from=(0, 0, 2.0), to=(1.2, 0, 2.0), segments=6, pin_end=true)

rig = biped_rig("hero", res=24, cor=false)
slash_r = rig | animate(name="slash_r", duration=0.6, fps=30, loop=false) | swing_attack(arm="right")
slash_l = slash_r | mirror_clip(name="slash_l")
run_ip  = rig | animate(name="run_ip", duration=0.7, fps=30, loop=true) | run_cycle(speed=3.0) | root_motion("in_place")
pack    = pack_clips([slash_r, slash_l, run_ip]) | lint(swept_collision=false)
"#;
    let mut eng3 = BoneDryEngine::new();
    eng3.memory_only = true;
    eng3.eval_script(script_3d, true, &[PathBuf::from("pack3d.glb")], None)
        .expect("eval 3D props + mirror + root_motion");
    let arts = eng3.take_captured_outputs();
    let gltf = parse_glb_json(&arts[0].bytes);
    assert_eq!(gltf["animations"].as_array().unwrap().len(), 3);
    assert_eq!(
        gltf["animations"][2]["extras"]["bonedry"]["root_motion"],
        "in_place"
    );

    // 3. 2D props (chest_2d, sign) + mirror_clip + root_motion
    let script_2d = r#"
c = prop_chest_2d("chest2")
s = prop_sign("inn_sign")
hero = biped_2d("h", height=1.7)
sr = hero | animate(name="sr", duration=0.6, fps=30, loop=false) | swing_attack(arm="right")
sl = sr | mirror_clip(name="sl")
ri = hero | animate(name="ri", duration=0.7, fps=30, loop=true) | run_cycle(speed=3.2) | root_motion("extract")
p = pack_clips([sr, sl, ri]) | lint(swept_collision=false)
"#;
    let mut eng2 = BoneDryEngine::new();
    eng2.memory_only = true;
    eng2.eval_script(script_2d, true, &[PathBuf::from("pack2d.spine.json")], None)
        .expect("eval 2D props + mirror + root_motion");
    let arts2 = eng2.take_captured_outputs();
    let spine: serde_json::Value = serde_json::from_slice(&arts2[0].bytes).unwrap();
    assert_eq!(spine["animations"].as_object().unwrap().len(), 3);
}
