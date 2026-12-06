---
name: bonedry
description: Rig, constrain, animate, train/roll out pure-Rust RL policies, lint, preview, and export mechanical assemblies, robotics, organic skinned characters, and procedural foliage in milliseconds using BoneDry (pure-Rust ~1.2 MB Native / ~1.1 MB WASM headless kinematics & RL engine). Use whenever a task involves rigging multi-part .glb assemblies from Forma or Hullyeah (standalone or via the cross-engine Forma Goal Planner `achieve`), closed-loop 4-bar/piston/gear kinematics, Jacobian/FABRIK IK, Geodesic Voxel skinning + CoR deformation, procedural locomotion/wind sway, Bollo quintic `policy_blend` / `transition`, PufferLib vectorized RL (`.puffer.py` / `.bdpol.json`), swept collision linting, 8-frame `.png` or 12-frame `.telemetry.png` previews, or exporting animated `.glb`, MuJoCo `.mjcf`, ROS 2 `.urdf` (+ loss report), OpenUSD `.usda` (UsdPhysics/mjcPhysics/UsdSkel), UE5, Godot 4, or Unity rigs.
---

# BoneDry — Headless Rigging, Kinematics & Procedural Animation Engine

Pure-Rust (~1.2 MB native / ~1.1 MB WASM) headless rigging, kinematics, procedural animation, and PufferLib RL policy engine built as a direct sibling to **Forma** (3D CAD), **Hullyeah** (mesh conditioning & convex decomposition), **Jolteon** (rendering), and **RootCause** (environments).

- **Canonical Core:** Meters, right-handed **Z-up**, radians internally (degrees in `BoneDry-Pipe` DSL), MJCF-superset constraint graph (closed loops, gear ratios, hydraulic pistons, tendons, exact Blow & Binstock polyhedral inertia).
- **Zero-GPU Visual Verification:** 8-frame isometric contact-sheet `.png` (red swept-collision highlights) and 1920×1540 2×2-SSAA 12-frame + 4-trajectory RL `.telemetry.png`.
- **0-Token-When-Clean Lint & Active Collision Prevention:** Deterministic `animsmith`-grade track hygiene (`QUAT_FLIP`, `LOOP_CLOSURE`, `LOOP_SEAM_VEL/ROT`, `HIGH_JERK_LDLJ`, `FOOT_SLIDE`, `SKIN_COLLAPSE`) + exact Rotational Conservative Advancement swept CCD + active zero-allocation warm-started **GJK/EPA self-collision & penetration prevention** (`avoid_collisions(...)`, `ik_track(..., avoid_collisions=true)`, and unilateral XPBD rigid contacts at `0.23 μs/step` / `4.4M` queries/sec).
- **PufferLib Native C-ABI & Pure-Rust RL Rollouts:** Export any rig to `.puffer.py` backed by `libbonedry_puffer` (`3.9M` raw SPS bipedal balance + `1.0–1.2M` raw SPS generic arbitrary-rig C-ABI), train compact `~50–60 KB` `.bdpol.json` MLP policies, and run `policy_rollout(...)` or Bollo quintic `policy_blend(...)` natively in CLI, WASM, or the Forma Goal Planner with zero Python/PyTorch runtime.

## Cross-engine goal planner

Define a BoneDry product for a procedural rig, an imported Forma/Hullyeah assembly, or an RL policy rollout/blend. Request the clip, `.puffer.py` env, or preview through `achieve` and reference its output from any compatible consumer. [Goal planner guide](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md)

- **Binary contract:** Keep `target/release/bonedry` built in `<STACK_REPOS>/bonedry/target/release/bonedry` (or on `PATH`); the planner launches `bonedry mcp` with `cwd=<product_dir>` and calls `eval(code=..., strict=true, out=[...])` (or explicit `calls` with `eval`, `inspect`, `tx`, `export` accepting `out`, `paths`, or `path`).
- **Typed handoffs & named slots:** Reference upstream Forma (`kind: "cad"`) or Hullyeah (`kind: "conditioned"`) outputs via `load("${arm_cad}")` and external `.bdpol.json` policies via `policy_blend(policy="${arm_policy}", ...)`. Exported `.glb` preserves flat, uniquely named rigid link tracks and `UCX_*` collision hulls for `rigid-stack` & Jolteon.
- **Ready-to-run Goal Planner request:** See [`examples/forma_planner/goal_planner_request.json`](examples/forma_planner/goal_planner_request.json) (includes Forma 4-DOF arm → optional Hullyeah conditioning → BoneDry `policy_blend` + `.puffer.py` + `.mjcf` + `.usda` + `1920×1540` `.telemetry.png` with `png_size` check).

## Cross-engine goal planner

Define a BoneDry product for a procedural rig or supply an existing asset. Request the clip or preview through `achieve` and reference its output from any compatible consumer. [Goal planner guide](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md)

## Quick Setup (CLI & MCP)

```bash
# Native binary (build once, ~1 MB)
cargo build --release -p bonedry-cli

# Zero-dependency WASM CLI & MCP (Node >= 20, byte-for-byte identical to Native)
node npm/bin/bonedry.mjs eval -e '...' --out preview.png
node npm/bin/bonedry-mcp.mjs   # stdio MCP server: eval, inspect, tx, export
```

MCP server configuration (`mcp.json`):
```json
{
  "mcpServers": {
    "bonedry": {
      "command": "node",
      "args": ["/path/to/bonedry/npm/bin/bonedry-mcp.mjs"]
    }
  }
}
```

## Ecosystem Interop: Forma → Hullyeah → BoneDry

BoneDry shares Forma and Hullyeah's exact Z-up/glTF coordinate contract, `UCX_<part>_<idx>` / `*_LOD<n>` naming, Unix pipe flags (`--in -`, `--out -`, `-e`), and exit codes (`0` ok, `1` parse/eval error, `2` `--strict` lint failure, `3` I/O error).

1. **Forma → BoneDry (direct multi-part CAD rigging):**
   Export a multi-part scene from Forma (`scene=true`, `.glb`), then load and rig each named part in BoneDry:
   ```bash
   bonedry eval --in forma_gearbox.glb -e '
     rig = load() | rig_from_parts(root="base", name="gearbox", density=7850)
       | joint("j_drive", parent="base", child="drive_gear", type="hinge", anchor=(-0.030,0,0.048), axis=(0,0,1))
       | joint("j_pinion", parent="base", child="pinion_gear", type="hinge", anchor=(0.060,0,0.048), axis=(0,0,1))
       | joint("j_arm", parent="pinion_gear", child="output_arm", type="fixed")
       | gear_couple("mesh_2to1", master="j_drive", slave="j_pinion", ratio=-2.0)
     clip = rig | animate(name="spin", duration=2.0, fps=30, loop=true)
       | actuate("j_drive", from=0, to=360, continuous=true)
       | lint(swept_collision=true)
   ' --strict --out gearbox_8f.png --out gearbox.glb --out gearbox.mjcf --out gearbox.urdf --out gearbox.usda
   ```

2. **Forma → Hullyeah → BoneDry (conditioned PBR + `UCX_*` convex hulls + LODs):**
   When Hullyeah runs `decompose(per_part=true)` and `lod`, it embeds `UCX_<part>_<idx>` convex hulls and `<part>_LOD1/2` nodes into the `.glb`:
   ```bash
   forma eval -e '...' --scene --out - \
     | hullyeah --in - --out - --preset game \
     | bonedry eval --in - -e 'load() | rig_from_parts(root="base") | ...' --out - --format glb > rigged.glb
   ```
   BoneDry automatically:
   - Classifies `UCX_<part>_<idx>` into `Link::collision_hulls` and `<part>_LOD<n>` into `Link::lod_meshes` (no bogus links created).
   - Runs swept CCD directly against `UCX_*` convex hulls for fast, physics-accurate collision linting.
   - Preserves `UCX_*` hulls across `.glb`/`.ue.glb`/`.godot.glb`/`.unity.glb`, MuJoCo `.mjcf` (`contype="0"` visual + `<geom type="mesh">` hulls), ROS 2 `.urdf` (`<collision name="UCX_...">`), and OpenUSD `.usda` (`PhysicsMeshCollisionAPI` + `convexHull`).

## 5-Step Agent Workflow

1. **Discover DSL:** Run `bonedry spec` (or `bonedry spec --gbnf`) to see all operators.
2. **Build or Load Geometry:** Use `load("assembly.glb")` / `load()` (for `--in`), or built-in primitives (`part_box`, `part_cyl`, `part_gear`, `part_capsule`, `biped_rig`, `tree_rig`).
3. **Define Kinematics / Skinning:**
   - **Mechanical / Robotics:** `rig_from_parts(root=..., density=...) | joint(...) | loop_connect(...) | gear_couple(...) | piston(...) | tendon(...)`
   - **Organic / Foliage:** `biped_rig(...)`, `tree_rig(...)`, or `skeleton() | bone(...) | bind_skin(mesh=..., res=48, mode="cor") | bake_twist_bones(...)`
4. **Animate, Prevent Collisions & Lint in One Turn:**
   Pipe into `animate(...) | actuate(...)` / `ik_track(..., avoid_collisions=true)` / `explode(...)` / `turntable(...)` / `walk_cycle(...)` / `wind_sway(...)` / `policy_rollout("policy.bdpol.json", ...)` / `policy_blend("policy.bdpol.json", duration=4.0, blend=0.25, return_home=true)` / `transition(clip_a, clip_b, duration=0.25)` / `avoid_collisions(margin=0.004, mode="auto"|"solver"|"project", swept=true)` / `secondary_chain(...)` / `smooth(halflife=...)` / `lint(swept_collision=true)` and export both `preview.png` / `.telemetry.png` and target formats in the same `eval(out=[...])` call.
   - Tip: Use `loop_connect("name", a="l1", b="l2", at=(x,y,z))` with world pin coordinates for closed loops, and `actuate("j", from=0, to=360)` with `loop=true` (auto-enables `continuous=true`).
5. **Inspect Visually & Iterate with `tx`:**
   Read the 8-frame contact-sheet `.png` or 12-frame `.telemetry.png` to verify motion, framing, blend seams, and zero red collision highlights. Use `tx(action="checkpoint"|"rollback"|"undo"|"reset")` to explore variants in O(1) time.

## PufferLib Generic Rig RL Workflow

```bash
# 1. Build CLI + native PufferLib C-ABI library (~409 KB)
cargo build --release -p bonedry-cli -p bonedry-puffer
# 2. Export self-contained .puffer.py (embeds compiled RigRlSpec JSON for ANY rig)
./target/release/bonedry eval --out arm.puffer.py examples/forma_planner/arm_rl.bd
# 3. Train compact ~51 KB .bdpol.json PPO policy at >1M raw C-ABI steps/sec
python3 rl/train_puffer_rig.py --env-py arm.puffer.py --out examples/policies/forma_arm_reach_ppo.bdpol.json
# 4. Roll out or Bollo-blend natively in Rust/WASM/Goal Planner (zero Python runtime)
./target/release/bonedry eval --strict --out arm.telemetry.png --out arm_rl.glb examples/forma_planner/arm_rl.bd
```

## Supported Export Targets

| Extension | Addon | Notes |
|---|---|---|
| `.png` | `core.png_contact_sheet` | 8-frame software isometric contact sheet (red collision highlights) |
| `.telemetry.png` | `core.telemetry_sheet` | 1920×1540 2×2-SSAA 12-frame + 4-trajectory RL sheet (balance & generic rigs) |
| `.puffer.py` | `bonedry-puffer` | Self-contained PufferLib / Gymnasium C-ABI vectorized RL env (embedded `RIG_SPEC_JSON`) |
| `.glb` | `core.glb` | glTF 2.0 Y-up, rigid + `skins` + `UCX_*` hulls + hemisphere-aligned clips |
| `.mjcf` / `.xml` | `robotics.mjcf` | Lossless Z-up MuJoCo XML (closed loops, gear equalities, tendons, exact `diaginertia`) |
| `.urdf` | `robotics.urdf` | ROS 2 spanning-tree URDF + sibling `*.export_loss_report.json` |
| `.usda` / `.usd` | `usd.usda` | OpenUSD Z-up `UsdPhysics` + `mjcPhysics` + `UsdSkel` + `convexHull` UCX |
| `.ue.glb` | `ue.glb` | Unreal Engine 5 cm scale + `*.ue_retarget_map.json` (IK Rig / Mannequin) |
| `.godot.glb` | `godot.glb` | Godot 4 Y-up `SkeletonProfileHumanoid` + `-loop` clip naming |
| `.unity.glb` | `unity.glb` | Unity `HumanDescription` + `*.unity_avatar.json` |
