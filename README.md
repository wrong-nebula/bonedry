# BoneDry (`bonedry-3d`)

**A 1.5 MB native / 1.95 MB WASM (693 KB gzipped) pure-Rust headless 3D + 2D rigging, kinematics, cloth & procedural animation engine built for AI agents, game engines, and robotics — CLI, WebAssembly, and 4-tool MCP server.**

<p align="center">
  <img src="assets/readme_hero.png" alt="BoneDry — Pure-Rust Headless Rigging, Kinematics & Procedural Animation Engine for AI Agents" width="100%" />
</p>

BoneDry replaces the ~1–2 GB **Blender + Rigify + Maya + PyBullet + custom URDF/glTF glue** stack with a single zero-GPU Rust/WASM binary—trading fragile GUI armatures, candy-wrapper LBS collapse, silent URDF closed-loop drops, and missed mid-frame collisions for a compact declarative pipe language (`BoneDry-Pipe`), an **MJCF-superset constraint graph** (closed-loop linkages, gears, pistons, tendons, exact Blow & Binstock inertia), Geodesic Voxel + Le & Hodgins CoR skinning, exact Rotational Conservative Advancement swept CCD, transactional O(1) CoW snapshots, and a built-in zero-GPU **8-frame contact-sheet PNG renderer**.

---

## Cross-engine goal planner

Start with a procedural rig or an existing model and request a clip or animation preview. Other goals can consume the result, or run independently in the same request. The goal planner works backward from the requested outputs, selects producers and reuses shared prerequisites. Rigid assembly is one available recipe. [Goal planner guide](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md)

Available engines include [Forma](https://github.com/wrong-nebula/forma) for geometry and CAD export, [Hullyeah](https://github.com/wrong-nebula/hullyeah) for mesh conditioning and collision hulls, BoneDry for rigging and animation, [Jolteon](https://github.com/wrong-nebula/jolteon) for lighting and rendering, and [RootCause](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md#rootcause-environments) for optional world generation.

## Benchmarks & Blind Multi-Model LLM Ablation (`macOS arm64`)

Every metric below is reproduced end-to-end and verified by an independent external Python oracle ([`bench/oracle.py`](bench/oracle.py), zero BoneDry code) against **Blender 5.3.0 (`bpy`)** and **Python (`trimesh + scipy`)** — full methodology, per-trial JSON logs, and reproduction scripts in **[`bench/README.md`](bench/README.md)**.

<p align="center">
  <img src="assets/readme_benchmarks.png" alt="BoneDry Head-to-Head Engine Performance & 24-Trial Blind Multi-Model LLM Ablation" width="100%" />
</p>

### Deterministic Head-to-Head (`T2` Forma CAD 2:1 Gearbox + Exact URDF)

| Engine | Binary / Install | Cold-Start (median) | Peak RSS (`/usr/bin/time -l`) | Script Tokens (`o200k_base`) | Quat Flips | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **BoneDry Native (`--strict` + CCD)** | **1.03 MB** | **20.8 ms** | **3.4 MB** | **230** | **0** | **1.0×** |
| **BoneDry WASM (`node`)** | **865 KB** | **58.8 ms** | 56.8 MB | **230** | **0** | 2.8× slower |
| Python (`trimesh + scipy`) | ~180 MB | 535.8 ms | 95.8 MB | 1,552 | 0 | **25.8× slower** |
| Blender 5.3.0 headless (`bpy`) | 952.7 MB | 824.4 ms | 235.9 MB | 964 | 5 | **39.6× slower** |

### Blind Multi-Model LLM Ablation (3 Model Tiers × 4 Tasks × 2 Conditions = 24 Trials)

Models had **zero pretraining exposure** to `BoneDry-Pipe` (given only `bonedry spec` and evaluated under `--strict`) vs full Python / Blender `bpy` access, up to 3 turns each:

| Model Tier | Python / bpy (`Pass@1` / `Pass@3`) | **BoneDry-Pipe (`Pass@1` / `Pass@3`)** | Mean Cum. Tokens (`Py` → `BoneDry`) | Mean Lines (`Py` → `BoneDry`) | Median Exec (`Py` → `BoneDry`) |
|---|---:|---:|---:|---:|---:|
| **`flash_lite`** | 0.0% / 0.0% | **50.0% / 75.0%** | 4,829 → **838** | 119 → **15.8** | 758 ms → **9.8 ms** |
| **`flash`** | 75.0% / 100.0% | **75.0% / 100.0%** | 4,515 → **512** | 321 → **16.2** | 541 ms → **9.4 ms** |
| **`pro`** | 25.0% / 100.0% | **100.0% / 100.0%** | 7,032 → **473** | 353 → **17.8** | 637 ms → **9.2 ms** |
| **OVERALL (n=12)** | 33.3% / 66.7% | **75.0% / 91.7%** | 5,458 → **608 (9.0× fewer)** | 264 → **16.6 (15.9× less)** | 697 ms → **9.2 ms (75.5× faster)** |

*Exact Blow & Binstock inertia matches `trimesh` to `≤ 1.26e-6` mass / `≤ 4.09e-5` principal tensor error across all 4 beveled CAD parts. Current full 3D+2D+gamedev+cloth build: `1.50 MB` native / `1.95 MB` WASM (`693 KB` gzipped); progressive default `bonedry spec` is `981` `o200k_base` tokens (`--2d`/`--gamedev`/`--robotics`/`--full` on demand), and operator-exact `bonedry spec --gbnf` enumerates all `134` valid operators (`1,168` tokens). All 22/22 examples pass `--strict --deny-warnings` (0 errors, 0 warnings) and independent external verification ([`bench/verify_external.py`](bench/verify_external.py), including 11/11 headless Blender 5.3.0 `.glb` imports).*

---

## Features

- **Declarative `BoneDry-Pipe` Language (`981`-token default core spec + operator-exact `--gbnf`):** Chain assembly loading, rigid/skeletal binding, joints, closed loops, procedural motion, smoothing, and deterministic linting cleanly (`load() | rig_from_parts(...) | joint(...) | gear_couple(...) | animate(...) | actuate(...) | lint(...)`) with progressive topic specs (`--core`, `--2d`, `--gamedev`, `--robotics`, `--full`) and zero fragile GUI clicking.
- **Exact Mechanical & Robotics Kinematics:**
  - **Blow & Binstock** exact watertight polyhedral mass, center of mass, full 3×3 symmetric inertia tensor, and 3×3 Jacobi principal-axis diagonalization.
  - **Müller (2020) rigid-body XPBD** positional & angular constraint projections supporting `fixed`, `hinge` (limits + motor), `slider`, `ball` (swing/twist cone), hydraulic telescoping `piston`, `gear_couple`, spatial `tendon`, and **closed-loop 4-bar linkages** (`< 1.6e-5 m` residual).
  - **Analytic 2-Bone IK**, **Buss & Kim SDLS Jacobian IK** with exact SVD orthogonal null-space posture stacking (`P₁ = I - Σ vᵢvᵢᵀ`) and active-set box-limit clamping, and **FABRIK** multi-branch IK with swing-cone limits.

<p align="center">
  <img src="assets/readme_kinematics.png" alt="BoneDry Mechanical & Robotics Solvers: 4-Bar XPBD, SDLS 3-DOF Arm, Hydraulic Piston Boom" width="100%" />
</p>

- **Organic Skinning, CoR Deformation & Procedural Motion:**
  - **Geodesic Voxel Binding (GVB)** + **Le & Hodgins (2016) optimal Centers of Rotation (CoR)**, Dual-Quaternion Skinning (DQS), and automatic **Swing–Twist bone baking** (`bake_twist_bones`) to eliminate candy-wrapper collapse.
  - **Holden** exact closed-form critically damped springs on $\mathbb{R}^3$ & $\mathbb{SO}(3)$ (timestep-independent semigroup property verified across 500 fuzz tests), **Bollo quintic inertialization** (0 overshoot across 200 fuzz tests), **Overgrowth** surveyor-wheel stride-synced walk cycles, **Rain World** strict one-way secondary chains, and **RootCause** cantilever harmonic wind sway.

<p align="center">
  <img src="assets/readme_organic.png" alt="BoneDry Organic Skinning & Procedural Motion: GVB + CoR Biped Walk and RootCause Oak Wind Sway" width="100%" />
</p>

- **`animsmith`-Grade 0-Token-When-Clean Lint & Swept CCD:**
  - Deterministic track hygiene (`QUAT_FLIP`, `LOOP_CLOSURE`, curvature-calibrated `LOOP_SEAM_VEL` / `LOOP_SEAM_ROT`, Savitzky–Golay `LDLJ_JERK_SPIKE`), joint-limit checks, travel-cancelled `FOOT_SLIDE`, `SKIN_COLLAPSE`, and exact **Rotational Conservative Advancement** swept inter-part collision detection (automatically accelerated by Hullyeah `UCX_*` convex hulls when present).

<p align="center">
  <img src="assets/readme_lint_and_code.png" alt="BoneDry-Pipe Declarative DSL and Rotational Conservative Advancement Swept CCD Guard" width="100%" />
</p>

- **Zero-GPU 8-Frame Contact-Sheet & 12-Frame RL Telemetry Renderer:** Software Z-buffered 2×2-SSAA isometric renderer (`bonedry-render`) with depth silhouettes, skeletal bone overlays, green stance-foot indicators, bright red swept-collision highlights, and a **12-keyframe + 4-trajectory RL balance telemetry sheet** (`.telemetry.png`).
- **PufferLib Native Rust C-ABI RL Bridge (`addons/bonedry-puffer`) & Pure-Rust MLP Policy Rollouts + Bollo `policy_blend`:**
  - **Specialized Bipedal Push-Recovery (`bonedry_puffer_vec_*`):** Steps 128 parallel 3D foot-scrambling envs at **3.90M raw env steps/sec** (**83.4k PPO SPS** on CPU); trained `61 KB` `.bdpol.json` policy (`0.0% → 89.1%` survival via [`rl/train_puffer_balance.py`](rl/train_puffer_balance.py)).
  - **Generic Arbitrary-Rig C-ABI (`bonedry_puffer_rig_*`):** Compiles **any** BoneDry or Forma-imported articulated rig (`RigRlSpec` JSON embedded inside `.puffer.py`, auto-extracting DOFs, joint limits, end-effector tip, and `UCX_*`/mesh obstacle spheres) into a vectorized pure-Rust RL env at **1.0–1.2M raw steps/sec**. Includes a trained `51 KB` PPO policy for a Forma-authored 4-DOF robot arm with obstacle avoidance (`0.0% → 81.2%` reach success, `53.1 cm → 4.8 cm` mean error via [`rl/train_puffer_rig.py`](rl/train_puffer_rig.py)).
  - **Procedural ↔ RL Blending (`policy_blend`):** Extracts exact outgoing joint state `(q, dq)` from any procedural clip (`actuate`, `walk_cycle`, etc.) and splices into a live `.bdpol.json` RL policy (and optional smooth `return_home=true`) via **Bollo non-overshooting quintic inertialization** with zero pose pop and `--strict` swept-CCD verification.

<p align="center">
  <img src="assets/puffer_balance.telemetry.png" alt="BoneDry + PufferLib Foot-Scrambling Push-Recovery Balance: 12 Key Frames + 4 Top-Down CoM & Footprint Trajectories rendered in pure Rust" width="100%" />
</p>

<p align="center">
  <img src="assets/forma_arm_rl.telemetry.png" alt="Forma 4-DOF Robot Arm Generic RL Policy Blend: Procedural Warm-up -> Bollo Quintic Blend -> Collision-Free PPO Reach rendered in pure Rust" width="100%" />
</p>

```bash
# Train a 51 KB generic-rig PPO policy on a Forma-authored 4-DOF arm, then blend & render natively:
cargo build --release -p bonedry-cli -p bonedry-puffer
./target/release/bonedry eval --out examples/forma_planner/arm.puffer.py examples/forma_planner/arm_rl.bd
python3 rl/train_puffer_rig.py --env-py examples/forma_planner/arm.puffer.py --out examples/policies/forma_arm_reach_ppo.bdpol.json
./target/release/bonedry eval --strict --out arm.telemetry.png --out arm_rl.glb examples/forma_planner/arm_rl.bd
```

- **Forma Goal Planner (`achieve`) & Installable Agent Skill:**
  - First-class `bonedry mcp` stdio JSON-RPC 2.0 compatibility with Forma's cross-engine [Goal Planner](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md) (`initialize`, `ping`, `tools/list`, `tx`, `eval(strict=true, out=[...])`, and Forma-style `export(path=...)`), preserving flat uniquely named rigid link tracks and `UCX_*` hulls for HullYeah / Jolteon / `rigid-stack`.
  - Includes a ready-to-run Goal Planner request ([`examples/forma_planner/goal_planner_request.json`](examples/forma_planner/goal_planner_request.json)) and an installable agent skill ([`SKILL.md`](SKILL.md)).

- **First-Class 2D Physics, IK, Skinning & Animation (`d2`):**
  - Polymorphic `BoneDry-Pipe` 2D pipelines (`assembly_2d()`, `load_svg()`, `biped_2d()`, `quadruped_2d()`, `ragdoll_2d()`, `car_2d()`, `plant_2d()`) in canonical right-handed **Y-up** meters (or `units("px", ppu=100)`), reusing `joint`, `loop_connect`, `gear_couple`, `animate`, `actuate`, `ik_track`, `walk_cycle`, `secondary_chain`, `simulate`, `smooth`, `avoid_collisions`, and `lint`.
  - **2D XPBD Physics & Collision:** Revolute (with `max_torque` motor clamping), prismatic, weld, distance, wheel suspension, gear couplers, SAT/GJK/EPA + ghost-vertex-clamped `EdgeChain` contacts, and closed-loop 2D linkages (`< 1e-4 m` residual).
  - **2D IK & Skinning:** Analytic 2-bone IK (softness + stretch), FABRIK, simultaneous multi-effector 2D SDLS Jacobian IK, 2D path IK, biharmonic/heat-diffusion weighted 2D mesh skinning (`bind_skin` with CoR / Dual-Complex / LBS), and SVG vector import (`M/L/H/V/C/S/Q/T/A/Z` + `<g>` style/transform inheritance).
  - **2D Rendering & Game-Engine Exporters:** Zero-GPU 2×2-SSAA 8-frame `.png` contact sheets (with HUD timestamps, rotating wheel rims, and live IK crosshairs), 1600×1120 2D `.telemetry.png` sheets, transparent `.spritesheet.png` + `.atlas.json`, crisp `.svg` & SMIL-animated `.anim.svg` (including deformed `SkinnedMesh2D` points), **Spine 4.2 (`.spine.json`)**, **Godot 4 2D (`.godot2d.tscn` `Skeleton2D` + weighted `Polygon2D` + `SkeletonModificationStack2D`)**, **Unity 2D (`.unity2d.json`)**, **PufferLib 2D (`.puffer2d.py` at `2.51M` raw C-ABI steps/sec, trained `48 KB` PPO policy `4.7% → 82.8%` via [`rl/train_puffer_2d.py`](rl/train_puffer_2d.py))**, `.bd2d.json`, and 2D↔3D `extrude_3d` / `project_2d` bridges.
  - **3D & 2D XPBD Clothing Physics (`cloth_cape`, `cloth_skirt`, `cloth_panel`, `cloth_sim`):** Müller/Macklin XPBD cloth simulation with structural stretch + cross-hinge bending + 2D area preservation, aerodynamic drag/lift + wind gusts + walk slipstream, character body-capsule & ground collisions with Coulomb friction, seamless periodic loop warm-up, double-sided 3D/2D software rendering, and animated exports to OpenUSD `points.timeSamples` (`.usda`), glTF 2.0 morph targets (`.glb`), Spine 4.2 `deform` timelines (`.spine.json`), Godot 4 `Polygon2D` tracks (`.godot2d.tscn`), and SMIL `.anim.svg`.
  - **Game-Ready Multi-Clip Packs, Combat Primitives, Sockets, Hitboxes & Props (3D & 2D):**
    - Bundle full character animation sets with `pack_clips([slash, idle, walk, run])`, attach engine sockets (`socket(...)` → UE5/glTF `SOCKET_*`, Godot `Marker2D`, Spine socket bones), extract or zero root motion (`root_motion("extract"|"in_place")`), and author gameplay `event(...)`, `hitbox(...)` (`hitbox`/`hurtbox`/`iframe` → Godot `Area2D` + `monitoring` tracks, glTF `extras.bonedry`, Spine native `events`), and 2D `swap_slot(...)` timelines.
    - Action & layering motion library: `idle_breathe`, `run_cycle`, `swing_attack` (4-beat anticipation/strike/hitstop/recovery with auto hitbox, events, and rendered 2D/3D golden weapon smear ribbons), `hit_react` (+ i-frames), `mirror_clip`, and masked subtree `additive_layer` (e.g. upper-body sword slash layered onto lower-body run).
    - Interactive world props & XPBD ropes (`rope_3d`, `rope_2d`, `prop_chest`, `prop_chest_2d`, `prop_door`, `prop_sign`), live hot-reload CLI (`bonedry watch --out ... script.bd`), and an interactive **Live 3D Orbit & Clip Player** in `web/index.html`.
    - **Weapon Equipping, Two-Hand & Look-At IK, Traversal Suite, State Machines & Retargeting:** Mount procedural 3D/2D weapons (`equip("sword"|"greatsword"|"axe"|"staff"|"shield"|"rifle")`) or **any custom loaded `.glb`/`.svg` mesh** onto sockets with blade-derived smear ribbons & hitboxes, lock off-hand grips (`two_hand_grip`), head/spine aim (`look_at`), and stance feet (`foot_lock` + C2 `polish_motion` for 0-token-when-clean lint), generate full traversal packs (`jump_arc`, `dodge_roll` + i-frames, `crouch_walk`, 4/8-way `strafe_pack`, and 15-link 3D `quadruped_rig` + `quadruped_gait("trot"|"gallop")`), trigger velocity-matched `ragdoll_death`, compose multi-character hitbox-synced duels (`pair_scene`), author procedural `blink_cycle` / `lip_sync` (glTF 2.0 facial morph targets + 2D viseme slot swaps) and `cloth_hair` XPBD ponytails, wire declarative `state_machine(...)` graphs into drop-in **Godot 4 3D `.godot.tscn` (`AnimationTree`)**, Unity, and UE5 exports, and import/retarget external animated `.glb` clips (`load_anim`, `retarget` 3D→3D and 3D→2D).

<p align="center">
  <img src="assets/readme_3d_duel_pair.png" alt="BoneDry 3D Two-Character Synced Duel: Greatsword Knight vs Enemy Ragdoll Collapse synced to exact blade hitbox" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_2d_duel_pair.png" alt="BoneDry 2D Two-Character Synced Duel: Custom Katana Hero + XPBD Ponytail vs Facing-Left Enemy Ragdoll Collapse" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_3d_knight_equipped.png" alt="BoneDry 3D Greatsword Knight: Socket Equip + Two-Hand Grip IK + Blade-Derived Smear Fan + XPBD Cape rendered in pure Rust" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_2d_knight_equipped.png" alt="BoneDry 2D Greatsword Knight: Two-Hand Grip IK + Blade-Derived Hitbox & Golden Smear Trail rendered in pure Rust" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_3d_quadruped_gallop.png" alt="BoneDry 3D Articulated 15-Link Quadruped Wolf Rotary Gallop rendered in pure Rust" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_3d_combat_hero.png" alt="BoneDry 3D Combat Hero: Upper-Body Sword Slash Layered onto Run + Weapon Smear Fan + XPBD Cloth Cape rendered in pure Rust" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_2d_combat_pack.png" alt="BoneDry 2D Combat Pack: Weapon Socket, Active Hitbox Ring, Golden Smear Trail & XPBD Cloak rendered in pure Rust" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_3d_cloth_cape.png" alt="BoneDry 3D XPBD Cloth Physics: Double-Sided Billowing Cape with Body Capsule Collision rendered in pure Rust" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_2d_walk.png" alt="BoneDry 2D Walk Cycle with Flared XPBD Cloth Cloak rendered in pure Rust" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_2d_svg_character.png" alt="BoneDry 2D SVG Vector Import, CoR Skinning, 2-Bone IK & Secondary Scarf rendered in pure Rust" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_2d_arm_rl.telemetry.png" alt="BoneDry 2D PufferLib RL Policy Rollout & 1600x1120 Telemetry Sheet (2.51M raw C-ABI SPS)" width="100%" />
</p>

- **Modular Core + 7 Engine/Simulation/RL Addons:** Canonical Z-up (3D) & Y-up (2D) IR exports cleanly to glTF 2.0 (`.glb` with `skins` & `UCX_*`), **MuJoCo (`.mjcf`)**, **ROS 2 (`.urdf` + explicit `*.export_loss_report.json`)**, **PufferLib (`.puffer.py` / `.puffer2d.py` + C-ABI `cdylib`)**, **OpenUSD (`.usda` `UsdPhysics` + `mjcPhysics` + `UsdSkel`)**, **Unreal Engine 5 (`.ue.glb` / `.ue.usda` cm + retarget map)**, **Godot 4 (`.godot.glb` + `.bonemap.tres` + `.godot2d.tscn`)**, **Unity (`.unity.glb` + `.unity_avatar.json` + `.unity2d.json`)**, and **Spine 4.2 (`.spine.json`)**.

---

## Quickstart

### Option 1 — Zero-Install via npm (Cross-Platform 1.95 MB / 693 KB Gzipped WASM)

```bash
npx -y bonedry-3d eval --strict --deny-warnings --out four_bar_8f.png --out four_bar.glb --out four_bar.mjcf --out four_bar.urdf examples/four_bar.bd
```

### Option 2 — Build Native Rust Binary (`1.5 MB`)

```bash
git clone https://github.com/wrong-nebula/bonedry.git
cd bonedry
cargo build --release -p bonedry-cli

./target/release/bonedry eval --strict \
  --out four_bar_8f.png --out four_bar.glb --out four_bar.mjcf --out four_bar.urdf --out four_bar.usda \
  examples/four_bar.bd
```

<p align="center">
  <img src="assets/readme_contact_sheet.png" alt="Built-In Pure-Rust 8-Frame Contact Sheet & Forma/Hullyeah Pipeline" width="100%" />
</p>

---

## Forma ↔ Hullyeah ↔ BoneDry Interoperability

BoneDry is built as a first-class sibling to [**Forma**](https://github.com/wrong-nebula/forma) (CAD/CSG) and [**Hullyeah**](https://github.com/wrong-nebula/hullyeah) (mesh conditioning, PBR ORM baking, `UCX_*` convex hulls & LODs). All three share canonical **meters, right-handed Z-up**, magic-byte `.glb` stdin/stdout streaming (`--in -`, `--out -`), `-e <code>`, `--json`, and aligned exit codes (`0` ok, `1` parse/eval error, `2` `--strict` lint failure, `3` I/O error).

```bash
# Single zero-temp-file Unix pipe: Forma CAD -> Hullyeah UCX/PBR -> BoneDry Rig/XPBD/Export
forma eval -e '...' --scene --out - \
  | hullyeah --in - --out - --preset game \
  | bonedry eval --strict --in - -e '
      rig = load() | rig_from_parts(root="base", name="gearbox", density=7850)
        | joint("j_drive", parent="base", child="drive_gear", type="hinge", anchor=(-0.030,0,0.048), axis=(0,0,1))
        | joint("j_pinion", parent="base", child="pinion_gear", type="hinge", anchor=(0.060,0,0.048), axis=(0,0,1))
        | joint("j_arm", parent="pinion_gear", child="output_arm", type="fixed")
        | gear_couple("mesh_2to1", master="j_drive", slave="j_pinion", ratio=-2.0)
      clip = rig | animate(name="spin", duration=2.0, fps=30, loop=true)
        | actuate("j_drive", from=0, to=360, continuous=true)
    ' --out - --format glb > gearbox_rigged.glb
```

| Interop Contract | Automatic Behavior in BoneDry |
|---|---|
| **`Forma` Multi-Part `.glb`** | Preserves every named CAD part (`base`, `drive_gear`, `pinion_gear`, `output_arm`), bakes non-unit scales, computes exact Blow & Binstock inertia, and animates in canonical Z-up meters. |
| **`Hullyeah` `UCX_<part>_<idx>` Hulls** | Classified automatically into `Link::collision_hulls` (transformed into the owning link's local frame; never turned into bogus links), used directly by **Rotational CA swept CCD**, and preserved across `.glb`/`.ue.glb` (`UCX_*` child nodes), `.mjcf` (`contype="0"` visual + convex mesh geoms), `.urdf` (`<collision name="UCX_...">`), and `.usda` (`PhysicsMeshCollisionAPI` + `convexHull`). |
| **`Hullyeah` `<part>_LOD1/2` Meshes** | Classified automatically into `Link::lod_meshes` in the owning link's local frame (reported in `bonedry inspect`). |
| **`RootCause` Botanical Foliage** | Native `tree_rig(...)` + periodic multi-harmonic cantilever `wind_sway(...)` aligned with biomechanical tree export contracts. |

---

## For AI Agents

BoneDry is designed for drop-in agent use via **MCP**, **CLI**, **Agent Skills**, **GBNF constrained decoding**, or the **zero-backend browser WASM playground**:

- **LLM Agent Skill:** [`SKILL.md`](SKILL.md)
- **Operator-exact constrained-decoding grammar (134 operators):** `bonedry spec --gbnf`
- **Progressive language reference (`981` tokens default):** `bonedry spec [--core | --2d | --gamedev | --robotics | --full]`
- **Benchmarks & External Oracles:** [`bench/README.md`](bench/README.md) · [`bench/verify_external.py`](bench/verify_external.py)
- **Zero-Backend Browser Playground:** [`web/index.html`](web/index.html) (loads `npm/wasm/bonedry.wasm` directly with drag-and-drop Forma/Hullyeah `.glb` VFS mounting)

### MCP Server Setup (`bonedry mcp` / `npx -y -p bonedry-3d bonedry-mcp`)

Add BoneDry's 4-tool stdio JSON-RPC 2.0 MCP server (`eval`, `inspect`, `tx`, `export` — fused 1-turn `eval(out=[...])`, O(1) CoW `tx` checkpoints/undo/rollback, automatic `load("*.glb")` virtual-FS mounting across Native & WASM) to Claude Code, Cursor, Codex, or Antigravity:

```json
{
  "mcpServers": {
    "bonedry": {
      "command": "npx",
      "args": ["-y", "-p", "bonedry-3d", "bonedry-mcp"]
    }
  }
}
```

Or invoke directly from any shell-capable agent:
```bash
bonedry spec                                                    # 981-token default core reference (--2d|--gamedev|--robotics|--full)
bonedry spec --gbnf                                             # Operator-exact GBNF grammar (all 134 valid operators)
bonedry addons                                                  # List enabled core & addon exporters
bonedry eval --strict --deny-warnings --out strip.png --out out.glb script.bd  # Fused rig + motion + 0-warning lint + export
bonedry inspect --in forma.glb -e 'load() | rig_from_parts()'   # Exact Blow & Binstock inertia + UCX/LOD report
```

---

## npm Package (`bonedry-3d`)

Install or run BoneDry's zero-dependency WebAssembly engine directly from npm on macOS, Linux, Windows, or in JavaScript/TypeScript:

```bash
npm install bonedry-3d
npx -y bonedry-3d eval --strict --out walk_8f.png --out walk.glb examples/biped_walk.bd
npx -y -p bonedry-3d bonedry-mcp
```

```js
import { evalPipe } from "bonedry-3d";

const { result, artifacts } = await evalPipe(
  `rig = biped_rig("hero", res=32, mode="cor")
   clip = rig | animate(name="walk", duration=1.0, fps=30, loop=true) | walk_cycle()`,
  { strict: true, out: ["walk_8f.png", "walk.glb", "walk.usda"] }
);
```

---

## Core + Addons Architecture & Verification

<p align="center">
  <img src="assets/readme_pipeline.png" alt="Pure-Rust 3D Agent Stack: Forma to Hullyeah to BoneDry (~3.6 MB combined)" width="100%" />
</p>

| Layer | Crate | Role |
|---|---|---|
| **Core** | [`crates/bonedry-core`](crates/bonedry-core) | `f64` math + thin SVD, watertight `TriMesh`, MJCF-superset `RigGraph` + `SkinnedMesh` IR, O(1) CoW `TxStore`, `BoneDry-Pipe` DSL + GBNF, addon traits |
| **Core** | [`crates/bonedry-bind`](crates/bonedry-bind) | `bind_rigid` + Blow & Binstock exact polyhedral inertia & Jacobi diagonalization; Geodesic Voxel Binding (GVB), Le & Hodgins CoR / DQS / LBS, Swing–Twist baking |
| **Core** | [`crates/bonedry-solve`](crates/bonedry-solve) | Müller (2020) rigid-body XPBD (4-bar loops, pistons, gears, torque recovery), Analytic 2-Bone IK, Buss & Kim SDLS + exact SVD null-space stacking, FABRIK |
| **Core** | [`crates/bonedry-motion`](crates/bonedry-motion) | `explode`, `turntable`, `actuate`, `ik_track`, Holden exact $\mathbb{R}^3$/$\mathbb{SO}(3)$ springs, Bollo quintic inertialization, Overgrowth stride-wheel walk, Rain World secondary chains, `rootcause` wind sway |
| **Core** | [`crates/bonedry-lint`](crates/bonedry-lint) | 0-token-when-clean `animsmith` hygiene, Savitzky–Golay `LDLJ`, curvature-calibrated loop seams, BVH + Rotational Conservative Advancement swept CCD (`UCX_*`-accelerated), `FOOT_SLIDE` & `SKIN_COLLAPSE` |
| **Core** | [`crates/bonedry-render`](crates/bonedry-render) | Zero-GPU CPU Z-buffered 8-frame contact-sheet PNG renderer (silhouettes, bone overlays, red collision highlights, green stance indicators) |
| **Core** | [`crates/bonedry-export`](crates/bonedry-export) | glTF 2.0 `.glb` importer (`forma`/`hullyeah` `UCX_*` + `LOD*`) & exporter (`skins` + `UCX_*` + hemisphere continuity) + `AddonRegistry` |
| **Core** | [`crates/bonedry-cli`](crates/bonedry-cli) / [`crates/bonedry-wasm`](crates/bonedry-wasm) | Feature-gated native CLI + stdio MCP & zero-glue WASM `cdylib` (`npm/` `bonedry-3d` package) |
| **Addon** | [`addons/bonedry-robotics`](addons/bonedry-robotics) | MuJoCo `.mjcf`/`.xml` (`UCX_*` convex geoms), ROS 2 `.urdf` + `*.export_loss_report.json`, robotics inertia lint |
| **Addon** | [`addons/bonedry-puffer`](addons/bonedry-puffer) | PufferLib native Rust C-ABI `cdylib` vectorized RL env (`3.9M` SPS) + `.puffer.py` exporter & pure-Rust `.bdpol.json` MLP rollout bridge |
| **Addon** | [`addons/bonedry-usd`](addons/bonedry-usd) | OpenUSD `.usda` (`UsdPhysics` + `mjcPhysics` for Isaac Lab / Newton + `UsdSkel` + `convexHull` UCX) |
| **Addon** | [`addons/bonedry-ue`](addons/bonedry-ue) | Unreal Engine 5 `.ue.glb` & `.ue.usda` (cm `UsdSkel`), auto swing–twist baking, Mannequin retarget map |
| **Addon** | [`addons/bonedry-godot`](addons/bonedry-godot) | Godot 4 3D `.godot.glb` + `.bonemap.tres`, and 2D `.godot2d.tscn` (`Skeleton2D`, weighted `Polygon2D`, `SkeletonModificationStack2D`) |
| **Addon** | [`addons/bonedry-unity`](addons/bonedry-unity) | Unity 3D `.unity.glb` + `.unity_avatar.json`, and 2D `.unity2d.json` |
| **Addon** | [`addons/bonedry-spine`](addons/bonedry-spine) | Spine 4.2 `.spine.json` (bones, slots, weighted meshes, dedicated animated IK target bones, draw-order timelines) |

Build a minimal core-only binary (excluding all engine/robotics addons) with `cargo build --release -p bonedry-cli --no-default-features`.

---

## Documentation, Examples & Sibling Ecosystem

- **3D Examples:** [`examples/four_bar.bd`](examples/four_bar.bd) · [`examples/ik_robot_arm.bd`](examples/ik_robot_arm.bd) · [`examples/biped_walk.bd`](examples/biped_walk.bd) · [`examples/3d_biped_cloth_cape.bd`](examples/3d_biped_cloth_cape.bd) · [`examples/rootcause_oak_wind.bd`](examples/rootcause_oak_wind.bd)
- **2D Examples:** [`examples/2d_biped_walk.bd`](examples/2d_biped_walk.bd) · [`examples/2d_svg_character.bd`](examples/2d_svg_character.bd) · [`examples/2d_arm_rl.bd`](examples/2d_arm_rl.bd) · [`examples/2d_four_bar.bd`](examples/2d_four_bar.bd) · [`examples/2d_ragdoll_physics.bd`](examples/2d_ragdoll_physics.bd) · [`examples/2d_ik_arm.bd`](examples/2d_ik_arm.bd) · [`examples/2d_car_suspension.bd`](examples/2d_car_suspension.bd)
- **Architecture, DSL Spec & Addon Contracts:** [`docs/architecture.md`](docs/architecture.md)
- **Landscape, Pipelines, Formats & Architecture Research:** [`docs/research/headless_rigging_kinematics_deep_research.md`](docs/research/headless_rigging_kinematics_deep_research.md)
- **Implementation-Grade Algorithmic Deep Dive:** [`docs/research/kinematics_rigging_algorithms_deep_dive.md`](docs/research/kinematics_rigging_algorithms_deep_dive.md)

### Sibling Ecosystem (`wrong-nebula`)

- [**Forma**](https://github.com/wrong-nebula/forma) — `~1.7 MB` pure-Rust watertight polyhedral CAD/CSG engine (source `.glb` assemblies)
- [**Hullyeah**](https://github.com/wrong-nebula/hullyeah) — `~913 KB` pure-Rust mesh conditioner, PBR ORM baker, QEM LOD & `UCX_*` convex decomposition engine
- **HypBR** — physically calibrated procedural PBR materials
- **RootCause** — headless procedural nature engine (shared biomechanical `tree_rig` & `wind_sway` contracts)

## License

Dual-licensed under **MIT** or **Apache-2.0**.
