use crate::d2::Vec2;
use crate::math::Vec3;

/// ~950-token BoneDry-Pipe language reference (printed by `bonedry spec`).
pub const SPEC_REFERENCE: &str = r#"# BoneDry-Pipe DSL Reference (Z-up, meters, degrees)
Syntax: `name = expr | op | op` (multi-line `|`, math `+ - * / sin cos sqrt abs pi`).
3-stage pipeline:
  asm  = load("-") | ...                    // or assembly() | part_box(...) | ...
  rig  = asm | rig_from_parts(root="base", name="r") | joint(...) | ...
  clip = rig | animate(name="c", duration=2.0, fps=30, loop=true) | actuate(...) | lint(...)

Sources:
  units("m" | "mm")
  load("path.glb")                          // or load("-") when CLI --in <mesh.glb> is passed
  assembly()
    | part_box("name", size=(sx,sy,sz), at=(x,y,z), rot=(rx,ry,rz), color=(r,g,b))
    | part_cyl("name", r=R, h=H, axis=x|y|z, segs=32, at=(x,y,z), color=(r,g,b))
    | part_gear("name", teeth=Z, module=M, thickness=T, at=(x,y,z), color=(r,g,b))
    | part_capsule("name", r=R, len=L, axis=x|y|z, at=(x,y,z), color=(r,g,b))
    | part_biped("name")

Rigging (MJCF-superset + Organic Skeletal; pipe from `asm` into `rig_from_parts`):
  rig_from_parts(root="name", name="rig", density=2700)
  skeleton(name="rig") | bone("name", parent="p", head=(x,y,z), tail=(x,y,z), tag="leg_L")
  biped_rig(name="hero")                    // standard tagged biped skeleton + proxy mesh
  humanoid_balance_rig(name="walker")       // 13-link RL push-recovery humanoid (cyan/amber legs)
  tree_rig(name="oak")                      // rootcause-contract botanical tree skeleton + proxy mesh
  bind_skin(mesh="part", method="gvb", res=48, stiffness=0.5, cor=true, mode="cor"|"dqs"|"lbs")
  bake_twist_bones(limb="forearm_L", count=2)
  joint("name", parent="a", child="b", type="hinge"|"slider"|"ball"|"fixed",
        anchor=(x,y,z), axis=(ax,ay,az), range=(lo,hi), damping=0.5, max_torque=T)
        // anchor & axis are in WORLD coordinates at rest pose
  loop_connect("name", a="link_a", b="link_b", at=(x,y,z))
        // `at=(x,y,z)` is WORLD pin at rest pose; or pass link-local anchor_a=(...) & anchor_b=(...)
  piston("name", base="a", base_anchor=(x,y,z), target="b", target_anchor=(x,y,z), stroke=(lo,hi))
  gear_couple("name", master="j1", slave="j2", ratio=-2.0)
  tendon("name", via=[("link", (x,y,z)), ...], stiffness=500)
  contact_exclude("a", "b")
  auto_inertia(density=2700)

Motion & Lint (pipe from `rig` into `animate(...)`):
  animate(name="clip", duration=2.0, fps=30, loop=true)
  actuate("joint", from=0, to=90, ease="cubic"|"linear"|"smoothstep", cyclic=true|false, continuous=true|false)
        // continuous=true: seamless constant-velocity 0->360 spin; cyclic=true: ping-pong; cyclic=false: one-way
  ik_track("link", tip=(x,y,z), path=[(x,y,z), ...], solver="sdls"|"2bone"|"fabrik", posture_weight=0.05)
        // tip=(x,y,z) is LINK-LOCAL offset from link center; path points are WORLD coordinates
  walk_cycle(stride=0.9, speed=1.2, step_height=0.11, lean=0.10, bounce=0.035)
  policy_rollout("policy.bdpol.json", seed=42, end_effector="wrist_tool", targets=[(x,y,z),...], shove_scale=0.65, label="RL")
        // Auto-dispatches specialized humanoid balance OR generic arbitrary-rig RL rollout
  policy_blend("policy.bdpol.json", duration=3.0, blend=0.25, at=0.8, return_home=false, seed=42)
        // Splices upstream procedural clip -> RL policy via Bollo non-overshooting quintic inertializer
  wind_sway(dir=(1,0,0), speed=6.0, gust_hz=1.0, stiffness=1.0)
  secondary_chain(bones=["tail_1","tail_2"], halflife=0.08)
  transition(clip_a, clip_b, mode="inertial_quintic", duration=0.25)
  explode(axis="auto"|x|y|z, factor=1.8, ease="smoothstep")
  turntable(turns=1, axis=z)
  smooth(mode="spring", halflife=0.06)
  avoid_collisions(margin=0.004, mode="auto"|"solver"|"project", swept=true, smooth=2)
        // Actively prevents self-collisions & penetrating geometry (warm-started GJK/EPA + XPBD unilateral contact + swept interval guard)
  lint(swept_collision=true, ldlj=true, loop_closure=true, foot_slide=true, skin_collapse=true)

Export (single-turn fused):
  export(rig, clip, out=["strip_8f.png", "sheet.telemetry.png", "out.glb", "out.mjcf", "out.urdf",
                         "out.puffer.py", "out.usda", "out.ue.glb", "out.ue.usda", "out.godot.glb", "out.unity.glb"])

2D Mode (Y-up meters or `units("px", ppu=100)`, CCW degrees; polymorphic operators auto-dispatch on 2D pipelines):
  load_svg("art.svg", ppu=100)              // pure-Rust SVG vector importer
  assembly_2d()
    | part_rect("name", size=(w,h), at=(x,y), angle=deg, z_order=0, static=false, restitution=0.2, friction=0.5, color=(r,g,b))
    | part_circle("name", r=R, at=(x,y), ...) | part_capsule("name", r=R, len=L, vertical=false, ...)
    | part_gear_2d("name", teeth=Z, module=M, ...) | part_poly("name", pts=[(x,y),...], refine=0.05, ...)
    | part_edge("floor", pts=[(x,y),...], closed=false)
  rig_2d(root="name", name="rig", density=100, gravity=(0,-9.81), ground_y=0.0, ppu=100)
  skeleton_2d(name="rig") | bone("name", parent="p", head=(x,y), tail=(x,y), z_order=0, tag="leg_L")
  biped_2d(name="hero", style="side"|"front") | quadruped_2d(name="dog") | ragdoll_2d(name="doll") | car_2d(name="buggy") | plant_2d(name="fern")
  bind_skin_2d(mesh="part", method="geodesic"|"harmonic", res=64, stiffness=0.5, mode="cor"|"dqs"|"lbs")
  joint("j", parent="a", child="b", type="revolute"|"prismatic"|"distance"|"spring"|"wheel"|"weld"|"fixed", at=(x,y), axis=(ax,ay), range=(lo,hi), stiffness=K, damping=D)
  loop_pin("name", a="l1", b="l2", at=(x,y)) | gear_couple("g", master="j1", slave="j2", ratio=-2.0) | piston("p", ...)
  ik_constraint("name", bones=["b1","b2"], target=(x,y), bend=1|-1, soft=0.04, stretch=false, max_stretch=1.3)
  path_constraint("name", bones=[...], pts=[(x,y),...], closed=false) | aim_constraint("name", bone="b", target="t", mix=1.0)
  Motion 2D: animate(...) | simulate_2d(substeps=8) | actuate(...) | ik_track("link", tip=(x,y), path=[(x,y),...], bend=1, soft=0.04, stretch=false, solver="2bone"|"fabrik"|"sdls")
    | walk_cycle(...) | jump_cycle(...) | wind_sway(...) | secondary_chain(...) | squash_stretch(bones=[...], amount=0.15)
    | keyframe(time=0.5, link="b", at=(x,y), angle=deg, scale=(sx,sy), shear=(shx,shy)) | draw_order(time=0.5, order=[...])
    | policy_rollout("pol2d.bdpol.json", ...) | policy_blend("pol2d.bdpol.json", ...) | smooth(...) | avoid_collisions(...) | lint(swept_collision=true, skin_fold=true, foot_slide=true)
  2D<->3D Bridge: extrude_3d(depth=0.05) | project_2d(plane="xz"|"xy")
  Cloth (3D & 2D): cloth_cape(...) | cloth_skirt(...) | cloth_panel(...) | cloth_hair(...) | cloth_sim(wind=..., gust=..., substeps=8)
  Gamedev (3D & 2D): socket("name", parent="bone", at=...) | equip("sword"|"greatsword"|"axe"|"staff"|"shield"|"rifle"|"<custom_part>", socket="weapon_R")
    | look_at(target=..., weight=1.0) | two_hand_grip(arm="left") | foot_lock(thresh=0.05) | polish_motion(passes=4)
    | idle_breathe(amp=1.0) | run_cycle(speed=3.2, stride=1.25) | swing_attack(arm="right"|"left", damage=25, radius=0.22) | hit_react(dir=..., strength=1.0)
    | ragdoll_death(at=0.15, duration=0.85, impulse=...) | pair_scene(clip_a, clip_b, offset_a=..., offset_b=..., sync_hitbox=true)
    | blink_cycle(interval=2.6, duration=0.18) | lip_sync("Hold the line!", at=0.05, cps=12)
    | jump_arc(height=0.65, forward=0.6) | dodge_roll(dir=..., distance=1.35) | crouch_walk(...) | strafe_pack(eight_way=false)
    | quadruped_rig("wolf") | quadruped_gait("trot"|"gallop", speed=4.2) | scale_rig(0.65)
    | mirror_clip(name=...) | additive_layer(overlay, mask=[...], weight=1.0) | root_motion("extract"|"in_place")
    | load_anim("mocap.glb") | retarget(src_clip, foot_lock=true) | state_machine(entry="idle", transitions=[("idle","run",0.15,"speed>0.5")])
    | event("name", at=0.2, value=...) | hitbox("name", bone="forearm_R", from=0.18, to=0.35, radius=0.22, damage=25, kind="hitbox"|"hurtbox"|"iframe")
    | swap_slot("slot_head", at=0.2, attachment="blink") | pack_clips([idle, walk, run, attack])
  Props & Ropes: rope_3d("r", from=..., to=..., segments=8, pin_end=false) | prop_chest("c") | prop_door("d")
    | rope_2d("r", from=..., to=..., segments=8, pin_end=false) | prop_chest_2d("c") | prop_sign("s")
  Exports: .png, .glb, .godot.glb, .godot.tscn, .unity.glb, .ue.glb, .usda, .mjcf, .urdf, .svg, .anim.svg, .spine.json, .godot2d.tscn, .unity2d.json, .bd2d.json
"#;

/// GBNF grammar for constrained LLM decoding (`bonedry spec --gbnf`).
pub const GBNF_GRAMMAR: &str = r#"root        ::= ws stmt*
stmt        ::= assign | expr_stmt
assign      ::= ident ws "=" ws pipe_expr nl
expr_stmt   ::= pipe_expr nl
pipe_expr   ::= call_expr (ws "|" ws call_expr)*
call_expr   ::= ident ws "(" ws arg_list? ws ")" | ident
arg_list    ::= arg (ws "," ws arg)* (ws ",")?
arg         ::= ident ws "=" ws value | value
value       ::= tuple | list | string | bool | num_expr | ident
tuple       ::= "(" ws value (ws "," ws value)+ ws ")"
list        ::= "[" ws (value (ws "," ws value)* (ws ",")?)? ws "]"
num_expr    ::= term (ws ("+" | "-") ws term)*
term        ::= factor (ws ("*" | "/") ws factor)*
factor      ::= "-" factor | "(" ws num_expr ws ")" | math_call | number | ident
math_call   ::= ("sin"|"cos"|"sqrt"|"abs"|"min"|"max") ws "(" ws num_expr (ws "," ws num_expr)* ws ")"
string      ::= "\"" [^"\\\n]* "\""
bool        ::= "true" | "false"
number      ::= [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ident       ::= [a-zA-Z_] [a-zA-Z0-9_]*
ws          ::= ([ \t\r\n] | "//" [^\n]*)*
nl          ::= ([ \t]* ("\n" | ";") ws) | ws
"#;

#[derive(Debug, Clone)]
pub struct Program {
    pub stmts: Vec<Stmt>,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Assign { name: String, expr: PipeExpr },
    Expr(PipeExpr),
}

#[derive(Debug, Clone)]
pub struct PipeExpr {
    pub stages: Vec<CallExpr>,
}

#[derive(Debug, Clone)]
pub struct CallExpr {
    pub name: String,
    pub is_bare_ident: bool,
    pub args: Vec<Arg>,
}

#[derive(Debug, Clone)]
pub struct Arg {
    pub key: Option<String>,
    pub value: Value,
}

#[derive(Debug, Clone)]
pub enum Value {
    Number(f64),
    Bool(bool),
    Str(String),
    Ident(String),
    Tuple(Vec<Value>),
    List(Vec<Value>),
}

impl Value {
    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            Value::Number(n) => Ok(*n),
            _ => Err(format!("expected number, got {self:?}")),
        }
    }

    pub fn as_bool(&self) -> Result<bool, String> {
        match self {
            Value::Bool(b) => Ok(*b),
            _ => Err(format!("expected bool, got {self:?}")),
        }
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            Value::Str(s) | Value::Ident(s) => Ok(s.as_str()),
            _ => Err(format!("expected string/ident, got {self:?}")),
        }
    }

    pub fn as_vec2(&self) -> Result<Vec2, String> {
        match self {
            Value::Tuple(v) if v.len() == 2 => Ok(Vec2::new(v[0].as_f64()?, v[1].as_f64()?)),
            _ => Err(format!("expected 2-tuple (x,y), got {self:?}")),
        }
    }

    pub fn as_vec3(&self) -> Result<Vec3, String> {
        match self {
            Value::Tuple(v) if v.len() == 3 => {
                Ok(Vec3::new(v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?))
            }
            _ => Err(format!("expected 3-tuple (x,y,z), got {self:?}")),
        }
    }

    pub fn as_pair_f64(&self) -> Result<(f64, f64), String> {
        match self {
            Value::Tuple(v) if v.len() == 2 => Ok((v[0].as_f64()?, v[1].as_f64()?)),
            _ => Err(format!("expected 2-tuple (a,b), got {self:?}")),
        }
    }

    pub fn as_list(&self) -> Result<&[Value], String> {
        match self {
            Value::List(v) => Ok(v.as_slice()),
            _ => Err(format!("expected list [...], got {self:?}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Num(f64),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Eq,
    Pipe,
    Plus,
    Minus,
    Star,
    Slash,
    Newline,
    Semi,
    Eof,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => i += 1,
            b'\n' => {
                toks.push(Tok::Newline);
                i += 1;
            }
            b';' => {
                toks.push(Tok::Semi);
                i += 1;
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'#' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            b'[' => {
                toks.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                toks.push(Tok::RBracket);
                i += 1;
            }
            b',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            b'=' => {
                toks.push(Tok::Eq);
                i += 1;
            }
            b'|' => {
                toks.push(Tok::Pipe);
                i += 1;
            }
            b'+' => {
                toks.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                toks.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                toks.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                toks.push(Tok::Slash);
                i += 1;
            }
            b'"' => {
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\n' {
                        return Err("unterminated string literal".into());
                    }
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err("unterminated string literal".into());
                }
                let s = std::str::from_utf8(&bytes[start..i])
                    .map_err(|e| e.to_string())?
                    .to_string();
                toks.push(Tok::Str(s));
                i += 1;
            }
            c if c.is_ascii_digit() => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_digit()
                        || bytes[i] == b'.'
                        || bytes[i] == b'e'
                        || bytes[i] == b'E'
                        || ((bytes[i] == b'+' || bytes[i] == b'-')
                            && i > start
                            && (bytes[i - 1] == b'e' || bytes[i - 1] == b'E')))
                {
                    i += 1;
                }
                let s = std::str::from_utf8(&bytes[start..i]).map_err(|e| e.to_string())?;
                let n: f64 = s.parse().map_err(|_| format!("invalid number '{s}'"))?;
                toks.push(Tok::Num(n));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                }
                let s = std::str::from_utf8(&bytes[start..i])
                    .map_err(|e| e.to_string())?
                    .to_string();
                toks.push(Tok::Ident(s));
            }
            other => {
                return Err(format!("unexpected character '{}' in DSL", other as char));
            }
        }
    }
    toks.push(Tok::Eof);
    Ok(toks)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }

    fn peek_non_nl(&self) -> &Tok {
        let mut p = self.pos;
        while matches!(self.toks.get(p), Some(Tok::Newline)) {
            p += 1;
        }
        self.toks.get(p).unwrap_or(&Tok::Eof)
    }

    fn bump(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn skip_seps(&mut self) {
        while matches!(self.peek(), Tok::Newline | Tok::Semi) {
            self.bump();
        }
    }

    fn skip_nls(&mut self) {
        while matches!(self.peek(), Tok::Newline) {
            self.bump();
        }
    }

    fn parse_program(&mut self) -> Result<Program, String> {
        let mut stmts = Vec::new();
        self.skip_seps();
        while !matches!(self.peek(), Tok::Eof) {
            let stmt = self.parse_stmt()?;
            stmts.push(stmt);
            self.skip_seps();
        }
        Ok(Program { stmts })
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        if let Tok::Ident(name) = self.peek().clone() {
            if matches!(self.toks.get(self.pos + 1), Some(Tok::Eq)) {
                self.bump();
                self.bump();
                self.skip_nls();
                let expr = self.parse_pipe_expr()?;
                return Ok(Stmt::Assign { name, expr });
            }
        }
        Ok(Stmt::Expr(self.parse_pipe_expr()?))
    }

    fn parse_pipe_expr(&mut self) -> Result<PipeExpr, String> {
        let mut stages = vec![self.parse_call_expr()?];
        while matches!(self.peek_non_nl(), Tok::Pipe) {
            self.skip_nls();
            self.bump(); // '|'
            self.skip_nls();
            stages.push(self.parse_call_expr()?);
        }
        Ok(PipeExpr { stages })
    }

    fn parse_call_expr(&mut self) -> Result<CallExpr, String> {
        let name = match self.bump() {
            Tok::Ident(s) => s,
            other => return Err(format!("expected identifier, got {other:?}")),
        };
        if matches!(self.peek(), Tok::LParen) {
            self.bump();
            let mut args = Vec::new();
            self.skip_nls();
            while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
                args.push(self.parse_arg()?);
                self.skip_nls();
                if matches!(self.peek(), Tok::Comma) {
                    self.bump();
                    self.skip_nls();
                } else {
                    break;
                }
            }
            if !matches!(self.bump(), Tok::RParen) {
                return Err(format!("expected ')' closing call to '{name}'"));
            }
            Ok(CallExpr { name, is_bare_ident: false, args })
        } else {
            Ok(CallExpr { name, is_bare_ident: true, args: Vec::new() })
        }
    }

    fn parse_arg(&mut self) -> Result<Arg, String> {
        if let Tok::Ident(k) = self.peek().clone() {
            if matches!(self.toks.get(self.pos + 1), Some(Tok::Eq)) {
                self.bump();
                self.bump();
                self.skip_nls();
                let value = self.parse_value()?;
                return Ok(Arg { key: Some(k), value });
            }
        }
        let value = self.parse_value()?;
        Ok(Arg { key: None, value })
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_nls();
        match self.peek().clone() {
            Tok::Str(s) => {
                self.bump();
                Ok(Value::Str(s))
            }
            Tok::LBracket => {
                self.bump();
                let mut items = Vec::new();
                self.skip_nls();
                while !matches!(self.peek(), Tok::RBracket | Tok::Eof) {
                    items.push(self.parse_value()?);
                    self.skip_nls();
                    if matches!(self.peek(), Tok::Comma) {
                        self.bump();
                        self.skip_nls();
                    } else {
                        break;
                    }
                }
                if !matches!(self.bump(), Tok::RBracket) {
                    return Err("expected ']'".into());
                }
                Ok(Value::List(items))
            }
            Tok::LParen => {
                // Distinguish tuple `(a, b, ...)` from parenthesized arithmetic `(a + b)`.
                let saved = self.pos;
                self.bump();
                self.skip_nls();
                let first = self.parse_value()?;
                self.skip_nls();
                if matches!(self.peek(), Tok::Comma) {
                    let mut elems = vec![first];
                    while matches!(self.peek(), Tok::Comma) {
                        self.bump();
                        self.skip_nls();
                        if matches!(self.peek(), Tok::RParen) {
                            break;
                        }
                        elems.push(self.parse_value()?);
                        self.skip_nls();
                    }
                    if !matches!(self.bump(), Tok::RParen) {
                        return Err("expected ')' closing tuple".into());
                    }
                    Ok(Value::Tuple(elems))
                } else {
                    self.pos = saved;
                    Ok(Value::Number(self.parse_num_expr()?))
                }
            }
            Tok::Ident(ref s) if s == "true" => {
                self.bump();
                Ok(Value::Bool(true))
            }
            Tok::Ident(ref s) if s == "false" => {
                self.bump();
                Ok(Value::Bool(false))
            }
            Tok::Ident(ref s)
                if matches!(
                    s.as_str(),
                    "pi" | "sin" | "cos" | "sqrt" | "abs" | "min" | "max"
                ) =>
            {
                Ok(Value::Number(self.parse_num_expr()?))
            }
            Tok::Ident(s) => {
                self.bump();
                Ok(Value::Ident(s))
            }
            Tok::Num(_) | Tok::Minus | Tok::Plus => Ok(Value::Number(self.parse_num_expr()?)),
            other => Err(format!("unexpected token in value: {other:?}")),
        }
    }

    fn parse_num_expr(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_term()?;
        loop {
            match self.peek() {
                Tok::Plus => {
                    self.bump();
                    lhs += self.parse_term()?;
                }
                Tok::Minus => {
                    self.bump();
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_factor()?;
        loop {
            match self.peek() {
                Tok::Star => {
                    self.bump();
                    lhs *= self.parse_factor()?;
                }
                Tok::Slash => {
                    self.bump();
                    let rhs = self.parse_factor()?;
                    if rhs.abs() < 1e-18 {
                        return Err("division by zero in DSL expression".into());
                    }
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_factor(&mut self) -> Result<f64, String> {
        match self.bump() {
            Tok::Minus => Ok(-self.parse_factor()?),
            Tok::Plus => self.parse_factor(),
            Tok::Num(n) => Ok(n),
            Tok::LParen => {
                let v = self.parse_num_expr()?;
                if !matches!(self.bump(), Tok::RParen) {
                    return Err("expected ')'".into());
                }
                Ok(v)
            }
            Tok::Ident(s) if s == "pi" => Ok(std::f64::consts::PI),
            Tok::Ident(func) => {
                if !matches!(self.bump(), Tok::LParen) {
                    return Err(format!("expected '(' after math function '{func}'"));
                }
                let mut args = vec![self.parse_num_expr()?];
                while matches!(self.peek(), Tok::Comma) {
                    self.bump();
                    args.push(self.parse_num_expr()?);
                }
                if !matches!(self.bump(), Tok::RParen) {
                    return Err(format!("expected ')' after '{func}' arguments"));
                }
                match func.as_str() {
                    "sin" => Ok(args[0].sin()),
                    "cos" => Ok(args[0].cos()),
                    "sqrt" => Ok(args[0].sqrt()),
                    "abs" => Ok(args[0].abs()),
                    "min" if args.len() == 2 => Ok(args[0].min(args[1])),
                    "max" if args.len() == 2 => Ok(args[0].max(args[1])),
                    _ => Err(format!("unknown math function '{func}'")),
                }
            }
            other => Err(format!("expected numeric factor, got {other:?}")),
        }
    }
}

pub fn parse_program(src: &str) -> Result<Program, String> {
    let toks = tokenize(src)?;
    let mut parser = Parser { toks, pos: 0 };
    parser.parse_program()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multiline_pipe_script() {
        let src = r#"
units("m")
asm = assembly()
  | part_box("base", size=(0.3, 0.3, 0.1), at=(0, 0, 0.05))
  | part_cyl("arm", r=0.04, h=0.4, axis=z, at=(0, 0, 0.3))
rig = asm
  | rig_from_parts(root="base")
  | joint("shoulder", parent="base", child="arm", type="hinge", anchor=(0,0,0.1), axis=(0,1,0), range=(-90, 90))
  | auto_inertia(density=2700)
clip = animate(rig, duration=2.0, fps=60, loop=true)
  | actuate("shoulder", from=-45, to=45, ease="cubic", cyclic=true)
  | smooth(mode="spring", halflife=0.05)
export(rig, clip, out=["strip.png", "arm.glb", "arm.mjcf", "arm.urdf"])
"#;
        let prog = parse_program(src).expect("should parse");
        assert_eq!(prog.stmts.len(), 5);
    }
}
