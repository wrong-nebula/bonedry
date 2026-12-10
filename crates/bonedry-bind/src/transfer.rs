//! Coincident-vertex welding and closest-surface transfer of sparse skin weights.
use bonedry_core::{LinkId, RigGraph, SkinnedMesh, Transform, TriMesh, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub(crate) fn validate_palette(rig: &RigGraph, links: &[LinkId]) -> Result<(), String> {
    if links.is_empty() || links.len() > usize::from(u16::MAX) + 1 {
        return Err("expected between 1 and 65536 skin joints".into());
    }
    if links.iter().any(|j| j.0 >= rig.links.len()) {
        return Err("skin joint is missing from the rig".into());
    }
    Ok(())
}

// Callers accumulate contributions to each joint before truncating.
pub(crate) fn pack_weights(
    entries: &mut [(u16, f64)],
    max_influences: usize,
) -> Option<([u16; 4], [f32; 4])> {
    entries.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let top = &entries[..entries.len().min(max_influences.clamp(1, 4))];
    let sum: f64 = top.iter().map(|e| e.1).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return None;
    }

    // Apportion 2^24 units by largest remainder. Every stored f32 and every
    // partial sum is exactly representable, including after promotion to f64.
    const UNITS: u32 = 1 << 24;
    let mut units = [0u32; 4];
    let mut remainder = [(0usize, 0.0); 4];
    let mut joints = [0; 4];
    for (k, &(joint, weight)) in top.iter().enumerate() {
        let share = (weight / sum) * f64::from(UNITS);
        units[k] = share.floor() as u32;
        remainder[k] = (k, share.fract());
        joints[k] = joint;
    }
    let missing = UNITS - units.iter().sum::<u32>();
    remainder[..top.len()].sort_by(|a, b| b.1.total_cmp(&a.1));
    for &(k, _) in remainder.iter().take(missing as usize) {
        units[k] += 1;
    }
    Some((joints, units.map(|u| u as f32 / UNITS as f32)))
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while i != parent[i] {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

pub(crate) fn seam_clusters(positions: &[Vec3], eps: f64) -> Vec<Vec<usize>> {
    if eps.is_nan() || eps < 0.0 {
        return Vec::new();
    }
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    let mut parent: Vec<_> = (0..positions.len()).collect();
    let pitch = eps.max(1e-7);
    for (i, &p) in positions.iter().enumerate() {
        let [x, y, z] = [p.x, p.y, p.z].map(|v| (v / pitch).floor() as i64);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let cell = [
                        x.saturating_add(dx),
                        y.saturating_add(dy),
                        z.saturating_add(dz),
                    ];
                    if let Some(bucket) = grid.get(&cell) {
                        for &j in bucket {
                            if (p - positions[j]).length_sq() <= eps * eps {
                                let a = root(&mut parent, i);
                                let b = root(&mut parent, j);
                                parent[a.max(b)] = a.min(b);
                            }
                        }
                    }
                }
            }
        }
        grid.entry([x, y, z]).or_default().push(i);
    }
    let mut groups = BTreeMap::new();
    for i in 0..positions.len() {
        let first = root(&mut parent, i);
        if first != i {
            groups.entry(first).or_insert_with(|| vec![first]).push(i);
        }
    }
    groups.into_values().collect()
}

pub(crate) fn unify_clusters(skinned: &mut SkinnedMesh, clusters: &[Vec<usize>], max: usize) {
    for group in clusters {
        let mut totals = BTreeMap::new();
        for &v in group {
            for (j, w) in skinned.joints[v].into_iter().zip(skinned.weights[v]) {
                if w > 0.0 {
                    *totals.entry(j).or_default() += f64::from(w);
                }
            }
        }
        // The common divisor in the cluster mean cancels at normalization.
        let mut entries: Vec<_> = totals.into_iter().collect();
        let packed = pack_weights(&mut entries, max).unwrap_or(([0; 4], [1.0, 0.0, 0.0, 0.0]));
        for &v in group {
            (skinned.joints[v], skinned.weights[v]) = packed;
        }
    }
}

/// Average and repack weights on connected clusters within the mesh-local weld radius.
/// Recomputes cached CoR centers when present. Returns the number of welded clusters.
pub fn unify_seams(skinned: &mut SkinnedMesh, weld_eps: f64, max_influences: usize) -> usize {
    let clusters = seam_clusters(&skinned.mesh.positions, weld_eps);
    unify_clusters(skinned, &clusters, max_influences);
    if !clusters.is_empty() && skinned.cor_centers.is_some() {
        skinned.cor_centers = Some(crate::compute_cor_centers(skinned));
    }
    clusters.len()
}

#[derive(Clone, Debug)]
pub struct TransferConfig {
    pub max_influences: usize,
    /// Prefer source faces aligned with the target vertex normal. -1 disables the preference.
    pub normal_alignment_min: f64,
    pub allowed_joints: Option<Vec<LinkId>>,
    /// Mesh-local weld radius applied to the transferred mesh (`Some(0.0)` welds exact matches).
    pub seam_weld_eps: Option<f64>,
    /// Recompute `cor_centers` on the transferred mesh (leave `false` if only LBS/DQS is used).
    pub recompute_cor: bool,
}

impl Default for TransferConfig {
    fn default() -> Self {
        Self {
            max_influences: 4,
            normal_alignment_min: -1.0,
            allowed_joints: None,
            seam_weld_eps: None,
            recompute_cor: false,
        }
    }
}

fn segment_parameter(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq == 0.0 {
        0.0
    } else {
        ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
    }
}

struct Triangle {
    vertices: [Vec3; 3],
    indices: [usize; 3],
    cross: Vec3,
    normal: Vec3,
}

fn unit_normal(n: Vec3) -> Vec3 {
    // Rescale before taking the length so valid small normals survive normalization.
    let largest = n.x.abs().max(n.y.abs()).max(n.z.abs());
    if largest > 0.0 && largest.is_finite() {
        (n / largest).normalize_or_zero()
    } else {
        Vec3::ZERO
    }
}

impl Triangle {
    fn project(&self, p: Vec3) -> (f64, [f64; 3]) {
        let [a, b, c] = self.vertices;
        let ap = p - a;
        let area_sq = self.cross.length_sq();
        if area_sq > 0.0 {
            let v = ap.cross(c - a).dot(self.cross) / area_sq;
            let w = (b - a).cross(ap).dot(self.cross) / area_sq;
            let u = 1.0 - v - w;
            if u >= 0.0 && v >= 0.0 && w >= 0.0 {
                return ((ap - (b - a) * v - (c - a) * w).length_sq(), [u, v, w]);
            }
        }
        // The nearest boundary point also covers collinear and collapsed triangles.
        let mut best = (f64::INFINITY, [0.0; 3]);
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let (a, b) = (self.vertices[i], self.vertices[j]);
            let t = segment_parameter(p, a, b);
            let d2 = (p - a.lerp(b, t)).length_sq();
            if d2 < best.0 {
                let mut bary = [0.0; 3];
                bary[i] = 1.0 - t;
                bary[j] = t;
                best = (d2, bary);
            }
        }
        best
    }
}

/// Interpolate weights on the closest source surface in world space.
/// Equidistant faces are resolved in source index order.
pub fn transfer_skin(
    rig: &RigGraph,
    source: &SkinnedMesh,
    target_mesh: Arc<TriMesh>,
    target_rest_world: Transform,
    cfg: &TransferConfig,
) -> Result<SkinnedMesh, String> {
    let links = &source.joint_links;
    validate_palette(rig, links)?;
    if source.mesh.indices.is_empty() {
        return Err("skin transfer requires a source triangle".into());
    }
    let positions: Vec<_> = source
        .mesh
        .positions
        .iter()
        .map(|&p| source.rest_world.transform_point(p))
        .collect();
    if positions.len() != source.weights.len() || positions.len() != source.joints.len() {
        return Err("source influence rows must match the source vertices".into());
    }
    let source_det = source.rest_world.scale.x * source.rest_world.scale.y * source.rest_world.scale.z;
    let mut triangles = Vec::with_capacity(source.mesh.indices.len());
    for face in &source.mesh.indices {
        let indices = face.map(|i| i as usize);
        if indices.iter().any(|&v| v >= positions.len()) {
            return Err("source triangle references a missing vertex".into());
        }
        let vertices = indices.map(|v| positions[v]);
        let [a, b, c] = vertices;
        let cross = (b - a).cross(c - a);
        let oriented_cross = if source_det < 0.0 { -cross } else { cross };
        triangles.push(Triangle {
            indices,
            vertices,
            cross,
            normal: unit_normal(oriented_cross),
        });
    }
    if target_mesh
        .indices
        .iter()
        .flatten()
        .any(|&i| i as usize >= target_mesh.positions.len())
    {
        return Err("target triangle references a missing vertex".into());
    }
    let allowed: Vec<_> = links
        .iter()
        .map(|id| {
            cfg.allowed_joints
                .as_ref()
                .is_none_or(|list| list.contains(id))
        })
        .collect();
    let segments: Vec<_> = links
        .iter()
        .enumerate()
        .filter(|&(j, _)| allowed[j])
        .map(|(j, &id)| (j as u16, rig.bone_segment_world(id)))
        .collect();
    if segments.is_empty() {
        return Err("no allowed joint in the source skin palette".into());
    }

    let mut joints = Vec::with_capacity(target_mesh.positions.len());
    let mut weights = Vec::with_capacity(target_mesh.positions.len());
    // Inverse-transpose of target scale (rescaled to avoid overflow, sign-corrected for reflections).
    let s = target_rest_world.scale;
    let s_max = s.x.abs().max(s.y.abs()).max(s.z.abs());
    let normal_scale = if s_max > 0.0 && s_max.is_finite() {
        let sn = s / s_max;
        let cof = Vec3::new(sn.y * sn.z, sn.x * sn.z, sn.x * sn.y);
        if sn.x * sn.y * sn.z < 0.0 { -cof } else { cof }
    } else {
        Vec3::ZERO
    };
    for (v, &local) in target_mesh.positions.iter().enumerate() {
        let p = target_rest_world.transform_point(local);
        let normal = target_mesh
            .normals
            .get(v)
            .map(|n| unit_normal(target_rest_world.transform_dir(n.comp_mul(normal_scale))))
            .unwrap_or(Vec3::ZERO);
        let prefer_aligned = cfg.normal_alignment_min > -1.0 && normal.length_sq() > 0.0;
        let mut best = None;
        let mut closest = f64::INFINITY;
        let mut have_aligned = false;
        for tri in &triangles {
            let aligned = prefer_aligned
                && tri.normal.length_sq() > 0.0
                && normal.dot(tri.normal) >= cfg.normal_alignment_min;
            if have_aligned && !aligned {
                continue;
            }
            let (d2, bary) = tri.project(p);
            if d2.is_finite() && ((aligned && !have_aligned) || d2 < closest) {
                closest = d2;
                best = Some((tri, bary));
                have_aligned = aligned;
            }
        }
        let (tri, bary) =
            best.ok_or_else(|| format!("no finite source projection for vertex {v}"))?;
        let mut entries: Vec<(u16, f64)> = Vec::with_capacity(12);
        for (corner, t) in tri.indices.into_iter().zip(bary) {
            for (joint, w) in source.joints[corner]
                .into_iter()
                .zip(source.weights[corner])
            {
                if w <= 0.0 || t <= 0.0 {
                    continue;
                }
                if *allowed
                    .get(joint as usize)
                    .ok_or("source weight references a missing joint")?
                {
                    let value = t * f64::from(w);
                    if let Some(entry) = entries.iter_mut().find(|e| e.0 == joint) {
                        entry.1 += value;
                    } else {
                        entries.push((joint, value));
                    }
                }
            }
        }
        let (j, w) = pack_weights(&mut entries, cfg.max_influences).unwrap_or_else(|| {
            let mut nearest = segments[0].0;
            let mut distance = f64::INFINITY;
            for &(j, (a, b)) in &segments {
                let d2 = (p - a.lerp(b, segment_parameter(p, a, b))).length_sq();
                if d2 < distance {
                    distance = d2;
                    nearest = j;
                }
            }
            ([nearest, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
        });
        joints.push(j);
        weights.push(w);
    }
    let mut out = SkinnedMesh {
        name: target_mesh.name.clone(),
        mesh: target_mesh,
        rest_world: target_rest_world,
        inverse_bind_transforms: links
            .iter()
            .map(|id| {
                rig.links[id.0]
                    .rest_world
                    .inverse_rigid()
                    .compose(&target_rest_world)
            })
            .collect(),
        joint_links: links.clone(),
        joints,
        weights,
        cor_centers: None,
        deform_mode: source.deform_mode,
    };
    if let Some(eps) = cfg.seam_weld_eps {
        unify_seams(&mut out, eps, cfg.max_influences);
    }
    if cfg.recompute_cor {
        out.cor_centers = Some(crate::compute_cor_centers(&out));
    }
    Ok(out)
}
