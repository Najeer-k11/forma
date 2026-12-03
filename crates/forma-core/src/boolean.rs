//! Ultra-fast, zero-HashMap, tolerance-guided BVH-localized CSG boolean engine
//! with deterministic repair pipeline and perturbation retry.
//!
//! Algorithm (inspired by Zhou et al. 2016 "Mesh Arrangements for Solid Geometry"):
//! 1. Normalize operands into a shared unit cube around their combined AABB center so all
//!    floating-point tolerances stay scale-invariant across arbitrary part dimensions.
//! 2. Build lightweight flat binary AABB-BVHs over triangles of A and B (~20-50 us).
//! 3. Partition A into A_hit (triangles whose AABB overlaps at least one triangle of B)
//!    and A_far (guaranteed non-intersecting!). Do the same for B -> B_hit, B_far.
//! 4. Classify A_far against solid B (and B_far against solid A) in O(log N) per triangle
//!    using BVH-accelerated ray-parity / Generalized Winding Number (no splitting ever!).
//! 5. Subdivide ONLY each triangle `ta` in A_hit against ONLY the ~2-8 triangles `tb` of B
//!    that actually overlap `ta`'s AABB (and vice versa for B_hit) using stack-inline
//!    `SmallVec<[Vec3; 8]>` polygons — zero global BSP fragmentation, zero String clones!
//! 6. Classify each tiny subdivided fragment via BVH winding number (with coplanar
//!    normal tie-breaking when a fragment lies on a face of the opposing mesh).
//! 7. Sort-based spatial vertex welding + deterministic opposing-tri cancellation +
//!    spatial-grid T-junction elimination + seam snapping + folded-flap pruning.
//! 8. Deterministic perturbation retry (2 nudged `(shift, scale)` attempts) on grazing curved seams,
//!    un-normalizing the final mesh back to world coordinates.

use crate::math::{Aabb, Vec3};
use crate::mesh::{edge_key, Face, LineageId, PolyMesh};
use smallvec::SmallVec;
use std::collections::HashSet;
use std::f64::consts::PI;

const PLANE_EPS: f64 = 1e-7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoolOp {
    Union,
    Difference,
    Intersect,
}

#[derive(Debug, Clone, Copy)]
struct Tri {
    v: [Vec3; 3],
    normal: Vec3,
    w: f64,
    aabb: Aabb,
    centroid: Vec3,
    tag_idx: u32,
    lineage: LineageId,
    mat_id: u16,
}

impl Tri {
    #[inline]
    fn from_verts(v0: Vec3, v1: Vec3, v2: Vec3, tag_idx: u32, lineage: LineageId, mat_id: u16) -> Option<Self> {
        let n = (v1 - v0).cross(v2 - v0);
        let l = n.len();
        if l < 1e-13 {
            return None;
        }
        let normal = n / l;
        let w = normal.dot(v0);
        let aabb = Aabb {
            min: v0.min(v1).min(v2),
            max: v0.max(v1).max(v2),
        };
        let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
        Some(Self {
            v: [v0, v1, v2],
            normal,
            w,
            aabb,
            centroid,
            tag_idx,
            lineage,
            mat_id,
        })
    }
}

/// Flat array-backed binary AABB-BVH for O(log N) triangle overlap & ray/winding queries.
struct BvhNode {
    aabb: Aabb,
    left: u32,  // if count > 0, start index into `indices`; else left child node index
    right: u32, // right child node index (unused for leaf)
    count: u32, // > 0 => leaf
}

struct TriBvh {
    nodes: Vec<BvhNode>,
    indices: Vec<u32>,
    root_aabb: Aabb,
}

impl TriBvh {
    fn build(tris: &[Tri]) -> Self {
        let n = tris.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                indices: Vec::new(),
                root_aabb: Aabb::empty(),
            };
        }
        let mut indices: Vec<u32> = (0..n as u32).collect();
        let mut nodes = Vec::with_capacity(n * 2);
        Self::build_rec(tris, &mut indices, &mut nodes, 0, n);
        let root_aabb = nodes[0].aabb;
        Self {
            nodes,
            indices,
            root_aabb,
        }
    }

    fn build_rec(tris: &[Tri], indices: &mut [u32], nodes: &mut Vec<BvhNode>, start: usize, end: usize) -> u32 {
        let mut aabb = Aabb::empty();
        let mut cmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut cmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &idx in &indices[start..end] {
            let t = &tris[idx as usize];
            aabb.min = aabb.min.min(t.aabb.min);
            aabb.max = aabb.max.max(t.aabb.max);
            cmin = cmin.min(t.centroid);
            cmax = cmax.max(t.centroid);
        }
        let count = end - start;
        let node_idx = nodes.len() as u32;
        nodes.push(BvhNode {
            aabb,
            left: start as u32,
            right: 0,
            count: count as u32,
        });
        if count <= 4 {
            return node_idx;
        }
        let ext = cmax - cmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let split_val = match axis {
            0 => 0.5 * (cmin.x + cmax.x),
            1 => 0.5 * (cmin.y + cmax.y),
            _ => 0.5 * (cmin.z + cmax.z),
        };
        let mut mid = start;
        for i in start..end {
            let c = tris[indices[i] as usize].centroid;
            let cv = match axis {
                0 => c.x,
                1 => c.y,
                _ => c.z,
            };
            if cv < split_val {
                indices.swap(i, mid);
                mid += 1;
            }
        }
        if mid == start || mid == end {
            mid = start + count / 2;
        }
        let left = Self::build_rec(tris, indices, nodes, start, mid);
        let right = Self::build_rec(tris, indices, nodes, mid, end);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        nodes[node_idx as usize].count = 0;
        node_idx
    }

    /// Collect all triangle indices whose AABB overlaps `query` (within `eps`).
    fn query_aabb(&self, query: &Aabb, eps: f64, out: &mut Vec<u32>) {
        out.clear();
        if self.nodes.is_empty() || !self.root_aabb.overlaps(query, eps) {
            return;
        }
        let mut stack: SmallVec<[u32; 64]> = SmallVec::new();
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if !node.aabb.overlaps(query, eps) {
                continue;
            }
            if node.count > 0 {
                let s = node.left as usize;
                let e = s + node.count as usize;
                out.extend_from_slice(&self.indices[s..e]);
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }

    /// Fast O(log N) exact ray-parity inside test along a non-axis-aligned golden-ratio ray.
    /// If ray 1 grazes an edge/vertex, tries a second independent irrational ray in O(log N)
    /// before falling back to exact Generalized Winding Number.
    fn point_inside(&self, tris: &[Tri], p: Vec3) -> bool {
        if self.nodes.is_empty() || !self.root_aabb.overlaps(&Aabb { min: p, max: p }, 1e-6) {
            return false;
        }
        const RAYS: [(Vec3, Vec3); 2] = [
            (
                Vec3 { x: 0.7310552815, y: 0.5178911243, z: 0.4442371891 },
                Vec3 { x: 1.0 / 0.7310552815, y: 1.0 / 0.5178911243, z: 1.0 / 0.4442371891 },
            ),
            (
                Vec3 { x: 0.3917284512, y: 0.8129471638, z: 0.4309184726 },
                Vec3 { x: 1.0 / 0.3917284512, y: 1.0 / 0.8129471638, z: 1.0 / 0.4309184726 },
            ),
        ];

        let mut stack: SmallVec<[u32; 64]> = SmallVec::new();
        for &(ray_dir, inv_dir) in &RAYS {
            let mut hits = 0u32;
            let mut grazing = false;
            stack.clear();
            stack.push(0);
            while let Some(ni) = stack.pop() {
                let node = &self.nodes[ni as usize];
                if !ray_hits_aabb(p, inv_dir, &node.aabb) {
                    continue;
                }
                if node.count > 0 {
                    let s = node.left as usize;
                    let e = s + node.count as usize;
                    for &ti in &self.indices[s..e] {
                        let t = &tris[ti as usize];
                        if !ray_hits_aabb_padded(p, inv_dir, &t.aabb, 1e-4) {
                            continue;
                        }
                        match ray_tri_intersect(p, ray_dir, t.v[0], t.v[1], t.v[2]) {
                            RayHit::Hit => hits += 1,
                            RayHit::Graze => {
                                grazing = true;
                                break;
                            }
                            RayHit::Miss => {}
                        }
                    }
                    if grazing {
                        break;
                    }
                } else {
                    stack.push(node.left);
                    stack.push(node.right);
                }
            }
            if !grazing {
                return (hits & 1) == 1;
            }
        }
        // Exact Generalized Winding Number fallback (Jacobson et al. 2013)
        winding_number(tris, p).abs() > 0.5
    }
}

#[inline]
fn ray_hits_aabb(p: Vec3, inv_d: Vec3, bb: &Aabb) -> bool {
    // Since inv_d > 0 on all 3 axes, tmin/tmax are branchless!
    let tx0 = (bb.min.x - p.x) * inv_d.x;
    let tx1 = (bb.max.x - p.x) * inv_d.x;
    let ty0 = (bb.min.y - p.y) * inv_d.y;
    let ty1 = (bb.max.y - p.y) * inv_d.y;
    let tz0 = (bb.min.z - p.z) * inv_d.z;
    let tz1 = (bb.max.z - p.z) * inv_d.z;
    let tmin = tx0.max(ty0).max(tz0);
    let tmax = tx1.min(ty1).min(tz1);
    tmax >= tmin.max(0.0) - 1e-9
}

/// Conservative padded slab test (pad >> all ray_tri_intersect tolerances) used as a
/// pure Miss-prefilter: never rejects a triangle that could report Hit or Graze.
#[inline]
fn ray_hits_aabb_padded(p: Vec3, inv_d: Vec3, bb: &Aabb, pad: f64) -> bool {
    let tx0 = (bb.min.x - pad - p.x) * inv_d.x;
    let tx1 = (bb.max.x + pad - p.x) * inv_d.x;
    let ty0 = (bb.min.y - pad - p.y) * inv_d.y;
    let ty1 = (bb.max.y + pad - p.y) * inv_d.y;
    let tz0 = (bb.min.z - pad - p.z) * inv_d.z;
    let tz1 = (bb.max.z + pad - p.z) * inv_d.z;
    let tmin = tx0.max(ty0).max(tz0);
    let tmax = tx1.min(ty1).min(tz1);
    tmax >= tmin.max(0.0)
}

enum RayHit {
    Miss,
    Hit,
    Graze,
}

#[inline]
fn ray_tri_intersect(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> RayHit {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-11 {
        // Ray parallel to triangle plane
        let dist = (orig - v0).dot(e1.cross(e2).normalized()).abs();
        return if dist < 1e-7 { RayHit::Graze } else { RayHit::Miss };
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if u < -1e-6 || u > 1.0 + 1e-6 {
        return RayHit::Miss;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return RayHit::Miss;
    }
    let t = f * e2.dot(q);
    if t < -1e-6 {
        return RayHit::Miss;
    }
    if t < 1e-6 || u < 1e-6 || v < 1e-6 || u + v > 1.0 - 1e-6 {
        return RayHit::Graze;
    }
    RayHit::Hit
}

fn winding_number(tris: &[Tri], p: Vec3) -> f64 {
    let mut sum = 0.0;
    for t in tris {
        let a = t.v[0] - p;
        let b = t.v[1] - p;
        let c = t.v[2] - p;
        let la = a.len();
        let lb = b.len();
        let lc = c.len();
        let det = a.dot(b.cross(c));
        let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        sum += 2.0 * det.atan2(denom);
    }
    sum / (4.0 * PI)
}

/// Compute the 1D interval `[min, max]` along `dir` where triangle `v` intersects a plane
/// given vertex signed distances `d` to that plane. Returns `None` if all vertices are
/// strictly on one side of the plane.
#[inline]
fn tri_plane_interval(v: &[Vec3; 3], d: [f64; 3], dir: Vec3) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut any = false;
    for i in 0..3 {
        let di = d[i];
        if di.abs() <= PLANE_EPS {
            let t = dir.dot(v[i]);
            lo = lo.min(t);
            hi = hi.max(t);
            any = true;
        }
        let j = (i + 1) % 3;
        let dj = d[j];
        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let s = (di / (di - dj)).clamp(0.0, 1.0);
            let p = v[i].lerp(v[j], s);
            let t = dir.dot(p);
            lo = lo.min(t);
            hi = hi.max(t);
            any = true;
        }
    }
    if any { Some((lo, hi)) } else { None }
}

/// Fast 2D Separating Axis Test for two coplanar triangles sharing normal `n`.
#[inline]
fn coplanar_tris_overlap(ta: &Tri, tb: &Tri) -> bool {
    let n = ta.normal;
    for (p, q) in [(ta, tb), (tb, ta)] {
        for i in 0..3 {
            let a = p.v[i];
            let b = p.v[(i + 1) % 3];
            let c = p.v[(i + 2) % 3];
            // Outward normal in plane
            let mut en = (b - a).cross(n);
            if en.dot(c - a) > 0.0 {
                en = -en;
            }
            let l = en.len();
            if l < 1e-12 {
                continue;
            }
            let en = en / l;
            let w = en.dot(a);
            if en.dot(q.v[0]) - w > PLANE_EPS
                && en.dot(q.v[1]) - w > PLANE_EPS
                && en.dot(q.v[2]) - w > PLANE_EPS
            {
                return false;
            }
        }
    }
    true
}

type PolyVerts = SmallVec<[Vec3; 8]>;

/// Split a convex polygon (moved by value with cached AABB — zero clones when unsplit!) by plane
/// `(n, w)` ONLY IF its AABB overlaps `cut_aabb` AND its cut segment along `line_dir` overlaps
/// `[seg_lo, seg_hi]` (within `1e-5`). Prevents O(k^2) distant shattering!
#[inline]
fn split_poly_by_plane_guarded(
    poly: PolyVerts,
    p_bb: Aabb,
    n: Vec3,
    w: f64,
    line_dir: Vec3,
    seg_lo: f64,
    seg_hi: f64,
    cut_aabb: &Aabb,
    out: &mut Vec<(PolyVerts, Aabb)>,
) {
    if !p_bb.overlaps(cut_aabb, 1e-5) {
        out.push((poly, p_bb));
        return;
    }
    let len = poly.len();
    let mut has_pos = false;
    let mut has_neg = false;
    let mut dists: SmallVec<[f64; 8]> = SmallVec::with_capacity(len);
    for &v in &poly {
        let d = n.dot(v) - w;
        dists.push(d);
        if d > PLANE_EPS {
            has_pos = true;
        } else if d < -PLANE_EPS {
            has_neg = true;
        }
    }
    if !(has_pos && has_neg) {
        out.push((poly, p_bb));
        return;
    }

    // Fast pre-check: compute only the cut interval [p_lo, p_hi] before allocating front/back
    let mut p_lo = f64::INFINITY;
    let mut p_hi = f64::NEG_INFINITY;
    for i in 0..len {
        let di = dists[i];
        if di.abs() <= PLANE_EPS {
            let t = line_dir.dot(poly[i]);
            p_lo = p_lo.min(t);
            p_hi = p_hi.max(t);
        }
        let j = (i + 1) % len;
        let dj = dists[j];
        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let s = (di / (di - dj)).clamp(0.0, 1.0);
            let p = poly[i].lerp(poly[j], s);
            let t = line_dir.dot(p);
            p_lo = p_lo.min(t);
            p_hi = p_hi.max(t);
        }
    }
    if p_hi < seg_lo - 1e-5 || p_lo > seg_hi + 1e-5 {
        out.push((poly, p_bb));
        return;
    }

    let mut front: PolyVerts = SmallVec::with_capacity(len + 1);
    let mut back: PolyVerts = SmallVec::with_capacity(len + 1);
    let mut f_bb = Aabb::empty();
    let mut b_bb = Aabb::empty();
    for i in 0..len {
        let j = (i + 1) % len;
        let di = dists[i];
        let dj = dists[j];
        let vi = poly[i];
        let vj = poly[j];
        if di >= -PLANE_EPS {
            front.push(vi);
            f_bb.include(vi);
        }
        if di <= PLANE_EPS {
            back.push(vi);
            b_bb.include(vi);
        }
        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let s = (di / (di - dj)).clamp(0.0, 1.0);
            let p = vi.lerp(vj, s);
            front.push(p);
            f_bb.include(p);
            back.push(p);
            b_bb.include(p);
        }
    }
    if front.len() >= 3 {
        out.push((front, f_bb));
    }
    if back.len() >= 3 {
        out.push((back, b_bb));
    }
}

struct CutPlane {
    n: Vec3,
    w: f64,
    line_dir: Vec3,
    seg_lo: f64,
    seg_hi: f64,
    aabb: Aabb,
}

/// Clip a single triangle `ta` against ONLY the deduplicated local planes of opposing triangles
/// `other_tris[cand]` that ACTUALLY intersect `ta` in 3D (Möller 1997 interval test + plane merge).
fn subdivide_tri_local(
    ta: &Tri,
    cands: &[u32],
    other_tris: &[Tri],
    scratch_a: &mut Vec<(PolyVerts, Aabb)>,
    scratch_b: &mut Vec<(PolyVerts, Aabb)>,
    cuts: &mut Vec<CutPlane>,
) -> bool {
    scratch_a.clear();
    let mut init: PolyVerts = SmallVec::new();
    init.extend_from_slice(&ta.v);
    scratch_a.push((init, ta.aabb));
    cuts.clear();

    for &ci in cands {
        let tb = &other_tris[ci as usize];
        let d0 = ta.normal.dot(tb.v[0]) - ta.w;
        let d1 = ta.normal.dot(tb.v[1]) - ta.w;
        let d2 = ta.normal.dot(tb.v[2]) - ta.w;
        if (d0 > PLANE_EPS && d1 > PLANE_EPS && d2 > PLANE_EPS)
            || (d0 < -PLANE_EPS && d1 < -PLANE_EPS && d2 < -PLANE_EPS)
        {
            continue;
        }
        let dot_n = ta.normal.dot(tb.normal).abs();
        if dot_n > 1.0 - 1e-6 {
            if !coplanar_tris_overlap(ta, tb) {
                continue;
            }
            for ei in 0..3 {
                let va = tb.v[ei];
                let vb = tb.v[(ei + 1) % 3];
                let edge = vb - va;
                let elen = edge.len();
                if elen < 1e-12 {
                    continue;
                }
                let edge_dir = edge / elen;
                let en = edge.cross(tb.normal).normalized();
                if en.len_sq() < 1e-12 {
                    continue;
                }
                let ew = en.dot(va);
                let s0 = edge_dir.dot(va);
                let s1 = edge_dir.dot(vb);
                let (seg_lo, seg_hi) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
                let ebb = Aabb { min: va.min(vb), max: va.max(vb) };
                push_or_merge_cut(cuts, en, ew, edge_dir, seg_lo, seg_hi, ebb);
            }
        } else {
            let e0 = tb.normal.dot(ta.v[0]) - tb.w;
            let e1 = tb.normal.dot(ta.v[1]) - tb.w;
            let e2 = tb.normal.dot(ta.v[2]) - tb.w;
            if (e0 > PLANE_EPS && e1 > PLANE_EPS && e2 > PLANE_EPS)
                || (e0 < -PLANE_EPS && e1 < -PLANE_EPS && e2 < -PLANE_EPS)
            {
                continue;
            }
            let line_dir = ta.normal.cross(tb.normal);
            let llen = line_dir.len();
            if llen < 1e-12 {
                continue;
            }
            let line_dir = line_dir / llen;
            let Some((tb_lo, tb_hi)) = tri_plane_interval(&tb.v, [d0, d1, d2], line_dir) else {
                continue;
            };
            let Some((ta_lo, ta_hi)) = tri_plane_interval(&ta.v, [e0, e1, e2], line_dir) else {
                continue;
            };
            if ta_hi < tb_lo - 1e-5 || tb_hi < ta_lo - 1e-5 {
                continue;
            }
            push_or_merge_cut(cuts, tb.normal, tb.w, line_dir, tb_lo, tb_hi, tb.aabb);
        }
    }

    let mut did_split = false;
    for cut in cuts.iter() {
        // Hard OOM guard on pathological/self-intersecting fuzzed meshes
        if scratch_a.len() >= 4096 {
            break;
        }
        let prev_len = scratch_a.len();
        scratch_b.clear();
        for (p, p_bb) in scratch_a.drain(..) {
            split_poly_by_plane_guarded(p, p_bb, cut.n, cut.w, cut.line_dir, cut.seg_lo, cut.seg_hi, &cut.aabb, scratch_b);
        }
        if scratch_b.len() > prev_len {
            did_split = true;
        }
        std::mem::swap(scratch_a, scratch_b);
    }
    did_split
}

#[inline]
fn push_or_merge_cut(
    cuts: &mut Vec<CutPlane>,
    mut n: Vec3,
    mut w: f64,
    mut line_dir: Vec3,
    mut seg_lo: f64,
    mut seg_hi: f64,
    aabb: Aabb,
) {
    // Canonicalize normal sign so coplanar opposing tris merge cleanly
    let flip = if n.x.abs() > 1e-7 {
        n.x < 0.0
    } else if n.y.abs() > 1e-7 {
        n.y < 0.0
    } else {
        n.z < 0.0
    };
    if flip {
        n = -n;
        w = -w;
    }
    for c in cuts.iter_mut() {
        if c.n.dot(n) > 1.0 - 1e-8 && (c.w - w).abs() < 1e-6 {
            // Same plane! Align line_dir sign and merge interval if overlapping/adjacent
            let d = c.line_dir.dot(line_dir);
            if d.abs() > 1.0 - 1e-6 {
                if d < 0.0 {
                    let (lo, hi) = (-seg_hi, -seg_lo);
                    seg_lo = lo;
                    seg_hi = hi;
                    line_dir = -line_dir;
                }
                if seg_hi >= c.seg_lo - 1e-4 && seg_lo <= c.seg_hi + 1e-4 {
                    c.seg_lo = c.seg_lo.min(seg_lo);
                    c.seg_hi = c.seg_hi.max(seg_hi);
                    c.aabb.min = c.aabb.min.min(aabb.min);
                    c.aabb.max = c.aabb.max.max(aabb.max);
                    return;
                }
            }
        }
    }
    cuts.push(CutPlane { n, w, line_dir, seg_lo, seg_hi, aabb });
}

#[inline]
fn point_in_tri_3d(p: Vec3, t: &Tri) -> bool {
    let e0 = t.v[1] - t.v[0];
    let e1 = t.v[2] - t.v[1];
    let e2 = t.v[0] - t.v[2];
    let c0 = e0.cross(p - t.v[0]).dot(t.normal);
    let c1 = e1.cross(p - t.v[1]).dot(t.normal);
    let c2 = e2.cross(p - t.v[2]).dot(t.normal);
    c0 >= -1e-7 && c1 >= -1e-7 && c2 >= -1e-7
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Loc {
    Outside,
    Inside,
    CoplanarSame,
    CoplanarOpp,
}

fn classify_point_vs_mesh(
    p: Vec3,
    n_p: Vec3,
    other_tris: &[Tri],
    other_bvh: &TriBvh,
    local_cands: &[u32],
) -> Loc {
    // Check if `p` lies on a coplanar triangle of `other`
    for &ci in local_cands {
        let tb = &other_tris[ci as usize];
        let dn = n_p.dot(tb.normal);
        if dn.abs() > 1.0 - 1e-5 && (tb.normal.dot(p) - tb.w).abs() < 1e-5 {
            if point_in_tri_3d(p, tb) {
                return if dn > 0.0 {
                    Loc::CoplanarSame
                } else {
                    Loc::CoplanarOpp
                };
            }
        }
    }
    if other_bvh.point_inside(other_tris, p) {
        Loc::Inside
    } else {
        Loc::Outside
    }
}

/// Decide whether a fragment from side A (is_a=true) or side B (is_a=false) is kept,
/// and whether its winding should be flipped.
#[inline]
fn keep_decision(op: BoolOp, is_a: bool, loc: Loc) -> Option<bool> {
    match (op, is_a, loc) {
        // Union: keep A outside B (plus coplanar-same on A); keep B strictly outside A
        (BoolOp::Union, true, Loc::Outside | Loc::CoplanarSame) => Some(false),
        (BoolOp::Union, false, Loc::Outside) => Some(false),

        // Difference (A - B): keep A outside B (plus coplanar-opp on A); keep B inside A (flipped!)
        (BoolOp::Difference, true, Loc::Outside | Loc::CoplanarOpp) => Some(false),
        (BoolOp::Difference, false, Loc::Inside) => Some(true),

        // Intersect (A ∩ B): keep A inside B (plus coplanar-same on A); keep B strictly inside A
        (BoolOp::Intersect, true, Loc::Inside | Loc::CoplanarSame) => Some(false),
        (BoolOp::Intersect, false, Loc::Inside) => Some(false),

        _ => None,
    }
}

struct OutTri {
    v: [Vec3; 3],
    tag_idx: u32,
    lineage: LineageId,
    mat_id: u16,
}

fn emit_poly_tris(poly: &PolyVerts, normal: Vec3, flip: bool, tag_idx: u32, lineage: LineageId, mat_id: u16, out: &mut Vec<OutTri>) {
    // Deduplicate & drop strictly collinear boundary points
    let mut pts: PolyVerts = SmallVec::with_capacity(poly.len());
    for &v in poly {
        if pts.last().map_or(true, |&prev| (v - prev).len_sq() > 1e-14) {
            pts.push(v);
        }
    }
    while pts.len() > 1 && (*pts.first().unwrap() - *pts.last().unwrap()).len_sq() <= 1e-14 {
        pts.pop();
    }
    let mut changed = true;
    while changed && pts.len() >= 3 {
        changed = false;
        let n = pts.len();
        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];
            let seg = next - prev;
            let sl = seg.len();
            let h = if sl > 1e-12 {
                (curr - prev).cross(seg).len() / sl
            } else {
                0.0
            };
            if h < 1e-7 {
                pts.remove(i);
                changed = true;
                break;
            }
        }
    }
    if pts.len() < 3 {
        return;
    }
    if pts.len() == 3 {
        let (a, b, c) = if flip { (pts[0], pts[2], pts[1]) } else { (pts[0], pts[1], pts[2]) };
        let area2 = (b - a).cross(c - a).len();
        let max_e = (b - a).len().max((c - b).len()).max((a - c).len()).max(1e-12);
        if area2 / max_e > 1e-8 {
            out.push(OutTri { v: [a, b, c], tag_idx, lineage, mat_id });
        }
        return;
    }
    // Max-min-height ear triangulation of convex polygon
    while pts.len() > 3 {
        let k = pts.len();
        let mut best_i = 0;
        let mut best_h = -1.0f64;
        for i in 0..k {
            let a = pts[(i + k - 1) % k];
            let b = pts[i];
            let c = pts[(i + 1) % k];
            let cross = (b - a).cross(c - a);
            if cross.dot(normal) <= 0.0 {
                continue;
            }
            let area2 = cross.len();
            let max_e = (b - a).len().max((c - b).len()).max((a - c).len()).max(1e-12);
            let h = area2 / max_e;
            if h > best_h {
                best_h = h;
                best_i = i;
            }
        }
        let a = pts[(best_i + k - 1) % k];
        let b = pts[best_i];
        let c = pts[(best_i + 1) % k];
        if best_h > 1e-8 {
            let v = if flip { [a, c, b] } else { [a, b, c] };
            out.push(OutTri { v, tag_idx, lineage, mat_id });
        }
        pts.remove(best_i);
    }
    let (a, b, c) = if flip { (pts[0], pts[2], pts[1]) } else { (pts[0], pts[1], pts[2]) };
    let area2 = (b - a).cross(c - a).len();
    let max_e = (b - a).len().max((c - b).len()).max((a - c).len()).max(1e-12);
    if area2 / max_e > 1e-8 {
        out.push(OutTri { v: [a, b, c], tag_idx, lineage, mat_id });
    }
}

type SurfRef = Option<std::sync::Arc<crate::surface::Surface>>;
/// Interned per-face attributes carried through the CSG: semantic tags + exact surface identity.
type TagEntry = (SmallVec<[String; 2]>, SurfRef);

fn same_surf(a: &SurfRef, b: &SurfRef) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => std::sync::Arc::ptr_eq(x, y),
        _ => false,
    }
}

fn intern_tags(
    tags: &SmallVec<[String; 2]>,
    surf: &SurfRef,
    extra_tag: Option<&str>,
    tag_table: &mut Vec<TagEntry>,
) -> u32 {
    let mut full = tags.clone();
    if let Some(et) = extra_tag {
        if !full.iter().any(|x| x == et) {
            full.push(et.to_string());
        }
    }
    // Fast-path lookup against existing unique entries (typically only a handful per mesh)
    if let Some(pos) = tag_table
        .iter()
        .position(|(t, sf)| t.as_slice() == full.as_slice() && same_surf(sf, surf))
    {
        return pos as u32;
    }
    let id = tag_table.len() as u32;
    tag_table.push((full, surf.clone()));
    id
}

fn extract_tris(
    mesh: &PolyMesh,
    extra_tag: Option<&str>,
    mat_remap: &[u16],
    tag_table: &mut Vec<TagEntry>,
) -> Vec<Tri> {
    let mut out = Vec::with_capacity(mesh.faces.len() * 2);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let tid = intern_tags(&f.tags, &f.surf, extra_tag, tag_table);
        let mid = if mat_remap.is_empty() {
            f.mat_id
        } else {
            mat_remap.get(f.mat_id as usize).copied().unwrap_or(0)
        };
        for [a, b, c] in mesh.triangulate_face(fi) {
            if let Some(tri) = Tri::from_verts(mesh.verts[a], mesh.verts[b], mesh.verts[c], tid, f.lineage, mid) {
                out.push(tri);
            }
        }
    }
    out
}

fn process_csg_side(
    src_tris: &[Tri],
    other_tris: &[Tri],
    other_bvh: &TriBvh,
    op: BoolOp,
    is_a: bool,
) -> Vec<OutTri> {
    let mut out_tris: Vec<OutTri> = Vec::with_capacity(src_tris.len());
    let mut cands: Vec<u32> = Vec::with_capacity(32);
    let mut scratch_a: Vec<(PolyVerts, Aabb)> = Vec::with_capacity(16);
    let mut scratch_b: Vec<(PolyVerts, Aabb)> = Vec::with_capacity(16);
    let mut cuts: Vec<CutPlane> = Vec::with_capacity(16);
    let root_bb = other_bvh.root_aabb;

    for t in src_tris {
        // Ultra-fast root-AABB rejection: guaranteed strictly outside opposing solid -> zero BVH/ray work!
        if !t.aabb.overlaps(&root_bb, 1e-5) {
            if let Some(flip) = keep_decision(op, is_a, Loc::Outside) {
                let v = if flip { [t.v[0], t.v[2], t.v[1]] } else { t.v };
                out_tris.push(OutTri { v, tag_idx: t.tag_idx, lineage: t.lineage, mat_id: t.mat_id });
            }
            continue;
        }
        other_bvh.query_aabb(&t.aabb, 1e-5, &mut cands);
        if cands.is_empty() {
            let loc = if other_bvh.point_inside(other_tris, t.centroid) {
                Loc::Inside
            } else {
                Loc::Outside
            };
            if let Some(flip) = keep_decision(op, is_a, loc) {
                let v = if flip { [t.v[0], t.v[2], t.v[1]] } else { t.v };
                out_tris.push(OutTri { v, tag_idx: t.tag_idx, lineage: t.lineage, mat_id: t.mat_id });
            }
            continue;
        }
        subdivide_tri_local(t, &cands, other_tris, &mut scratch_a, &mut scratch_b, &mut cuts);
        for (poly, _) in &scratch_a {
            let mut c = Vec3::ZERO;
            for &v in poly {
                c = c + v;
            }
            c = c / (poly.len() as f64);
            let loc = classify_point_vs_mesh(c, t.normal, other_tris, other_bvh, &cands);
            if let Some(flip) = keep_decision(op, is_a, loc) {
                emit_poly_tris(poly, t.normal, flip, t.tag_idx, t.lineage, t.mat_id, &mut out_tris);
            }
        }
    }
    out_tris
}

fn run_bvh_csg(a: &PolyMesh, b: &PolyMesh, op: BoolOp, b_tag: Option<&str>, op_id: u32) -> (PolyMesh, usize) {
    // Merge material palettes from A and B
    let mut merged_mats = a.materials.clone();
    let mut b_mat_remap: Vec<u16> = Vec::new();
    if !b.materials.is_empty() {
        if merged_mats.is_empty() && !a.faces.is_empty() {
            merged_mats.push(crate::mesh::Material::default());
        }
        for bm in &b.materials {
            if let Some(pos) = merged_mats.iter().position(|m| m == bm) {
                b_mat_remap.push(pos as u16);
            } else {
                let idx = merged_mats.len() as u16;
                merged_mats.push(bm.clone());
                b_mat_remap.push(idx);
            }
        }
    }

    let mut tag_table: Vec<TagEntry> = Vec::with_capacity(16);
    let tris_a = extract_tris(a, None, &[], &mut tag_table);
    let tris_b = extract_tris(b, b_tag, &b_mat_remap, &mut tag_table);
    if tris_a.is_empty() {
        let m = match op {
            BoolOp::Union => b.clone(),
            BoolOp::Difference | BoolOp::Intersect => PolyMesh::new(),
        };
        let bad = count_bad_edges(&m);
        return (m, bad);
    }
    if tris_b.is_empty() {
        let m = match op {
            BoolOp::Union | BoolOp::Difference => a.clone(),
            BoolOp::Intersect => PolyMesh::new(),
        };
        let bad = count_bad_edges(&m);
        return (m, bad);
    }

    let bvh_a = TriBvh::build(&tris_a);
    let bvh_b = TriBvh::build(&tris_b);

    // Only spawn an OS thread for very large meshes (>=8,000 tris) on native targets (never wasm32).
    #[cfg(not(target_arch = "wasm32"))]
    let out_tris = if tris_a.len() + tris_b.len() >= 8_000 {
        std::thread::scope(|s| {
            let h_b = s.spawn(|| process_csg_side(&tris_b, &tris_a, &bvh_a, op, false));
            let mut out_a = process_csg_side(&tris_a, &tris_b, &bvh_b, op, true);
            let out_b = h_b.join().unwrap_or_default();
            out_a.extend(out_b);
            out_a
        })
    } else {
        let mut out_a = process_csg_side(&tris_a, &tris_b, &bvh_b, op, true);
        let out_b = process_csg_side(&tris_b, &tris_a, &bvh_a, op, false);
        out_a.extend(out_b);
        out_a
    };
    #[cfg(target_arch = "wasm32")]
    let out_tris = {
        let mut out_a = process_csg_side(&tris_a, &tris_b, &bvh_b, op, true);
        let out_b = process_csg_side(&tris_b, &tris_a, &bvh_a, op, false);
        out_a.extend(out_b);
        out_a
    };

    let (mut m, bad) = assemble_clean_mesh(out_tris, &tag_table, op_id);
    m.materials = merged_mats;
    (m, bad)
}

fn assemble_clean_mesh(out_tris: Vec<OutTri>, tag_table: &[TagEntry], op_id: u32) -> (PolyMesh, usize) {
    let mut m = PolyMesh::new();
    m.verts.reserve(out_tris.len() * 3);
    m.faces.reserve(out_tris.len());
    for ot in out_tris {
        let base = m.verts.len();
        m.verts.push(ot.v[0]);
        m.verts.push(ot.v[1]);
        m.verts.push(ot.v[2]);
        let mut f = Face::new(SmallVec::from_slice(&[base, base + 1, base + 2]), ot.lineage, op_id);
        let (tags, surf) = &tag_table[ot.tag_idx as usize];
        f.tags = tags.clone();
        f.surf = surf.clone();
        f.mat_id = ot.mat_id;
        m.faces.push(f);
    }

    m.weld_and_clean(1e-6);
    cancel_opposing_and_dup_tris(&mut m);
    let mut bad = count_bad_edges(&m);
    if bad > 0 {
        eliminate_t_junctions(&mut m, 1e-5);
        cancel_opposing_and_dup_tris(&mut m);
        bad = count_bad_edges(&m);
        if bad > 0 {
            repair_seam_micro_edges(&mut m);
            prune_folded_flaps(&mut m);
            m.compact_unused_verts();
            bad = count_bad_edges(&m);
        }
    }
    if bad == 0 && m.faces.len() > 24 {
        simplify_coplanar_mesh(&mut m);
    }
    (m, bad)
}

/// Strictly manifold-preserving, zero-error coplanar & collinear-ridge half-edge collapse.
/// Enforces the exact Edelsbrunner Link Condition (`|N(u) ∩ N(v)| == 2`, `shared_faces == 2`)
/// plus positive oriented area preservation so `WT=true, NM=0` and exact volume are invariant.
fn simplify_coplanar_mesh(mesh: &mut PolyMesh) {
    let nv = mesh.verts.len();
    let nf = mesh.faces.len();
    if nf < 12 || nv < 8 {
        return;
    }
    let mut alive = vec![true; nf];
    let mut f_norm: Vec<Vec3> = Vec::with_capacity(nf);
    let mut v_faces: Vec<SmallVec<[u32; 8]>> = vec![SmallVec::new(); nv];

    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() != 3 {
            alive[fi] = false;
            f_norm.push(Vec3::ZERO);
            continue;
        }
        let a = mesh.verts[f.verts[0]];
        let b = mesh.verts[f.verts[1]];
        let c = mesh.verts[f.verts[2]];
        let n = (b - a).cross(c - a).normalized();
        f_norm.push(n);
        for &vi in &f.verts {
            v_faces[vi].push(fi as u32);
        }
    }

    let mut total_collapsed = 0usize;
    let mut nbrs_u: SmallVec<[usize; 16]> = SmallVec::new();
    let mut nbrs_v: SmallVec<[usize; 16]> = SmallVec::new();

    for _pass in 0..3 {
        let mut pass_collapsed = 0usize;
        for u in 0..nv {
            // Prune dead faces from v_faces[u]
            v_faces[u].retain(|fi| alive[*fi as usize]);
            if v_faces[u].len() < 3 {
                continue;
            }
            // Check distinct plane normals & consistent material across incident faces of `u`
            let mut planes: SmallVec<[Vec3; 3]> = SmallVec::new();
            let mat0 = mesh.faces[v_faces[u][0] as usize].mat_id;
            let mut skip = false;
            for &fi32 in &v_faces[u] {
                let fi = fi32 as usize;
                if mesh.faces[fi].mat_id != mat0 || !same_surf(&mesh.faces[fi].surf, &mesh.faces[v_faces[u][0] as usize].surf) {
                    skip = true;
                    break;
                }
                let n = f_norm[fi];
                if n.len_sq() < 0.5 {
                    skip = true;
                    break;
                }
                if !planes.iter().any(|p| p.dot(n) > 1.0 - 1e-6) {
                    if planes.len() >= 2 {
                        // Corner with >=3 distinct planes: preserve exact geometry!
                        skip = true;
                        break;
                    }
                    planes.push(n);
                }
            }
            if skip || planes.is_empty() {
                continue;
            }

            // Collect deterministic sorted neighbor vertices of `u`
            nbrs_u.clear();
            for &fi32 in &v_faces[u] {
                for &vi in &mesh.faces[fi32 as usize].verts {
                    if vi != u && !nbrs_u.contains(&vi) {
                        nbrs_u.push(vi);
                    }
                }
            }
            nbrs_u.sort_unstable();

            let pu = mesh.verts[u];
            let mut target_v = None;
            let mut shared_pair = [0usize; 2];

            'try_nbr: for &v in &nbrs_u {
                let dir = mesh.verts[v] - pu;
                let dlen = dir.len();
                if dlen < 1e-10 {
                    continue;
                }
                let udir = dir / dlen;
                // Exact zero-error plane/ridge constraint
                if planes.iter().any(|p| p.dot(udir).abs() > 1e-5) {
                    continue;
                }
                // Count shared alive faces between u and v (must be exactly 2)
                let mut scnt = 0usize;
                for &fi32 in &v_faces[u] {
                    let fv = &mesh.faces[fi32 as usize].verts;
                    if fv[0] == v || fv[1] == v || fv[2] == v {
                        if scnt < 2 {
                            shared_pair[scnt] = fi32 as usize;
                        }
                        scnt += 1;
                    }
                }
                if scnt != 2 {
                    continue;
                }

                // Prune & gather neighbors of `v` for exact Link Condition `|N(u) ∩ N(v)| == 2`
                v_faces[v].retain(|fi| alive[*fi as usize]);
                nbrs_v.clear();
                for &fi32 in &v_faces[v] {
                    for &vi in &mesh.faces[fi32 as usize].verts {
                        if vi != v && !nbrs_v.contains(&vi) {
                            nbrs_v.push(vi);
                        }
                    }
                }
                let common = nbrs_u.iter().filter(|x| nbrs_v.contains(x)).count();
                if common != 2 {
                    continue;
                }

                // Ensure every remaining triangle incident to `u` stays valid & unflipped after `u -> v`
                let pv = mesh.verts[v];
                for &fi32 in &v_faces[u] {
                    let fi = fi32 as usize;
                    if fi == shared_pair[0] || fi == shared_pair[1] {
                        continue;
                    }
                    let fv = &mesh.faces[fi].verts;
                    let a = if fv[0] == u { pv } else { mesh.verts[fv[0]] };
                    let b = if fv[1] == u { pv } else { mesh.verts[fv[1]] };
                    let c = if fv[2] == u { pv } else { mesh.verts[fv[2]] };
                    let cross = (b - a).cross(c - a);
                    let cl = cross.len();
                    if cl < 1e-10 || cross.dot(f_norm[fi]) < cl * (1.0 - 1e-4) {
                        continue 'try_nbr;
                    }
                }

                target_v = Some(v);
                break;
            }

            if let Some(v) = target_v {
                alive[shared_pair[0]] = false;
                alive[shared_pair[1]] = false;
                let moved: SmallVec<[u32; 8]> = std::mem::take(&mut v_faces[u]);
                for fi32 in moved {
                    let fi = fi32 as usize;
                    if !alive[fi] {
                        continue;
                    }
                    for vi in &mut mesh.faces[fi].verts {
                        if *vi == u {
                            *vi = v;
                        }
                    }
                    v_faces[v].push(fi32);
                }
                pass_collapsed += 1;
                total_collapsed += 1;
            }
        }
        if pass_collapsed == 0 {
            break;
        }
    }

    if total_collapsed > 0 {
        let mut idx = 0usize;
        mesh.faces.retain(|_| {
            let keep = alive[idx];
            idx += 1;
            keep
        });
        mesh.compact_unused_verts();
    }
}

/// Fast sort-based count of boundary + non-manifold edges (zero HashMaps).
fn count_bad_edges(mesh: &PolyMesh) -> usize {
    if mesh.faces.is_empty() {
        return 1;
    }
    let mut edges: Vec<u64> = Vec::with_capacity(mesh.faces.len() * 3);
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                edges.push(((a as u64) << 32) | (b as u64));
            }
        }
    }
    edges.sort_unstable();
    let mut bad = 0usize;
    let mut i = 0;
    let m = edges.len();
    while i < m {
        let e = edges[i];
        let mut j = i + 1;
        while j < m && edges[j] == e {
            j += 1;
        }
        if j - i != 2 {
            bad += 1;
        }
        i = j;
    }
    bad
}

/// Sort-based deterministic opposing/duplicate triangle cancellation (zero BTreeMap/HashMap/String clones).
fn cancel_opposing_and_dup_tris(mesh: &mut PolyMesh) {
    let mut old_faces: Vec<Option<Face>> = mesh.faces.drain(..).map(Some).collect();
    let mut entries: Vec<([usize; 3], u32, i32)> = Vec::with_capacity(old_faces.len());
    for (idx, opt_f) in old_faces.iter().enumerate() {
        let f = opt_f.as_ref().unwrap();
        if f.verts.len() != 3 {
            continue;
        }
        let [a, b, c] = [f.verts[0], f.verts[1], f.verts[2]];
        if a == b || b == c || c == a {
            continue;
        }
        let (key, sign) = canonical_tri(a, b, c);
        entries.push((key, idx as u32, sign));
    }
    entries.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));

    mesh.faces.reserve(entries.len());
    let mut i = 0;
    while i < entries.len() {
        let key = entries[i].0;
        let rep_idx = entries[i].1 as usize;
        let mut cnt = entries[i].2;
        let mut j = i + 1;
        while j < entries.len() && entries[j].0 == key {
            cnt += entries[j].2;
            j += 1;
        }
        if cnt != 0 {
            if let Some(mut f) = old_faces[rep_idx].take() {
                let [a, b, c] = key;
                f.verts = if cnt > 0 {
                    SmallVec::from_slice(&[a, b, c])
                } else {
                    SmallVec::from_slice(&[a, c, b])
                };
                mesh.faces.push(f);
            }
        }
        i = j;
    }
}

#[inline]
fn canonical_tri(a: usize, b: usize, c: usize) -> ([usize; 3], i32) {
    let rot = if a <= b && a <= c {
        [a, b, c]
    } else if b <= a && b <= c {
        [b, c, a]
    } else {
        [c, a, b]
    };
    if rot[1] < rot[2] {
        (rot, 1)
    } else {
        ([rot[0], rot[2], rot[1]], -1)
    }
}

/// Fast sort-based boundary vertex extraction (no HashMap SipHash overhead).
fn collect_bad_verts(mesh: &PolyMesh) -> Vec<usize> {
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(mesh.faces.len() * 3);
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                edges.push(edge_key(u, v));
            }
        }
    }
    edges.sort_unstable();
    let mut bad: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < edges.len() {
        let e = edges[i];
        let mut j = i + 1;
        while j < edges.len() && edges[j] == e {
            j += 1;
        }
        if j - i != 2 {
            bad.push(e.0);
            bad.push(e.1);
        }
        i = j;
    }
    bad.sort_unstable();
    bad.dedup();
    bad
}

/// X-sorted sweep T-junction resolver: splits triangle edges passing through boundary vertices.
fn eliminate_t_junctions(mesh: &mut PolyMesh, seg_tol: f64) {
    let seg_tol_sq = seg_tol * seg_tol;
    let end_tol_sq = (seg_tol * 0.25).max(1e-6).powi(2);
    let pad = seg_tol.max(1e-4);
    let max_faces = (mesh.faces.len() * 4 + 2048).min(250_000);
    for _pass in 0..8 {
        if mesh.faces.len() >= max_faces {
            return;
        }
        let bverts = collect_bad_verts(mesh);
        if bverts.is_empty() {
            return;
        }
        // Sort boundary vertices by X coordinate for binary-search windowing!
        let mut bx: Vec<(f64, usize)> = bverts.iter().map(|&vi| (mesh.verts[vi].x, vi)).collect();
        bx.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut new_faces: Vec<Face> = Vec::with_capacity(mesh.faces.len() + 64);
        let mut did_split = false;

        for f in mesh.faces.drain(..) {
            if f.verts.len() != 3 || new_faces.len() >= max_faces {
                new_faces.push(f);
                continue;
            }
            let tri = [f.verts[0], f.verts[1], f.verts[2]];
            let p0 = mesh.verts[tri[0]];
            let p1 = mesh.verts[tri[1]];
            let p2 = mesh.verts[tri[2]];
            let min_x = p0.x.min(p1.x).min(p2.x) - pad;
            let max_x = p0.x.max(p1.x).max(p2.x) + pad;
            let min_y = p0.y.min(p1.y).min(p2.y) - pad;
            let max_y = p0.y.max(p1.y).max(p2.y) + pad;
            let min_z = p0.z.min(p1.z).min(p2.z) - pad;
            let max_z = p0.z.max(p1.z).max(p2.z) + pad;

            let lo = bx.partition_point(|&(x, _)| x < min_x);
            let mut hi = lo;
            while hi < bx.len() && bx[hi].0 <= max_x {
                hi += 1;
            }
            if lo == hi {
                new_faces.push(f);
                continue;
            }

            let n_orig = (p1 - p0).cross(p2 - p0);
            let orig_area2_sq = n_orig.len_sq();
            if orig_area2_sq < 1e-24 {
                new_faces.push(f);
                continue;
            }
            let min_dot = 1e-10 * orig_area2_sq;

            let mut best_edge: Option<(usize, SmallVec<[(f64, usize); 4]>)> = None;
            for ei in 0..3 {
                let a = mesh.verts[tri[ei]];
                let b = mesh.verts[tri[(ei + 1) % 3]];
                let c_pt = mesh.verts[tri[(ei + 2) % 3]];
                let ab = b - a;
                let ab_len_sq = ab.len_sq();
                if ab_len_sq < end_tol_sq * 4.0 {
                    continue;
                }
                let mut hits: SmallVec<[(f64, usize); 4]> = SmallVec::new();
                for &(_, bv) in &bx[lo..hi] {
                    if bv == tri[0] || bv == tri[1] || bv == tri[2] {
                        continue;
                    }
                    let q = mesh.verts[bv];
                    if q.y < min_y || q.y > max_y || q.z < min_z || q.z > max_z {
                        continue;
                    }
                    // Reject vertices already within snap distance of edge endpoints (prevents sliver cascades!)
                    if (q - a).len_sq() <= end_tol_sq || (q - b).len_sq() <= end_tol_sq {
                        continue;
                    }
                    let t = (q - a).dot(ab) / ab_len_sq;
                    if t > 1e-5 && t < 1.0 - 1e-5 {
                        let proj = a + ab * t;
                        if (q - proj).len_sq() < seg_tol_sq {
                            hits.push((t, bv));
                        }
                    }
                }
                if !hits.is_empty() {
                    hits.sort_by(|x, y| x.0.total_cmp(&y.0));
                    // Deduplicate hits that are too close together along the edge
                    let mut filtered: SmallVec<[(f64, usize); 4]> = SmallVec::new();
                    for &(t, bv) in &hits {
                        if filtered.last().map_or(true, |&(_, prev_bv)| {
                            (mesh.verts[bv] - mesh.verts[prev_bv]).len_sq() > end_tol_sq
                        }) {
                            filtered.push((t, bv));
                        }
                    }
                    // Orientation guard: reject any split that would invert or collapse a sub-triangle!
                    if !filtered.is_empty() {
                        let mut valid_orient = true;
                        let mut prev_pt = a;
                        for &(_, bv) in &filtered {
                            let cur_pt = mesh.verts[bv];
                            if (cur_pt - prev_pt).cross(c_pt - prev_pt).dot(n_orig) <= min_dot {
                                valid_orient = false;
                                break;
                            }
                            prev_pt = cur_pt;
                        }
                        if valid_orient && (b - prev_pt).cross(c_pt - prev_pt).dot(n_orig) <= min_dot {
                            valid_orient = false;
                        }
                        if valid_orient {
                            best_edge = Some((ei, filtered));
                            break;
                        }
                    }
                }
            }

            if let Some((ei, hits)) = best_edge {
                did_split = true;
                let a = tri[ei];
                let b = tri[(ei + 1) % 3];
                let c = tri[(ei + 2) % 3];
                let mut prev = a;
                for &(_, bv) in &hits {
                    let mut nf = f.clone();
                    nf.verts = SmallVec::from_slice(&[prev, bv, c]);
                    new_faces.push(nf);
                    prev = bv;
                }
                let mut last_f = f;
                last_f.verts = SmallVec::from_slice(&[prev, b, c]);
                new_faces.push(last_f);
            } else {
                new_faces.push(f);
            }
        }
        mesh.faces = new_faces;
        if !did_split {
            break;
        }
    }
}

fn repair_seam_micro_edges(mesh: &mut PolyMesh) {
    for &snap_tol in &[5e-6_f64, 2e-5_f64, 8e-5_f64, 2e-4_f64] {
        let blist = collect_bad_verts(mesh);
        if blist.is_empty() {
            return;
        }
        let mut remap: Vec<usize> = (0..mesh.verts.len()).collect();
        let tol_sq = snap_tol * snap_tol;
        let mut merged_any = false;
        for i in 0..blist.len() {
            let vi = blist[i];
            if remap[vi] != vi {
                continue;
            }
            let pi = mesh.verts[vi];
            for &vj in &blist[(i + 1)..] {
                if remap[vj] != vj {
                    continue;
                }
                if (mesh.verts[vj] - pi).len_sq() <= tol_sq {
                    remap[vj] = vi;
                    merged_any = true;
                }
            }
        }
        if merged_any {
            for f in &mut mesh.faces {
                for vi in &mut f.verts {
                    *vi = remap[*vi];
                }
            }
            mesh.faces.retain(|f| {
                f.verts.len() == 3
                    && f.verts[0] != f.verts[1]
                    && f.verts[1] != f.verts[2]
                    && f.verts[2] != f.verts[0]
            });
            cancel_opposing_and_dup_tris(mesh);
            eliminate_t_junctions(mesh, snap_tol.clamp(1e-5, 2e-5));
            cancel_opposing_and_dup_tris(mesh);
        } else if snap_tol > 1e-5 && snap_tol <= 2e-5 {
            eliminate_t_junctions(mesh, snap_tol);
            cancel_opposing_and_dup_tris(mesh);
        }
    }
}

fn prune_folded_flaps(mesh: &mut PolyMesh) {
    for _ in 0..8 {
        if count_bad_edges(mesh) == 0 {
            return;
        }
        // Build edge -> incident faces lookup (zero HashMap via sort)
        let nf = mesh.faces.len();
        let mut edge_inc: Vec<(u64, usize)> = Vec::with_capacity(nf * 3);
        for (fi, f) in mesh.faces.iter().enumerate() {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                if u != v {
                    let (a, b) = if u < v { (u, v) } else { (v, u) };
                    edge_inc.push((((a as u64) << 32) | (b as u64), fi));
                }
            }
        }
        edge_inc.sort_unstable();
        let mut counts: Vec<(u64, u32, usize, usize)> = Vec::with_capacity(edge_inc.len() / 2 + 1);
        let mut i = 0;
        while i < edge_inc.len() {
            let k = edge_inc[i].0;
            let mut j = i + 1;
            while j < edge_inc.len() && edge_inc[j].0 == k {
                j += 1;
            }
            counts.push((k, (j - i) as u32, i, j));
            i = j;
        }
        let edge_key_u64 = |u: usize, v: usize| -> u64 {
            let (a, b) = if u < v { (u, v) } else { (v, u) };
            ((a as u64) << 32) | (b as u64)
        };
        let lookup = |k: u64| -> (u32, usize, usize) {
            counts
                .binary_search_by_key(&k, |&(ek, _, _, _)| ek)
                .map_or((0, 0, 0), |idx| (counts[idx].1, counts[idx].2, counts[idx].3))
        };

        let is_sliver = |fi: usize| -> bool {
            let f = &mesh.faces[fi];
            if f.verts.len() != 3 {
                return false;
            }
            let pa = mesh.verts[f.verts[0]];
            let pb = mesh.verts[f.verts[1]];
            let pc = mesh.verts[f.verts[2]];
            let area2 = (pb - pa).cross(pc - pa).len();
            let max_e = (pb - pa).len().max((pc - pb).len()).max((pa - pc).len()).max(1e-12);
            area2 / max_e < 2e-3
        };

        let mut to_remove: HashSet<usize> = HashSet::new();
        let mut visited = vec![false; nf];
        for seed in 0..nf {
            if visited[seed] || !is_sliver(seed) {
                continue;
            }
            let f = &mesh.faces[seed];
            let es = [
                edge_key_u64(f.verts[0], f.verts[1]),
                edge_key_u64(f.verts[1], f.verts[2]),
                edge_key_u64(f.verts[2], f.verts[0]),
            ];
            let cs = [lookup(es[0]).0, lookup(es[1]).0, lookup(es[2]).0];
            // Seed must touch at least one boundary (1) edge
            if !cs.iter().any(|&c| c == 1) {
                continue;
            }
            // Fast path: classic single-triangle [1, >=3, >=3] flap
            let mut cs_sorted = cs;
            cs_sorted.sort_unstable();
            if cs_sorted[0] == 1 && cs_sorted[1] >= 3 && cs_sorted[2] >= 3 {
                visited[seed] = true;
                to_remove.insert(seed);
                continue;
            }
            // Generalized path: flood-fill small connected sliver-flap component (up to 16 tris)
            // across internal count==2 edges. Valid to remove iff EVERY outer perimeter edge of
            // the component has mesh count == 1 or >= 3 (leaves zero new host boundary edges!).
            let mut comp: SmallVec<[usize; 16]> = SmallVec::new();
            let mut queue: SmallVec<[usize; 16]> = SmallVec::new();
            visited[seed] = true;
            queue.push(seed);
            let mut valid_comp = true;
            while let Some(cur) = queue.pop() {
                comp.push(cur);
                if comp.len() > 16 {
                    valid_comp = false;
                    break;
                }
                let cf = &mesh.faces[cur];
                for e_idx in 0..3 {
                    let ek = edge_key_u64(cf.verts[e_idx], cf.verts[(e_idx + 1) % 3]);
                    let (cnt, s, e) = lookup(ek);
                    if cnt == 2 {
                        let mut found_sliver_nbr = false;
                        for &(_, nbr) in &edge_inc[s..e] {
                            if nbr == cur {
                                continue;
                            }
                            if is_sliver(nbr) {
                                found_sliver_nbr = true;
                                if !visited[nbr] {
                                    visited[nbr] = true;
                                    queue.push(nbr);
                                }
                            }
                        }
                        if !found_sliver_nbr {
                            // Would expose a non-sliver host manifold edge!
                            valid_comp = false;
                            break;
                        }
                    }
                }
                if !valid_comp {
                    break;
                }
            }
            if !valid_comp || comp.is_empty() {
                continue;
            }
            // Verify external boundary of `comp`: must touch at least one count==1 and one count>=3 edge,
            // and ZERO count==2 edges leaving `comp`.
            let mut comp_edges: SmallVec<[u64; 32]> = SmallVec::new();
            for &fi in &comp {
                let cf = &mesh.faces[fi];
                for e_idx in 0..3 {
                    comp_edges.push(edge_key_u64(cf.verts[e_idx], cf.verts[(e_idx + 1) % 3]));
                }
            }
            comp_edges.sort_unstable();
            let mut has_b = false;
            let mut has_nm = false;
            let mut touches_host_2 = false;
            let mut ei = 0;
            while ei < comp_edges.len() {
                let ek = comp_edges[ei];
                let mut ej = ei + 1;
                while ej < comp_edges.len() && comp_edges[ej] == ek {
                    ej += 1;
                }
                if ej - ei == 1 {
                    let cnt = lookup(ek).0;
                    if cnt == 1 {
                        has_b = true;
                    } else if cnt >= 3 {
                        has_nm = true;
                    } else {
                        touches_host_2 = true;
                        break;
                    }
                }
                ei = ej;
            }
            if has_b && has_nm && !touches_host_2 {
                for &fi in &comp {
                    to_remove.insert(fi);
                }
            }
        }
        if to_remove.is_empty() {
            break;
        }
        let mut idx = 0usize;
        mesh.faces.retain(|_| {
            let keep = !to_remove.contains(&idx);
            idx += 1;
            keep
        });
    }
}

/// Fast manifold + consistent-winding check (returns number of bad undirected/unoriented edges).
fn count_bad_or_unoriented_edges(mesh: &PolyMesh) -> usize {
    if mesh.faces.is_empty() {
        return 1;
    }
    let mut half_edges: Vec<(u64, i8)> = Vec::with_capacity(mesh.faces.len() * 3);
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            if u < v {
                half_edges.push((((u as u64) << 32) | (v as u64), 1));
            } else {
                half_edges.push((((v as u64) << 32) | (u as u64), -1));
            }
        }
    }
    half_edges.sort_unstable_by_key(|&(k, _)| k);
    let mut bad = 0usize;
    let mut i = 0;
    while i < half_edges.len() {
        let k = half_edges[i].0;
        let mut j = i + 1;
        let mut dir_sum = half_edges[i].1 as i32;
        while j < half_edges.len() && half_edges[j].0 == k {
            dir_sum += half_edges[j].1 as i32;
            j += 1;
        }
        if (j - i) != 2 || dir_sum != 0 {
            bad += 1;
        }
        i = j;
    }
    bad
}

/// Execute a scale-invariant, tolerance-guided BVH-localized CSG boolean operation
/// between two closed solids, with post-assembly manifold repair and perturbation retries.
pub fn boolean_op(
    a: &PolyMesh,
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let bb_a = a.aabb();
    let bb_b = b.aabb();
    if !bb_a.is_valid() || !bb_b.is_valid() {
        return Ok(match op {
            BoolOp::Union => {
                if bb_a.is_valid() {
                    a.clone()
                } else {
                    b.clone()
                }
            }
            BoolOp::Difference => a.clone(),
            BoolOp::Intersect => PolyMesh::new(),
        });
    }

    let cmin = bb_a.min.min(bb_b.min);
    let cmax = bb_a.max.max(bb_b.max);
    let center = (cmin + cmax) * 0.5;
    let ext = cmax - cmin;
    let scale = ext.x.max(ext.y).max(ext.z).max(1e-9);
    let rel_eps = 1e-5 * scale;

    if !bb_a.overlaps(&bb_b, rel_eps) {
        return Ok(match op {
            BoolOp::Union => {
                let mut out = a.clone();
                out.append_mesh(b);
                out
            }
            BoolOp::Difference => a.clone(),
            BoolOp::Intersect => PolyMesh::new(),
        });
    }

    // Normalize both operands to a unit cube around their combined AABB center whenever
    // the geometry is far from unit scale or far from the origin, keeping all boolean
    // tolerances scale-invariant while avoiding unnecessary floating-point churn at unit scale.
    let needs_norm = scale < 0.25 || scale > 8.0 || center.len() > 1e3;
    let (an_buf, bn_buf);
    let (a_ref, b_ref): (&PolyMesh, &PolyMesh) = if needs_norm {
        let inv_scale = 1.0 / scale;
        let mut an = a.clone();
        for v in &mut an.verts {
            *v = (*v - center) * inv_scale;
        }
        let mut bn = b.clone();
        for v in &mut bn.verts {
            *v = (*v - center) * inv_scale;
        }
        an_buf = an;
        bn_buf = bn;
        (&an_buf, &bn_buf)
    } else {
        (a, b)
    };

    let unnormalize = |mut m: PolyMesh| -> PolyMesh {
        if needs_norm {
            for v in &mut m.verts {
                *v = *v * scale + center;
            }
        }
        m
    };

    let tag_str = b_name.map(|n| format!("bool:{n}"));
    let (res, _) = run_bvh_csg(a_ref, b_ref, op, tag_str.as_deref(), op_id);
    let bad0 = count_bad_or_unoriented_edges(&res);
    if bad0 == 0 && !res.faces.is_empty() {
        return Ok(unnormalize(res));
    }

    // Deterministic perturbation retry on grazing curved seams (only reached when exact pass has bad/unoriented edges)
    let perturbations = [
        (Vec3::new(1.37e-5, -2.11e-5, 1.73e-5), 1.0 + 1.9e-5, (0.0, 0.0, 0.0)),
        (Vec3::new(-2.91e-5, 1.63e-5, -1.49e-5), 1.0 - 2.3e-5, (0.0, 0.0, 0.0)),
        (Vec3::new(3.13e-5, 2.71e-5, -2.29e-5), 1.0 + 3.7e-5, (0.013, -0.017, 0.011)),
        (Vec3::new(-4.19e-5, -3.53e-5, 2.81e-5), 1.0 - 4.1e-5, (-0.019, 0.014, -0.016)),
    ];
    let mut best = res;
    let mut best_bad = bad0;

    for (shift, sc, (rx, ry, rz)) in perturbations {
        let mut bp = b_ref.clone();
        let c = bp.aabb().center();
        for v in &mut bp.verts {
            let mut rel = (*v - c) * sc;
            if rx != 0.0 || ry != 0.0 || rz != 0.0 {
                rel = rel.rotate_euler_xyz_deg(rx, ry, rz);
            }
            *v = c + rel + shift;
        }
        let (cand, _) = run_bvh_csg(a_ref, &bp, op, tag_str.as_deref(), op_id);
        let bad = count_bad_or_unoriented_edges(&cand);
        if bad == 0 && !cand.faces.is_empty() {
            return Ok(unnormalize(cand));
        }
        if bad < best_bad {
            best_bad = bad;
            best = cand;
        }
    }

    Ok(unnormalize(best))
}

/// Apply a pairwise-disjoint group of tools in one batch, automatically falling back to
/// binary-split sub-batches (down to sequential cuts) if the combined batch yields any bad edges.
fn apply_disjoint_group(
    a: &PolyMesh,
    group: &[&PolyMesh],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if group.is_empty() {
        return Ok(a.clone());
    }
    if group.len() == 1 {
        return boolean_op(a, group[0], op, b_name, op_id);
    }
    let mut merged = group[0].clone();
    for t in &group[1..] {
        merged.append_mesh(t);
    }
    let cand = boolean_op(a, &merged, op, b_name, op_id)?;
    if count_bad_or_unoriented_edges(&cand) == 0 && !cand.faces.is_empty() {
        return Ok(cand);
    }
    // Automatic binary-split fallback so multi-hole batches never fail when sequential cuts pass!
    let mid = group.len() / 2;
    let left = apply_disjoint_group(a, &group[..mid], op, b_name, op_id)?;
    apply_disjoint_group(&left, &group[mid..], op, b_name, op_id)
}

/// Batch boolean of `a` with multiple tool meshes.
/// Pairwise-disjoint tools are chunked (up to 4 tools / 256 faces per pass) into fast BVH boolean
/// passes with automatic binary-split fallback on any grazing seam, while overlapping tools run sequentially.
pub fn boolean_batch(
    a: &PolyMesh,
    tools: &[PolyMesh],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if tools.is_empty() {
        return Ok(a.clone());
    }
    if tools.len() == 1 {
        return boolean_op(a, &tools[0], op, b_name, op_id);
    }
    if op == BoolOp::Intersect {
        let mut acc = a.clone();
        for t in tools {
            acc = boolean_op(&acc, t, op, b_name, op_id)?;
        }
        return Ok(acc);
    }
    // Partition tools into bounded pairwise-disjoint batches (keeps 4-hole flanges in 1 pass
    // while preventing 8-20+ hole rows from shattering 2 giant plate triangles with 500+ planes).
    const MAX_BATCH_TOOLS: usize = 4;
    const MAX_BATCH_FACES: usize = 256;
    let bbs: Vec<Aabb> = tools.iter().map(|t| t.aabb()).collect();
    let mut used = vec![false; tools.len()];
    let mut acc = a.clone();
    for i in 0..tools.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut group: Vec<&PolyMesh> = vec![&tools[i]];
        let mut group_faces = tools[i].faces.len();
        let mut batch_bbs = vec![bbs[i]];
        for j in (i + 1)..tools.len() {
            if used[j] || group.len() >= MAX_BATCH_TOOLS {
                continue;
            }
            if group_faces + tools[j].faces.len() > MAX_BATCH_FACES {
                continue;
            }
            if !batch_bbs.iter().any(|bb| bb.overlaps(&bbs[j], 1e-4)) {
                group.push(&tools[j]);
                group_faces += tools[j].faces.len();
                batch_bbs.push(bbs[j]);
                used[j] = true;
            }
        }
        acc = apply_disjoint_group(&acc, &group, op, b_name, op_id)?;
    }
    Ok(acc)
}

#[inline]
fn clip_poly_2d_halfplane(
    poly: &[(f64, f64)],
    a: (f64, f64),
    b: (f64, f64),
) -> SmallVec<[(f64, f64); 8]> {
    let mut out: SmallVec<[(f64, f64); 8]> = SmallVec::new();
    let n = poly.len();
    if n == 0 {
        return out;
    }
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let side = |p: (f64, f64)| -> f64 { dx * (p.1 - a.1) - dy * (p.0 - a.0) };
    let mut prev = poly[n - 1];
    let mut prev_s = side(prev);
    for &curr in poly {
        let curr_s = side(curr);
        let prev_in = prev_s >= 0.0;
        let curr_in = curr_s >= 0.0;
        if curr_in {
            if !prev_in {
                let denom = prev_s - curr_s;
                if denom.abs() > 1e-18 {
                    let t = prev_s / denom;
                    out.push((prev.0 + (curr.0 - prev.0) * t, prev.1 + (curr.1 - prev.1) * t));
                }
            }
            out.push(curr);
        } else if prev_in {
            let denom = prev_s - curr_s;
            if denom.abs() > 1e-18 {
                let t = prev_s / denom;
                out.push((prev.0 + (curr.0 - prev.0) * t, prev.1 + (curr.1 - prev.1) * t));
            }
        }
        prev = curr;
        prev_s = curr_s;
    }
    out
}

fn coplanar_tris_overlap_area(a: &[Vec3; 3], b: &[Vec3; 3], n: Vec3) -> f64 {
    let drop_axis = if n.x.abs() >= n.y.abs() && n.x.abs() >= n.z.abs() {
        0
    } else if n.y.abs() >= n.z.abs() {
        1
    } else {
        2
    };
    let proj = |p: Vec3| -> (f64, f64) {
        match drop_axis {
            0 => (p.y, p.z),
            1 => (p.z, p.x),
            _ => (p.x, p.y),
        }
    };
    let mut pa = [proj(a[0]), proj(a[1]), proj(a[2])];
    let mut pb = [proj(b[0]), proj(b[1]), proj(b[2])];
    let cross2 = |p0: (f64, f64), p1: (f64, f64), p2: (f64, f64)| -> f64 {
        (p1.0 - p0.0) * (p2.1 - p0.1) - (p1.1 - p0.1) * (p2.0 - p0.0)
    };
    if cross2(pa[0], pa[1], pa[2]) < 0.0 {
        pa.swap(1, 2);
    }
    if cross2(pb[0], pb[1], pb[2]) < 0.0 {
        pb.swap(1, 2);
    }
    let mut poly: SmallVec<[(f64, f64); 8]> = SmallVec::from_slice(&pa);
    for i in 0..3 {
        poly = clip_poly_2d_halfplane(&poly, pb[i], pb[(i + 1) % 3]);
        if poly.len() < 3 {
            return 0.0;
        }
    }
    let mut area2 = 0.0;
    for i in 0..poly.len() {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % poly.len()];
        area2 += p0.0 * p1.1 - p1.0 * p0.1;
    }
    0.5 * area2.abs()
}

fn tri_plane_overlap_interval(tri: &[Vec3; 3], dists: [f64; 3], line_dir: Vec3, eps: f64) -> Option<(f64, f64)> {
    let mut tmin = f64::INFINITY;
    let mut tmax = f64::NEG_INFINITY;
    let mut count = 0usize;
    for k in 0..3 {
        if dists[k].abs() <= eps {
            let t = tri[k].dot(line_dir);
            tmin = tmin.min(t);
            tmax = tmax.max(t);
            count += 1;
        }
        let kn = (k + 1) % 3;
        if (dists[k] > eps && dists[kn] < -eps) || (dists[k] < -eps && dists[kn] > eps) {
            let frac = dists[k] / (dists[k] - dists[kn]);
            let p = tri[k] + (tri[kn] - tri[k]) * frac;
            let t = p.dot(line_dir);
            tmin = tmin.min(t);
            tmax = tmax.max(t);
            count += 1;
        }
    }
    if count > 0 {
        Some((tmin, tmax))
    } else {
        None
    }
}

fn tris_overlap_3d(a: &Tri, b: &Tri, scale: f64) -> bool {
    let plane_eps = 1e-7 * scale.max(1e-9);
    let da = [
        b.normal.dot(a.v[0]) - b.w,
        b.normal.dot(a.v[1]) - b.w,
        b.normal.dot(a.v[2]) - b.w,
    ];
    if (da[0] > plane_eps && da[1] > plane_eps && da[2] > plane_eps)
        || (da[0] < -plane_eps && da[1] < -plane_eps && da[2] < -plane_eps)
    {
        return false;
    }
    let db = [
        a.normal.dot(b.v[0]) - a.w,
        a.normal.dot(b.v[1]) - a.w,
        a.normal.dot(b.v[2]) - a.w,
    ];
    if (db[0] > plane_eps && db[1] > plane_eps && db[2] > plane_eps)
        || (db[0] < -plane_eps && db[1] < -plane_eps && db[2] < -plane_eps)
    {
        return false;
    }
    let line_dir = a.normal.cross(b.normal);
    if line_dir.len_sq() < 1e-10 {
        let area = coplanar_tris_overlap_area(&a.v, &b.v, a.normal);
        let area_eps = 1e-10 * scale * scale;
        return area > area_eps;
    }
    let d = line_dir.normalized();
    let Some((ta0, ta1)) = tri_plane_overlap_interval(&a.v, da, d, plane_eps) else {
        return false;
    };
    let Some((tb0, tb1)) = tri_plane_overlap_interval(&b.v, db, d, plane_eps) else {
        return false;
    };
    ta0.max(tb0) < ta1.min(tb1) - 1e-7 * scale.max(1e-9)
}

/// Fast per-component AABB + BVH inter-shell overlap check for multi-component meshes.
/// Zero cost for single-component meshes; cleanly permits valid negative-volume inner cavities
/// (e.g. closed `shell(..., open_top=false)`) whose triangles do not intersect the outer shell.
pub fn has_overlapping_components(mesh: &PolyMesh) -> bool {
    let n_faces = mesh.faces.len();
    if n_faces < 2 {
        return false;
    }

    // 1. Sort-based face-edge Union-Find to partition connected shell components
    let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(n_faces * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        let fi32 = fi as u32;
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (a, b) = if u < v { (u as u32, v as u32) } else { (v as u32, u as u32) };
                edges.push((a, b, fi32));
            }
        }
    }
    edges.sort_unstable_by_key(|&(a, b, _)| ((a as u64) << 32) | (b as u64));

    let mut parent: Vec<u32> = (0..n_faces as u32).collect();
    let find = |parent: &mut [u32], mut x: u32| -> u32 {
        while parent[x as usize] != x {
            let gp = parent[parent[x as usize] as usize];
            parent[x as usize] = gp;
            x = gp;
        }
        x
    };
    let mut i = 0;
    let m = edges.len();
    while i < m {
        let (u, v, f0) = edges[i];
        let mut j = i + 1;
        while j < m && edges[j].0 == u && edges[j].1 == v {
            let ra = find(&mut parent, f0);
            let rb = find(&mut parent, edges[j].2);
            if ra != rb {
                parent[rb as usize] = ra;
            }
            j += 1;
        }
        i = j;
    }

    let mut root_to_cid = vec![u32::MAX; n_faces];
    let mut comp_faces: Vec<Vec<usize>> = Vec::new();
    for fi in 0..n_faces {
        let r = find(&mut parent, fi as u32) as usize;
        if root_to_cid[r] == u32::MAX {
            root_to_cid[r] = comp_faces.len() as u32;
            comp_faces.push(Vec::new());
        }
        comp_faces[root_to_cid[r] as usize].push(fi);
    }

    let nc = comp_faces.len();
    if nc <= 1 {
        return false;
    }

    // 2. Per-component AABB and signed volume (fast O(N) pass)
    let mut comp_bbs: Vec<Aabb> = Vec::with_capacity(nc);
    let mut comp_vols: Vec<f64> = Vec::with_capacity(nc);
    let mut global_bb = Aabb::empty();
    for c_faces in &comp_faces {
        let mut bb = Aabb::empty();
        let mut vol6 = 0.0;
        for &fi in c_faces {
            for &vi in &mesh.faces[fi].verts {
                bb.include(mesh.verts[vi]);
            }
            for [a, b, c] in mesh.triangulate_face(fi) {
                vol6 += mesh.verts[a].dot(mesh.verts[b].cross(mesh.verts[c]));
            }
        }
        global_bb.min = global_bb.min.min(bb.min);
        global_bb.max = global_bb.max.max(bb.max);
        comp_bbs.push(bb);
        comp_vols.push(vol6 / 6.0);
    }

    let mesh_scale = global_bb.size().x.max(global_bb.size().y).max(global_bb.size().z).max(1e-9);
    let aabb_eps = 1e-6 * mesh_scale;

    // 3. Lazy per-component triangle + BVH build ONLY for components with an AABB overlap
    let mut comp_data: Vec<Option<(Vec<Tri>, TriBvh)>> = (0..nc).map(|_| None).collect();
    let ensure_comp = |cid: usize, comp_data: &mut [Option<(Vec<Tri>, TriBvh)>]| {
        if comp_data[cid].is_some() {
            return;
        }
        let mut tris = Vec::with_capacity(comp_faces[cid].len() * 2);
        for &fi in &comp_faces[cid] {
            for [a, b, c] in mesh.triangulate_face(fi) {
                if let Some(t) = Tri::from_verts(mesh.verts[a], mesh.verts[b], mesh.verts[c], 0, 0, 0) {
                    tris.push(t);
                }
            }
        }
        let bvh = TriBvh::build(&tris);
        comp_data[cid] = Some((tris, bvh));
    };

    let mut hits: Vec<u32> = Vec::with_capacity(32);
    for ci in 0..nc {
        for cj in (ci + 1)..nc {
            if !comp_bbs[ci].overlaps(&comp_bbs[cj], aabb_eps) {
                continue;
            }
            ensure_comp(ci, &mut comp_data);
            ensure_comp(cj, &mut comp_data);
            let (tris_i, bvh_i) = comp_data[ci].as_ref().unwrap();
            let (tris_j, bvh_j) = comp_data[cj].as_ref().unwrap();

            // Check triangle-triangle crossing or coplanar face overlap
            for ta in tris_i {
                bvh_j.query_aabb(&ta.aabb, aabb_eps, &mut hits);
                for &tb_idx in &hits {
                    if tris_overlap_3d(ta, &tris_j[tb_idx as usize], mesh_scale) {
                        return true;
                    }
                }
            }

            // Check solid-inside-solid full containment (skip valid negative-volume inner cavities!)
            if comp_vols[ci] > 1e-12 && comp_vols[cj] > 1e-12 {
                if let Some(t0) = tris_i.first() {
                    if bvh_j.point_inside(tris_j, t0.centroid) {
                        return true;
                    }
                }
                if let Some(t0) = tris_j.first() {
                    if bvh_i.point_inside(tris_i, t0.centroid) {
                        return true;
                    }
                }
            }
        }
    }

    false
}

/// Fast BVH-accelerated geometric self-intersection detector for a single mesh.
/// Checks every pair of non-adjacent triangles (sharing zero vertex indices and no coincident
/// vertex coordinates) whose AABBs overlap, returning `true` if any pair crosses or overlaps in 3D.
pub fn has_self_intersections(mesh: &PolyMesh) -> bool {
    if mesh.faces.len() < 2 {
        return false;
    }
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return false;
    }
    let mesh_scale = bb.size().x.max(bb.size().y).max(bb.size().z).max(1e-9);
    let aabb_eps = 1e-6 * mesh_scale;
    let weld_sq = (1e-5 * mesh_scale).powi(2);

    let mut tris: Vec<Tri> = Vec::with_capacity(mesh.faces.len() * 2);
    let mut tri_v: Vec<[usize; 3]> = Vec::with_capacity(mesh.faces.len() * 2);
    for fi in 0..mesh.faces.len() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            if a == b || b == c || c == a {
                continue;
            }
            if let Some(t) = Tri::from_verts(mesh.verts[a], mesh.verts[b], mesh.verts[c], 0, 0, 0) {
                tris.push(t);
                tri_v.push([a, b, c]);
            }
        }
    }
    let nt = tris.len();
    if nt < 2 {
        return false;
    }
    let bvh = TriBvh::build(&tris);
    let mut hits: Vec<u32> = Vec::with_capacity(32);

    for i in 0..nt {
        let vi = tri_v[i];
        let ti = &tris[i];
        bvh.query_aabb(&ti.aabb, aabb_eps, &mut hits);
        for &j_u32 in &hits {
            let j = j_u32 as usize;
            if j <= i {
                continue;
            }
            let vj = tri_v[j];
            // Skip topologically adjacent triangles sharing any vertex
            if vi[0] == vj[0] || vi[0] == vj[1] || vi[0] == vj[2]
                || vi[1] == vj[0] || vi[1] == vj[1] || vi[1] == vj[2]
                || vi[2] == vj[0] || vi[2] == vj[1] || vi[2] == vj[2]
            {
                continue;
            }
            let tj = &tris[j];
            // Skip triangles meeting at a coincident unwelded vertex
            let mut shares_pos = false;
            'pos_chk: for p in &ti.v {
                for q in &tj.v {
                    if (*p - *q).len_sq() <= weld_sq {
                        shares_pos = true;
                        break 'pos_chk;
                    }
                }
            }
            if shares_pos {
                continue;
            }
            if tris_overlap_3d(ti, tj, mesh_scale) {
                return true;
            }
        }
    }
    false
}
