//! Watertight, manifold, semantically tagged primitive & procedural generators.
//! All primitives follow Z-up right-handed coordinates with exact outward winding.

use crate::math::Vec3;
use crate::surface::{Surface, MIN_ANALYTIC_SEGS};
use crate::mesh::PolyMesh;
use smallvec::smallvec;
use std::f64::consts::PI;

/// Axis-aligned box centered at the origin with dimensions (sx, sy, sz).
pub fn make_box(sx: f64, sy: f64, sz: f64, op_id: u32) -> PolyMesh {
    if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
        return PolyMesh::new();
    }
    let hx = sx * 0.5;
    let hy = sy * 0.5;
    let hz = sz * 0.5;
    let mut m = PolyMesh::new();
    let v = [
        m.add_vert(Vec3::new(-hx, -hy, -hz)), // 0
        m.add_vert(Vec3::new(hx, -hy, -hz)),  // 1
        m.add_vert(Vec3::new(hx, hy, -hz)),   // 2
        m.add_vert(Vec3::new(-hx, hy, -hz)),  // 3
        m.add_vert(Vec3::new(-hx, -hy, hz)),  // 4
        m.add_vert(Vec3::new(hx, -hy, hz)),   // 5
        m.add_vert(Vec3::new(hx, hy, hz)),    // 6
        m.add_vert(Vec3::new(-hx, hy, hz)),   // 7
    ];
    m.add_face(smallvec![v[4], v[5], v[6], v[7]], op_id, Some("top"));
    m.add_face(smallvec![v[0], v[3], v[2], v[1]], op_id, Some("bottom"));
    m.add_face(smallvec![v[0], v[1], v[5], v[4]], op_id, Some("front"));
    m.add_face(smallvec![v[2], v[3], v[7], v[6]], op_id, Some("back"));
    m.add_face(smallvec![v[3], v[0], v[4], v[7]], op_id, Some("left"));
    m.add_face(smallvec![v[1], v[2], v[6], v[5]], op_id, Some("right"));
    m
}

/// Regular N-sided prism (or cylinder when segs is large) aligned with Z, centered at origin.
/// Vertices start at angle 0 (+X), so a 6-sided prism has X in [-r, r] and Y in [-0.866r, 0.866r].
pub fn make_cylinder(radius: f64, height: f64, segs: usize, op_id: u32) -> PolyMesh {
    make_cone(radius, radius, height, segs, op_id)
}

/// Cone or frustum aligned with Z, centered at origin (z in [-h/2, +h/2]).
pub fn make_cone(r_bot: f64, r_top: f64, height: f64, segs: usize, op_id: u32) -> PolyMesh {
    let segs = segs.clamp(3, 128);
    let hz = height * 0.5;
    let mut m = PolyMesh::new();

    if !height.is_finite()
        || height <= 1e-9
        || !r_bot.is_finite()
        || !r_top.is_finite()
        || r_bot < 0.0
        || r_top < 0.0
        || (r_top <= 1e-9 && r_bot <= 1e-9)
    {
        return m;
    }

    if r_top <= 1e-9 {
        let apex = m.add_vert(Vec3::new(0.0, 0.0, hz));
        let mut bot_ring = Vec::with_capacity(segs);
        for i in 0..segs {
            let a = 2.0 * PI * (i as f64) / (segs as f64);
            bot_ring.push(m.add_vert(Vec3::new(r_bot * a.cos(), r_bot * a.sin(), -hz)));
        }
        let f0 = m.faces.len();
        for i in 0..segs {
            let j = (i + 1) % segs;
            m.add_face(smallvec![bot_ring[i], bot_ring[j], apex], op_id, Some("side"));
        }
        if segs >= MIN_ANALYTIC_SEGS {
            m.set_surface_from(f0, Surface::Cone { origin: Vec3::new(0.0, 0.0, -hz), axis: Vec3::Z, radius: r_bot, tan_a: -r_bot / height });
        }
        let bot_rev: smallvec::SmallVec<[usize; 4]> = bot_ring.iter().rev().copied().collect();
        m.add_face(bot_rev, op_id, Some("bottom"));
        return m;
    }

    if r_bot <= 1e-9 {
        let apex = m.add_vert(Vec3::new(0.0, 0.0, -hz));
        let mut top_ring = Vec::with_capacity(segs);
        for i in 0..segs {
            let a = 2.0 * PI * (i as f64) / (segs as f64);
            top_ring.push(m.add_vert(Vec3::new(r_top * a.cos(), r_top * a.sin(), hz)));
        }
        let f0 = m.faces.len();
        for i in 0..segs {
            let j = (i + 1) % segs;
            m.add_face(smallvec![apex, top_ring[j], top_ring[i]], op_id, Some("side"));
        }
        if segs >= MIN_ANALYTIC_SEGS {
            m.set_surface_from(f0, Surface::Cone { origin: Vec3::new(0.0, 0.0, -hz), axis: Vec3::Z, radius: 0.0, tan_a: r_top / height });
        }
        let top_f: smallvec::SmallVec<[usize; 4]> = top_ring.iter().copied().collect();
        m.add_face(top_f, op_id, Some("top"));
        return m;
    }

    let mut bot_ring = Vec::with_capacity(segs);
    let mut top_ring = Vec::with_capacity(segs);
    for i in 0..segs {
        let a = 2.0 * PI * (i as f64) / (segs as f64);
        let (s, c) = a.sin_cos();
        bot_ring.push(m.add_vert(Vec3::new(r_bot * c, r_bot * s, -hz)));
        top_ring.push(m.add_vert(Vec3::new(r_top * c, r_top * s, hz)));
    }
    let f0 = m.faces.len();
    for i in 0..segs {
        let j = (i + 1) % segs;
        m.add_face(
            smallvec![bot_ring[i], bot_ring[j], top_ring[j], top_ring[i]],
            op_id,
            Some("side"),
        );
    }
    if segs >= MIN_ANALYTIC_SEGS {
        let surf = if (r_top - r_bot).abs() <= 1e-12 * r_bot.max(1.0) {
            Surface::Cylinder { origin: Vec3::ZERO, axis: Vec3::Z, radius: r_bot }
        } else {
            Surface::Cone { origin: Vec3::new(0.0, 0.0, -hz), axis: Vec3::Z, radius: r_bot, tan_a: (r_top - r_bot) / height }
        };
        m.set_surface_from(f0, surf);
    }
    let bot_rev: smallvec::SmallVec<[usize; 4]> = bot_ring.iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    let top_f: smallvec::SmallVec<[usize; 4]> = top_ring.iter().copied().collect();
    m.add_face(top_f, op_id, Some("top"));
    m
}

/// UV sphere centered at origin.
pub fn make_sphere(radius: f64, u_segs: usize, v_segs: usize, op_id: u32) -> PolyMesh {
    if !radius.is_finite() || radius <= 1e-9 {
        return PolyMesh::new();
    }
    let u_segs = u_segs.clamp(4, 96);
    let v_segs = v_segs.clamp(3, 48);
    let mut m = PolyMesh::new();
    let south = m.add_vert(Vec3::new(0.0, 0.0, -radius));
    let north = m.add_vert(Vec3::new(0.0, 0.0, radius));
    let mut rings = Vec::with_capacity(v_segs - 1);
    for iv in 1..v_segs {
        let phi = -PI * 0.5 + PI * (iv as f64) / (v_segs as f64);
        let (sp, cp) = phi.sin_cos();
        let mut ring = Vec::with_capacity(u_segs);
        for iu in 0..u_segs {
            let th = 2.0 * PI * (iu as f64) / (u_segs as f64);
            let (st, ct) = th.sin_cos();
            ring.push(m.add_vert(Vec3::new(radius * cp * ct, radius * cp * st, radius * sp)));
        }
        rings.push(ring);
    }
    // South cap
    for iu in 0..u_segs {
        let j = (iu + 1) % u_segs;
        m.add_face(smallvec![south, rings[0][j], rings[0][iu]], op_id, Some("surface"));
    }
    // Middle quads
    for ir in 0..(rings.len() - 1) {
        for iu in 0..u_segs {
            let j = (iu + 1) % u_segs;
            m.add_face(
                smallvec![rings[ir][iu], rings[ir][j], rings[ir + 1][j], rings[ir + 1][iu]],
                op_id,
                Some("surface"),
            );
        }
    }
    // North cap
    let last = rings.len() - 1;
    for iu in 0..u_segs {
        let j = (iu + 1) % u_segs;
        m.add_face(smallvec![north, rings[last][iu], rings[last][j]], op_id, Some("surface"));
    }
    if u_segs >= MIN_ANALYTIC_SEGS && v_segs >= MIN_ANALYTIC_SEGS / 2 {
        m.set_surface_from(0, Surface::Sphere { center: Vec3::ZERO, radius });
    }
    m
}

/// Torus centered at origin lying in the XY plane.
pub fn make_torus(major_r: f64, minor_r: f64, major_segs: usize, minor_segs: usize, op_id: u32) -> PolyMesh {
    if !major_r.is_finite() || !minor_r.is_finite() || major_r <= 1e-9 || minor_r <= 1e-9 {
        return PolyMesh::new();
    }
    let major_segs = major_segs.clamp(6, 96);
    let minor_segs = minor_segs.clamp(4, 48);
    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(major_segs);
    for i in 0..major_segs {
        let u = 2.0 * PI * (i as f64) / (major_segs as f64);
        let (su, cu) = u.sin_cos();
        let mut ring = Vec::with_capacity(minor_segs);
        for j in 0..minor_segs {
            let v = 2.0 * PI * (j as f64) / (minor_segs as f64);
            let (sv, cv) = v.sin_cos();
            let r = major_r + minor_r * cv;
            ring.push(m.add_vert(Vec3::new(r * cu, r * su, minor_r * sv)));
        }
        rings.push(ring);
    }
    for i in 0..major_segs {
        let ni = (i + 1) % major_segs;
        for j in 0..minor_segs {
            let nj = (j + 1) % minor_segs;
            m.add_face(
                smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]],
                op_id,
                Some("surface"),
            );
        }
    }
    if major_segs >= MIN_ANALYTIC_SEGS && minor_segs >= MIN_ANALYTIC_SEGS / 2 {
        m.set_surface_from(0, Surface::Torus { center: Vec3::ZERO, axis: Vec3::Z, major: major_r, minor: minor_r });
    }
    m.ensure_outward_winding();
    m
}

/// Revolve a 2D (radius, z) profile around the Z axis to form a watertight solid of revolution.
/// If the first or last point has radius > 0, it is automatically closed to the Z axis at that Z.
pub fn make_revolve(profile: &[(f64, f64)], segs: usize, op_id: u32) -> Result<PolyMesh, String> {
    if profile.len() < 2 {
        return Err("revolve profile requires at least 2 (r, z) points".into());
    }
    let segs = segs.clamp(6, 128);
    // Clean consecutive duplicates and build explicit list starting/ending at r=0 if needed
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for &(r, z) in profile {
        let r = r.max(0.0);
        if let Some(&(pr, pz)) = pts.last() {
            if (pr - r).hypot(pz - z) < 1e-9 {
                continue;
            }
        }
        pts.push((r, z));
    }
    if pts.len() < 2 {
        return Err("revolve profile collapsed to fewer than 2 distinct points".into());
    }
    let closed_loop = (pts[0].0 - pts.last().unwrap().0).hypot(pts[0].1 - pts.last().unwrap().1) < 1e-7;
    if closed_loop {
        pts.pop();
    } else {
        if pts[0].0 > 1e-7 {
            pts.insert(0, (0.0, pts[0].1));
        }
        if pts.last().unwrap().0 > 1e-7 {
            let lz = pts.last().unwrap().1;
            pts.push((0.0, lz));
        }
    }

    let mut m = PolyMesh::new();
    enum Ring {
        Pole(usize),
        Circle(Vec<usize>),
    }
    let mut rings = Vec::with_capacity(pts.len());
    for &(r, z) in &pts {
        if r <= 1e-7 {
            rings.push(Ring::Pole(m.add_vert(Vec3::new(0.0, 0.0, z))));
        } else {
            let mut ring = Vec::with_capacity(segs);
            for j in 0..segs {
                let a = 2.0 * PI * (j as f64) / (segs as f64);
                ring.push(m.add_vert(Vec3::new(r * a.cos(), r * a.sin(), z)));
            }
            rings.push(Ring::Circle(ring));
        }
    }

    let n = rings.len();
    let seg_count = if closed_loop { n } else { n - 1 };
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        let f0 = m.faces.len();
        let (r0, z0) = pts[i];
        let (r1, z1) = pts[ni];
        match (&rings[i], &rings[ni]) {
            (Ring::Pole(_), Ring::Pole(_)) => {}
            (Ring::Pole(p), Ring::Circle(c)) => {
                for j in 0..segs {
                    let nj = (j + 1) % segs;
                    m.add_face(smallvec![*p, c[nj], c[j]], op_id, Some("cap"));
                }
            }
            (Ring::Circle(c), Ring::Pole(p)) => {
                for j in 0..segs {
                    let nj = (j + 1) % segs;
                    m.add_face(smallvec![c[j], c[nj], *p], op_id, Some("cap"));
                }
            }
            (Ring::Circle(c0), Ring::Circle(c1)) => {
                for j in 0..segs {
                    let nj = (j + 1) % segs;
                    m.add_face(smallvec![c0[j], c0[nj], c1[nj], c1[j]], op_id, Some("profile"));
                }
            }
        }
        // exact surface of revolution of this straight profile segment
        if segs >= MIN_ANALYTIC_SEGS && (z1 - z0).abs() > 1e-12 {
            let surf = if (r1 - r0).abs() <= 1e-12 * r0.max(1.0) {
                Surface::Cylinder { origin: Vec3::ZERO, axis: Vec3::Z, radius: r0 }
            } else {
                Surface::Cone { origin: Vec3::new(0.0, 0.0, z0), axis: Vec3::Z, radius: r0, tan_a: (r1 - r0) / (z1 - z0) }
            };
            m.set_surface_from(f0, surf);
        }
    }
    m.ensure_outward_winding();
    Ok(m)
}

/// Sweep a circular tube along a 3D polyline using twist-free parallel transport frames.
pub fn make_tube(points: &[Vec3], radius: f64, ring_segs: usize, closed: bool, op_id: u32) -> Result<PolyMesh, String> {
    if !radius.is_finite() || radius <= 1e-9 {
        return Err(format!("tube requires radius > 0 (got {radius})"));
    }
    if points.len() < 2 {
        return Err("tube requires at least 2 path points".into());
    }
    if points.len() > 256 {
        return Err("tube path exceeds maximum of 256 points".into());
    }
    let ring_segs = ring_segs.clamp(6, 64);
    let n = points.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if closed {
            points[(i + 1) % n] - points[(i + n - 1) % n]
        } else if i == 0 {
            points[1] - points[0]
        } else if i == n - 1 {
            points[n - 1] - points[n - 2]
        } else {
            points[i + 1] - points[i - 1]
        };
        let tn = t.normalized();
        if tn.len_sq() < 1e-12 {
            return Err("tube contains duplicate adjacent points".into());
        }
        tangents.push(tn);
    }

    // Initial frame
    let mut normal = if tangents[0].y.abs() < 0.9 {
        tangents[0].cross(Vec3::Y).normalized()
    } else {
        tangents[0].cross(Vec3::X).normalized()
    };
    let mut binormal = tangents[0].cross(normal).normalized();

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(n);

    for i in 0..n {
        if i > 0 {
            let t_prev = tangents[i - 1];
            let t_curr = tangents[i];
            let axis = t_prev.cross(t_curr);
            let sin_a = axis.len();
            if sin_a > 1e-9 {
                let ax = axis / sin_a;
                let cos_a = t_prev.dot(t_curr).clamp(-1.0, 1.0);
                let ang = sin_a.atan2(cos_a);
                normal = rodrigues(normal, ax, ang).normalized();
                binormal = t_curr.cross(normal).normalized();
            }
        }
        let mut ring = Vec::with_capacity(ring_segs);
        for j in 0..ring_segs {
            let a = 2.0 * PI * (j as f64) / (ring_segs as f64);
            let (s, c) = a.sin_cos();
            let p = points[i] + normal * (radius * c) + binormal * (radius * s);
            ring.push(m.add_vert(p));
        }
        rings.push(ring);
    }

    let seg_count = if closed { n } else { n - 1 };
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        for j in 0..ring_segs {
            let nj = (j + 1) % ring_segs;
            m.add_face(
                smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]],
                op_id,
                Some("tube"),
            );
        }
    }
    if !closed {
        // Wall faces traverse rings[0] in reverse (nj -> j) and rings[n-1] forward (j -> nj),
        // so start_cap must traverse forward (j -> nj) and end_cap reverse (nj -> j) for consistent manifold winding.
        let start_cap: smallvec::SmallVec<[usize; 4]> = rings[0].iter().copied().collect();
        m.add_face(start_cap, op_id, Some("cap_start"));
        let end_cap: smallvec::SmallVec<[usize; 4]> = rings[n - 1].iter().rev().copied().collect();
        m.add_face(end_cap, op_id, Some("cap_end"));
    }
    m.ensure_outward_winding();
    Ok(m)
}

/// Elliptical arc tube in the XZ plane (ideal for handles, arches, hooks).
pub fn make_arc_tube(
    center: Vec3,
    rx: f64,
    rz: f64,
    start_deg: f64,
    end_deg: f64,
    tube_r: f64,
    arc_segs: usize,
    ring_segs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !tube_r.is_finite() || tube_r <= 1e-9 {
        return Err(format!("arc_tube requires r > 0 (got {tube_r})"));
    }
    if !rx.is_finite() || !rz.is_finite() || (rx.abs() <= 1e-9 && rz.abs() <= 1e-9) {
        return Err(format!("arc_tube requires non-zero rx or rz (got rx={rx}, rz={rz})"));
    }
    if !(end_deg - start_deg).is_finite() || (end_deg - start_deg).abs() <= 1e-6 {
        return Err("arc_tube requires non-zero angular span".into());
    }
    let arc_segs = arc_segs.clamp(4, 128);
    let mut pts = Vec::with_capacity(arc_segs + 1);
    for i in 0..=arc_segs {
        let t = (start_deg + (end_deg - start_deg) * (i as f64) / (arc_segs as f64)).to_radians();
        pts.push(Vec3::new(center.x + rx * t.cos(), center.y, center.z + rz * t.sin()));
    }
    let mut m = make_tube(&pts, tube_r, ring_segs, false, op_id)?;
    // A circular arc swept by a circle is a torus section (the XZ arc revolves about +Y).
    if (rx - rz).abs() <= 1e-9 * rx.abs().max(1.0) && arc_segs >= MIN_ANALYTIC_SEGS && ring_segs >= MIN_ANALYTIC_SEGS / 2 {
        let torus = std::sync::Arc::new(Surface::Torus { center, axis: Vec3::Y, major: rx.abs(), minor: tube_r });
        for f in &mut m.faces {
            if f.has_tag("tube") {
                f.surf = Some(torus.clone());
            }
        }
    }
    Ok(m)
}

/// Extrude a 2D simple polygon along Z from z0 to z1.
pub fn make_extrude_2d(pts_2d: &[(f64, f64)], z0: f64, z1: f64, op_id: u32) -> Result<PolyMesh, String> {
    if pts_2d.len() < 3 {
        return Err("extrude_2d requires at least 3 2D points".into());
    }
    if !z0.is_finite() || !z1.is_finite() || (z1 - z0).abs() <= 1e-9 {
        return Err(format!("extrude_2d requires |z1 - z0| > 0 (got z0={z0}, z1={z1})"));
    }
    // Ensure CCW winding in XY
    let mut area2 = 0.0;
    let n = pts_2d.len();
    for i in 0..n {
        let (x0, y0) = pts_2d[i];
        let (x1, y1) = pts_2d[(i + 1) % n];
        area2 += x0 * y1 - x1 * y0;
    }
    if !area2.is_finite() || area2.abs() <= 1e-12 {
        return Err("extrude_2d requires non-degenerate 2D polygon with positive area".into());
    }
    let pts: Vec<(f64, f64)> = if area2 < 0.0 {
        pts_2d.iter().rev().copied().collect()
    } else {
        pts_2d.to_vec()
    };

    let mut m = PolyMesh::new();
    let mut bot = Vec::with_capacity(n);
    let mut top = Vec::with_capacity(n);
    for &(x, y) in &pts {
        bot.push(m.add_vert(Vec3::new(x, y, z0)));
        top.push(m.add_vert(Vec3::new(x, y, z1)));
    }
    for i in 0..n {
        let j = (i + 1) % n;
        m.add_face(smallvec![bot[i], bot[j], top[j], top[i]], op_id, Some("side"));
    }
    let bot_rev: smallvec::SmallVec<[usize; 4]> = bot.iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    let top_f: smallvec::SmallVec<[usize; 4]> = top.iter().copied().collect();
    m.add_face(top_f, op_id, Some("top"));
    m.ensure_outward_winding();
    Ok(m)
}

/// Hollow cylinder / pipe aligned with Z, centered at origin (`z in [-h/2, +h/2]`).
/// Exact genus=1 manifold topology with zero booleans required.
pub fn make_pipe(r_out: f64, r_in: f64, height: f64, segs: usize, op_id: u32) -> Result<PolyMesh, String> {
    if r_out <= 1e-6 || r_in <= 1e-6 || r_in >= r_out - 1e-6 {
        return Err(format!("pipe requires 0 < r_in ({r_in}) < r_out ({r_out})"));
    }
    if height <= 1e-6 {
        return Err("pipe height must be positive".into());
    }
    let segs = segs.clamp(6, 128);
    let hz = height * 0.5;
    let mut m = PolyMesh::new();
    let mut ob = Vec::with_capacity(segs);
    let mut ot = Vec::with_capacity(segs);
    let mut ib = Vec::with_capacity(segs);
    let mut it = Vec::with_capacity(segs);
    for i in 0..segs {
        let a = 2.0 * PI * (i as f64) / (segs as f64);
        let (s, c) = a.sin_cos();
        ob.push(m.add_vert(Vec3::new(r_out * c, r_out * s, -hz)));
        ot.push(m.add_vert(Vec3::new(r_out * c, r_out * s, hz)));
        ib.push(m.add_vert(Vec3::new(r_in * c, r_in * s, -hz)));
        it.push(m.add_vert(Vec3::new(r_in * c, r_in * s, hz)));
    }
    let exact = segs >= MIN_ANALYTIC_SEGS;
    let outer = std::sync::Arc::new(Surface::Cylinder { origin: Vec3::ZERO, axis: Vec3::Z, radius: r_out });
    let inner = std::sync::Arc::new(Surface::Cylinder { origin: Vec3::ZERO, axis: Vec3::Z, radius: r_in });
    for i in 0..segs {
        let j = (i + 1) % segs;
        // Outer wall (outward normal)
        m.add_face(smallvec![ob[i], ob[j], ot[j], ot[i]], op_id, Some("side"));
        if exact {
            m.faces.last_mut().unwrap().surf = Some(outer.clone());
        }
        // Inner bore (inward normal toward Z axis)
        m.add_face(smallvec![ib[j], ib[i], it[i], it[j]], op_id, Some("bore"));
        if exact {
            m.faces.last_mut().unwrap().surf = Some(inner.clone());
        }
        // Top annulus (+Z normal)
        m.add_face(smallvec![ot[i], ot[j], it[j], it[i]], op_id, Some("top"));
        // Bottom annulus (-Z normal)
        m.add_face(smallvec![ob[j], ob[i], ib[i], ib[j]], op_id, Some("bottom"));
    }
    m.ensure_outward_winding();
    Ok(m)
}

/// Resample a closed 2D CCW polygon uniformly by perimeter arc-length to `n` vertices,
/// phase-aligned so vertex 0 sits closest to angle 0 (+X from centroid) to prevent loft twist.
fn resample_closed_2d(pts_raw: &[(f64, f64)], n: usize) -> Result<Vec<(f64, f64)>, String> {
    if pts_raw.len() < 3 {
        return Err("loft profile requires at least 3 2D points".into());
    }
    // Ensure CCW winding
    let mut area2 = 0.0;
    let m = pts_raw.len();
    for i in 0..m {
        let (x0, y0) = pts_raw[i];
        let (x1, y1) = pts_raw[(i + 1) % m];
        area2 += x0 * y1 - x1 * y0;
    }
    let pts: Vec<(f64, f64)> = if area2 < 0.0 {
        pts_raw.iter().rev().copied().collect()
    } else {
        pts_raw.to_vec()
    };
    let mut cum = Vec::with_capacity(m + 1);
    cum.push(0.0);
    for i in 0..m {
        let a = pts[i];
        let b = pts[(i + 1) % m];
        cum.push(cum.last().unwrap() + (b.0 - a.0).hypot(b.1 - a.1));
    }
    let total = *cum.last().unwrap();
    if total < 1e-9 {
        return Err("loft profile has zero perimeter".into());
    }
    let mut sampled = Vec::with_capacity(n);
    let mut seg = 0usize;
    for k in 0..n {
        let target = total * (k as f64) / (n as f64);
        while seg + 1 < m && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 - s0 > 1e-12 { (target - s0) / (s1 - s0) } else { 0.0 };
        let a = pts[seg];
        let b = pts[(seg + 1) % m];
        sampled.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
    }
    // Rotate vertex ring so index 0 is closest to angle 0 (+X relative to centroid)
    let (mut cx, mut cy) = (0.0, 0.0);
    for &(x, y) in &sampled {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;
    let mut best_i = 0usize;
    let mut best_ang = f64::INFINITY;
    for (i, &(x, y)) in sampled.iter().enumerate() {
        let ang = (y - cy).atan2(x - cx).abs();
        if ang < best_ang {
            best_ang = ang;
            best_i = i;
        }
    }
    sampled.rotate_left(best_i);
    Ok(sampled)
}

/// Watertight loft interpolating arbitrary 2D cross-section polygons across elevations `(z, poly_2d)`.
pub fn make_loft(sections: &[(f64, Vec<(f64, f64)>)], segs: usize, op_id: u32) -> Result<PolyMesh, String> {
    make_loft_ex(sections, segs, false, op_id)
}

/// Loft whose side wall is an exact B-spline surface: degree 1 around each section (polygon
/// corners stay sharp) and, along Z, degree 1 (ruled, default) or a cubic interpolating
/// B-spline through all sections (`smooth = true`), in which case intermediate rings are sampled
/// from the surface so the mesh and the exported NURBS agree.
pub fn make_loft_ex(sections: &[(f64, Vec<(f64, f64)>)], segs: usize, smooth: bool, op_id: u32) -> Result<PolyMesh, String> {
    if sections.len() < 2 {
        return Err("loft requires at least 2 (z, profile) sections".into());
    }
    let segs = segs.clamp(8, 128);
    let mut ordered = sections.to_vec();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
    for w in ordered.windows(2) {
        if (w[1].0 - w[0].0).abs() < 1e-9 {
            return Err("loft sections must have distinct z".into());
        }
    }
    let ns = ordered.len();
    // section grid: grid[k][i] = point i of section k
    let mut grid: Vec<Vec<Vec3>> = Vec::with_capacity(ns);
    for (z, prof) in &ordered {
        let resampled = resample_closed_2d(prof, segs)?;
        grid.push(resampled.into_iter().map(|(x, y)| Vec3::new(x, y, *z)).collect());
    }

    // --- exact B-spline surface. u runs around the section: degree 1 (polygon corners kept
    // sharp) or, when smooth, a periodic uniform cubic interpolating every section point.
    // v runs along the sections: degree 1 (ruled) or a clamped cubic through all sections.
    let deg_u = if smooth { 3 } else { 1 };
    let nu = segs + deg_u; // closed: degree-1 repeats column 0, periodic cubic wraps 3 columns
    let knots_u: Vec<f64> = if deg_u == 1 {
        let mut k = vec![0.0; nu + 2];
        for (i, kv) in k.iter_mut().enumerate().skip(1).take(nu) {
            *kv = (i - 1) as f64 / segs as f64;
        }
        k[nu + 1] = 1.0;
        k
    } else {
        // uniform unclamped knots: domain [knots[3], knots[nu]] = [0, 1]
        (0..nu + 4).map(|i| (i as f64 - 3.0) / segs as f64).collect()
    };
    let deg_v = if smooth { 3.min(ns - 1) } else { 1 };
    let z0 = ordered[0].0;
    let zl = ordered[ns - 1].0;
    let vparams: Vec<f64> = ordered.iter().map(|(z, _)| (z - z0) / (zl - z0)).collect();
    let mut knots_v = vec![0.0; ns + deg_v + 1];
    for k in knots_v.iter_mut().skip(ns) {
        *k = 1.0;
    }
    if deg_v == 1 {
        knots_v[2..ns].copy_from_slice(&vparams[1..ns - 1]);
    } else {
        for j in 1..ns - deg_v {
            knots_v[j + deg_v] = vparams[j..j + deg_v].iter().sum::<f64>() / deg_v as f64;
        }
    }
    // step 1: per section, control points around u
    let mut around: Vec<Vec<Vec3>> = Vec::with_capacity(ns);
    for row in &grid {
        if deg_u == 1 {
            let mut r = row.clone();
            r.push(row[0]);
            around.push(r);
        } else {
            // periodic uniform cubic interpolation: P_i = (c_{i-1} + 4 c_i + c_{i+1}) / 6
            let n = segs;
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                a[i * n + (i + n - 1) % n] += 1.0 / 6.0;
                a[i * n + i] += 4.0 / 6.0;
                a[i * n + (i + 1) % n] += 1.0 / 6.0;
            }
            let c = crate::surface::solve_dense(a, row.clone(), n).ok_or("loft: singular periodic interpolation")?;
            // unwrap: column j of the open representation is c[(j - 1) mod n]
            around.push((0..nu).map(|j| c[(j + n - 1) % n]).collect());
        }
    }
    // step 2: interpolate each u-column along v
    let mut ctrl = vec![Vec3::ZERO; nu * ns];
    for i in 0..nu {
        let col: Vec<Vec3> = (0..ns).map(|k| around[k][i]).collect();
        let cps = if deg_v == 1 {
            col
        } else {
            let mut a = vec![0.0; ns * ns];
            for (r, &t) in vparams.iter().enumerate() {
                let span = crate::surface::find_span(&knots_v, deg_v, ns, t);
                let b = crate::surface::basis_funs(&knots_v, deg_v, span, t);
                for (q, &v) in b.iter().enumerate() {
                    a[r * ns + span - deg_v + q] = v;
                }
            }
            crate::surface::solve_dense(a, col, ns).ok_or("loft: singular section interpolation")?
        };
        for (k, c) in cps.into_iter().enumerate() {
            ctrl[i * ns + k] = c;
        }
    }
    let bs = crate::surface::BSplineSurf { deg_u, deg_v, nu, nv: ns, ctrl, knots_u, knots_v, closed_u: true };

    // --- mesh rings: the sections themselves, plus surface samples between them when smooth
    let sub = if deg_v > 1 { 6 } else { 1 };
    let mut ring_pts: Vec<Vec<Vec3>> = Vec::new();
    for k in 0..ns {
        if k > 0 && sub > 1 {
            for s_ in 1..sub {
                let v = vparams[k - 1] + (vparams[k] - vparams[k - 1]) * s_ as f64 / sub as f64;
                ring_pts.push((0..segs).map(|i| bs.eval(i as f64 / segs as f64, v)).collect());
            }
        }
        ring_pts.push(if smooth {
            (0..segs).map(|i| bs.eval(i as f64 / segs as f64, vparams[k])).collect()
        } else {
            grid[k].clone()
        });
    }

    let mut m = PolyMesh::new();
    let rings: Vec<Vec<usize>> = ring_pts.iter().map(|r| r.iter().map(|&p| m.add_vert(p)).collect()).collect();
    for s in 0..(rings.len() - 1) {
        for i in 0..segs {
            let j = (i + 1) % segs;
            m.add_face(
                smallvec![rings[s][i], rings[s][j], rings[s + 1][j], rings[s + 1][i]],
                op_id,
                Some("loft"),
            );
        }
    }
    m.set_surface_from(0, Surface::BSpline(bs));
    let bot_rev: smallvec::SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    let top_f: smallvec::SmallVec<[usize; 4]> = rings.last().unwrap().iter().copied().collect();
    m.add_face(top_f, op_id, Some("top"));
    m.ensure_outward_winding();
    Ok(m)
}

/// Watertight 3D-printable helical screw thread shaft aligned with Z (z in [0, pitch * turns]).
/// Uses smooth trapezoidal V-thread radial displacement with clean entry/exit runout tapers.
pub fn make_thread(
    r_minor: f64,
    r_major: f64,
    pitch: f64,
    turns: f64,
    segs_per_turn: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if r_minor <= 1e-5 || r_major <= r_minor + 1e-5 {
        return Err("thread requires 0 < r_minor < r_major".into());
    }
    if pitch <= 1e-5 || turns <= 0.25 {
        return Err("thread requires pitch > 0 and turns > 0.25".into());
    }
    let segs = segs_per_turn.clamp(12, 96);
    let height = pitch * turns;
    let rings_per_pitch = 8usize;
    let n_rings = ((turns * rings_per_pitch as f64).ceil() as usize).clamp(8, 128);
    let depth = r_major - r_minor;

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(n_rings + 1);
    for ir in 0..=n_rings {
        let u = (ir as f64) / (n_rings as f64);
        let z = u * height;
        // Smooth entry/exit thread fade over first & last 0.35 pitch so end caps stay exact circles
        let fade_lo = (z / (0.35 * pitch)).clamp(0.0, 1.0);
        let fade_hi = ((height - z) / (0.35 * pitch)).clamp(0.0, 1.0);
        let fade = fade_lo.min(fade_hi);

        let mut ring = Vec::with_capacity(segs);
        for j in 0..segs {
            let frac = (j as f64) / (segs as f64);
            let a = 2.0 * PI * frac;
            let phase = ((z / pitch) - frac).rem_euclid(1.0);
            // Crisp ISO-style trapezoidal thread profile: root flat -> flank -> crest flat -> flank
            let wave = if phase < 0.12 {
                0.0
            } else if phase < 0.44 {
                (phase - 0.12) / 0.32
            } else if phase < 0.56 {
                1.0
            } else if phase < 0.88 {
                1.0 - (phase - 0.56) / 0.32
            } else {
                0.0
            };
            let r = r_minor + depth * wave * fade;
            let (s, c) = a.sin_cos();
            ring.push(m.add_vert(Vec3::new(r * c, r * s, z)));
        }
        rings.push(ring);
    }

    for ir in 0..n_rings {
        for j in 0..segs {
            let nj = (j + 1) % segs;
            m.add_face(
                smallvec![rings[ir][j], rings[ir][nj], rings[ir + 1][nj], rings[ir + 1][j]],
                op_id,
                Some("thread"),
            );
        }
    }
    let bot_rev: smallvec::SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    let top_f: smallvec::SmallVec<[usize; 4]> = rings.last().unwrap().iter().copied().collect();
    m.add_face(top_f, op_id, Some("top"));
    m.ensure_outward_winding();
    Ok(m)
}

/// Sweep an arbitrary closed 2D cross-section polygon along a 3D polyline using twist-free
/// parallel transport frames (ideal for I-beams, channels, gaskets, rails, handles).
pub fn make_sweep(
    profile_2d: &[(f64, f64)],
    path: &[Vec3],
    closed: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if profile_2d.len() < 3 {
        return Err("sweep requires a 2D profile with at least 3 points".into());
    }
    if path.len() < 2 {
        return Err("sweep requires a 3D path with at least 2 points".into());
    }
    // Ensure CCW profile in 2D
    let mut area2 = 0.0;
    let np = profile_2d.len();
    for i in 0..np {
        let (x0, y0) = profile_2d[i];
        let (x1, y1) = profile_2d[(i + 1) % np];
        area2 += x0 * y1 - x1 * y0;
    }
    let prof: Vec<(f64, f64)> = if area2 < 0.0 {
        profile_2d.iter().rev().copied().collect()
    } else {
        profile_2d.to_vec()
    };

    let n = path.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if closed {
            path[(i + 1) % n] - path[(i + n - 1) % n]
        } else if i == 0 {
            path[1] - path[0]
        } else if i == n - 1 {
            path[n - 1] - path[n - 2]
        } else {
            path[i + 1] - path[i - 1]
        };
        let tn = t.normalized();
        if tn.len_sq() < 1e-12 {
            return Err("sweep path contains duplicate adjacent points".into());
        }
        tangents.push(tn);
    }

    let mut normal = if tangents[0].z.abs() < 0.9 {
        tangents[0].cross(Vec3::Z).normalized()
    } else {
        tangents[0].cross(Vec3::X).normalized()
    };
    let mut binormal = tangents[0].cross(normal).normalized();

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(n);
    for i in 0..n {
        if i > 0 {
            let t_prev = tangents[i - 1];
            let t_curr = tangents[i];
            let axis = t_prev.cross(t_curr);
            let sin_a = axis.len();
            if sin_a > 1e-9 {
                let ax = axis / sin_a;
                let cos_a = t_prev.dot(t_curr).clamp(-1.0, 1.0);
                let ang = sin_a.atan2(cos_a);
                normal = rodrigues(normal, ax, ang).normalized();
                binormal = t_curr.cross(normal).normalized();
            }
        }
        let mut ring = Vec::with_capacity(np);
        for &(px, py) in &prof {
            let p = path[i] + normal * px + binormal * py;
            ring.push(m.add_vert(p));
        }
        rings.push(ring);
    }

    let seg_count = if closed { n } else { n - 1 };
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        for j in 0..np {
            let nj = (j + 1) % np;
            m.add_face(
                smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]],
                op_id,
                Some("sweep"),
            );
        }
    }
    if !closed {
        let start_cap: smallvec::SmallVec<[usize; 4]> = rings[0].iter().copied().collect();
        m.add_face(start_cap, op_id, Some("cap_start"));
        let end_cap: smallvec::SmallVec<[usize; 4]> = rings[n - 1].iter().rev().copied().collect();
        m.add_face(end_cap, op_id, Some("cap_end"));
    }
    m.ensure_outward_winding();
    Ok(m)
}

/// Watertight 3D extruded block-stroke typography centered in XY, resting on z in [0, depth].
/// Supports A-Z, 0-9, '-', '.', '_', ':' and spaces for embossed/debossed CAD labels.
pub fn make_text_3d(text: &str, height: f64, depth: f64, op_id: u32) -> Result<PolyMesh, String> {
    if text.trim().is_empty() {
        return Err("text3d requires non-empty text".into());
    }
    if text.chars().count() > 64 {
        return Err("text3d exceeds maximum of 64 characters".into());
    }
    if height <= 1e-5 || depth <= 1e-5 {
        return Err("text3d height and depth must be positive".into());
    }
    let glyph = |ch: char| -> [u8; 7] {
        match ch.to_ascii_uppercase() {
            'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
            'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
            'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
            'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
            'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
            'G' => [0b01111, 0b10000, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
            'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'I' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111],
            'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
            'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
            'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
            'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
            'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
            'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
            'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
            'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
            'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
            'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
            'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
            'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
            'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
            'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
            'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
            '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
            '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
            '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
            '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
            '4' => [0b10010, 0b10010, 0b10010, 0b11111, 0b00010, 0b00010, 0b00010],
            '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
            '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
            '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
            '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
            '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
            '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
            '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
            '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
            ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
            _ => [0; 7],
        }
    };

    let chars: Vec<char> = text.chars().collect();
    let cell = height / 7.0;
    let pitch_x = cell * 6.0;
    let total_w = (chars.len() as f64) * pitch_x - cell;
    let x_off = -0.5 * total_w;
    let y_off = -0.5 * height;

    // Emit merged horizontal pixel runs as clean, disjoint watertight bars (with tiny 2% gap between rows
    // OR clean manifold voxel boundary mesh so zero non-manifold shared edges ever form!)
    let mut out = PolyMesh::new();
    let gap = cell * 0.04;
    for (ci, &ch) in chars.iter().enumerate() {
        let rows = glyph(ch);
        let gx = x_off + (ci as f64) * pitch_x;
        for (ry, &bits) in rows.iter().enumerate() {
            let mut col = 0usize;
            while col < 5 {
                if (bits >> (4 - col)) & 1 == 0 {
                    col += 1;
                    continue;
                }
                let start = col;
                while col < 5 && ((bits >> (4 - col)) & 1) != 0 {
                    col += 1;
                }
                let run_w = ((col - start) as f64) * cell - gap;
                let bar_h = cell - gap;
                let cx = gx + ((start as f64) + 0.5 * ((col - start) as f64)) * cell;
                let cy = y_off + ((6 - ry) as f64 + 0.5) * cell;
                let mut bar = make_box(run_w, bar_h, depth, op_id);
                bar.translate(Vec3::new(cx, cy, depth * 0.5));
                out.append_mesh(&bar);
            }
        }
    }
    if out.faces.is_empty() {
        return Err("text3d produced no visible glyphs".into());
    }
    out.tag_all_faces("text");
    Ok(out)
}

fn rodrigues(v: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let (s, c) = angle.sin_cos();
    v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c))
}
