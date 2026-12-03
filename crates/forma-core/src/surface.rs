//! Exact (analytic / B-spline) surface identity carried per face alongside the polyhedral mesh.
//!
//! Primitives record the true surface their facets approximate (a 32-segment `cyl` side is a
//! sampled `Cylinder`), rigid/similarity transforms keep it in sync, and booleans propagate it to
//! split triangles. Exporters that understand exact geometry (STEP) use it; everything else keeps
//! working on the facets. Consumers must validate that a face's vertices still lie on its surface
//! (ops like deform/bevel can move them) and fall back to facets otherwise.

use crate::math::Vec3;
use serde::{Deserialize, Serialize};

/// Minimum facet count around a circle for a primitive to claim an exact curved surface.
/// Lower counts (e.g. `cyl(segs=6)` hex prisms) are intentional polygons and stay faceted.
pub const MIN_ANALYTIC_SEGS: usize = 16;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BSplineSurf {
    pub deg_u: usize,
    pub deg_v: usize,
    pub nu: usize,
    pub nv: usize,
    /// Control points, index `i * nv + j` (i along u, j along v).
    pub ctrl: Vec<Vec3>,
    /// Full (non-compressed) knot vectors: len nu+deg_u+1 and nv+deg_v+1.
    pub knots_u: Vec<f64>,
    pub knots_v: Vec<f64>,
    /// First and last u-rows coincide (closed in u).
    pub closed_u: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Surface {
    Cylinder {
        origin: Vec3,
        axis: Vec3,
        radius: f64,
    },
    /// Radius along the axis: `radius + t * tan_a` where t is the signed axial offset from `origin`.
    Cone {
        origin: Vec3,
        axis: Vec3,
        radius: f64,
        tan_a: f64,
    },
    Sphere {
        center: Vec3,
        radius: f64,
    },
    Torus {
        center: Vec3,
        axis: Vec3,
        major: f64,
        minor: f64,
    },
    BSpline(BSplineSurf),
}

/// 3x3 linear part + translation.
#[derive(Debug, Clone, Copy)]
pub struct Affine {
    pub m: [[f64; 3]; 3],
    pub t: Vec3,
}

impl Affine {
    pub fn translation(t: Vec3) -> Self {
        Self {
            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            t,
        }
    }
    pub fn scale(s: Vec3) -> Self {
        Self {
            m: [[s.x, 0.0, 0.0], [0.0, s.y, 0.0], [0.0, 0.0, s.z]],
            t: Vec3::ZERO,
        }
    }
    /// Same convention as `Vec3::rotate_euler_xyz_deg` (columns = images of the basis vectors).
    pub fn rotation_euler_xyz_deg(rx: f64, ry: f64, rz: f64) -> Self {
        let cx = Vec3::X.rotate_euler_xyz_deg(rx, ry, rz);
        let cy = Vec3::Y.rotate_euler_xyz_deg(rx, ry, rz);
        let cz = Vec3::Z.rotate_euler_xyz_deg(rx, ry, rz);
        Self {
            m: [[cx.x, cy.x, cz.x], [cx.y, cy.y, cz.y], [cx.z, cy.z, cz.z]],
            t: Vec3::ZERO,
        }
    }
    #[inline]
    pub fn dir(&self, d: Vec3) -> Vec3 {
        let m = &self.m;
        Vec3::new(
            m[0][0] * d.x + m[0][1] * d.y + m[0][2] * d.z,
            m[1][0] * d.x + m[1][1] * d.y + m[1][2] * d.z,
            m[2][0] * d.x + m[2][1] * d.y + m[2][2] * d.z,
        )
    }
    #[inline]
    pub fn point(&self, p: Vec3) -> Vec3 {
        self.dir(p) + self.t
    }
    /// Uniform scale factor if the linear part is a similarity (rotation/reflection * s).
    fn similarity_scale(&self) -> Option<f64> {
        let c = [self.dir(Vec3::X), self.dir(Vec3::Y), self.dir(Vec3::Z)];
        let s2 = c[0].len_sq();
        if s2 < 1e-24 {
            return None;
        }
        let tol = 1e-9 * s2;
        if (c[1].len_sq() - s2).abs() > tol || (c[2].len_sq() - s2).abs() > tol {
            return None;
        }
        if c[0].dot(c[1]).abs() > tol || c[0].dot(c[2]).abs() > tol || c[1].dot(c[2]).abs() > tol {
            return None;
        }
        Some(s2.sqrt())
    }
}

/// Any unit vector perpendicular to `a`.
pub fn perp(a: Vec3) -> Vec3 {
    let h = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    a.cross(h).normalized()
}

// ---------------------------------------------------------------------------------------------
// B-spline basis (The NURBS Book, A2.1 / A2.2)
// ---------------------------------------------------------------------------------------------

pub fn find_span(knots: &[f64], deg: usize, n_ctrl: usize, t: f64) -> usize {
    let n = n_ctrl - 1;
    if t >= knots[n + 1] {
        return n;
    }
    if t <= knots[deg] {
        return deg;
    }
    let (mut lo, mut hi) = (deg, n + 1);
    let mut mid = (lo + hi) / 2;
    while t < knots[mid] || t >= knots[mid + 1] {
        if t < knots[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
        mid = (lo + hi) / 2;
    }
    mid
}

pub fn basis_funs(knots: &[f64], deg: usize, span: usize, t: f64) -> Vec<f64> {
    let mut n = vec![0.0; deg + 1];
    let mut left = vec![0.0; deg + 1];
    let mut right = vec![0.0; deg + 1];
    n[0] = 1.0;
    for j in 1..=deg {
        left[j] = t - knots[span + 1 - j];
        right[j] = knots[span + j] - t;
        let mut saved = 0.0;
        for r in 0..j {
            let den = right[r + 1] + left[j - r];
            let tmp = if den.abs() > 1e-300 { n[r] / den } else { 0.0 };
            n[r] = saved + right[r + 1] * tmp;
            saved = left[j - r] * tmp;
        }
        n[j] = saved;
    }
    n
}

impl BSplineSurf {
    pub fn domain_u(&self) -> (f64, f64) {
        (self.knots_u[self.deg_u], self.knots_u[self.nu])
    }
    pub fn domain_v(&self) -> (f64, f64) {
        (self.knots_v[self.deg_v], self.knots_v[self.nv])
    }

    pub fn eval(&self, u: f64, v: f64) -> Vec3 {
        let su = find_span(&self.knots_u, self.deg_u, self.nu, u);
        let sv = find_span(&self.knots_v, self.deg_v, self.nv, v);
        let bu = basis_funs(&self.knots_u, self.deg_u, su, u);
        let bv = basis_funs(&self.knots_v, self.deg_v, sv, v);
        let mut p = Vec3::ZERO;
        for (a, &nu_) in bu.iter().enumerate() {
            let i = su - self.deg_u + a;
            for (b, &nv_) in bv.iter().enumerate() {
                let j = sv - self.deg_v + b;
                p += self.ctrl[i * self.nv + j] * (nu_ * nv_);
            }
        }
        p
    }

    fn partials(&self, u: f64, v: f64) -> (Vec3, Vec3) {
        let (u0, u1) = self.domain_u();
        let (v0, v1) = self.domain_v();
        let hu = (u1 - u0) * 1e-5;
        let hv = (v1 - v0) * 1e-5;
        let (ua, ub) = ((u - hu).max(u0), (u + hu).min(u1));
        let (va, vb) = ((v - hv).max(v0), (v + hv).min(v1));
        let su = (self.eval(ub, v) - self.eval(ua, v)) / (ub - ua).max(1e-300);
        let sv = (self.eval(u, vb) - self.eval(u, va)) / (vb - va).max(1e-300);
        (su, sv)
    }

    /// Closest-point inversion: coarse grid seed + damped Gauss-Newton.
    pub fn invert(&self, p: Vec3) -> (f64, f64) {
        let (u0, u1) = self.domain_u();
        let (v0, v1) = self.domain_v();
        let gu = (self.nu * 3).clamp(8, 96);
        let gv = (self.nv * 3).clamp(8, 96);
        let mut best = (u0, v0, f64::INFINITY);
        for a in 0..=gu {
            let u = u0 + (u1 - u0) * a as f64 / gu as f64;
            for b in 0..=gv {
                let v = v0 + (v1 - v0) * b as f64 / gv as f64;
                let d = (self.eval(u, v) - p).len_sq();
                if d < best.2 {
                    best = (u, v, d);
                }
            }
        }
        let (mut u, mut v) = (best.0, best.1);
        for _ in 0..24 {
            let s = self.eval(u, v);
            let r = s - p;
            let (su, sv) = self.partials(u, v);
            // normal equations of the 2x2 least-squares step
            let a11 = su.dot(su);
            let a12 = su.dot(sv);
            let a22 = sv.dot(sv);
            let b1 = -r.dot(su);
            let b2 = -r.dot(sv);
            let det = a11 * a22 - a12 * a12;
            if det.abs() < 1e-300 {
                break;
            }
            let du = (b1 * a22 - b2 * a12) / det;
            let dv = (a11 * b2 - a12 * b1) / det;
            let nu_ = (u + du).clamp(u0, u1);
            let nv_ = (v + dv).clamp(v0, v1);
            if (nu_ - u).abs() < 1e-14 && (nv_ - v).abs() < 1e-14 {
                break;
            }
            u = nu_;
            v = nv_;
        }
        (u, v)
    }
}

impl Surface {
    /// Closest point on the surface.
    pub fn project(&self, p: Vec3) -> Vec3 {
        match self {
            Surface::Cylinder {
                origin,
                axis,
                radius,
            } => {
                let q = p - *origin;
                let t = q.dot(*axis);
                let radial = q - *axis * t;
                let dir = if radial.len_sq() > 1e-30 {
                    radial.normalized()
                } else {
                    perp(*axis)
                };
                *origin + *axis * t + dir * *radius
            }
            Surface::Cone {
                origin,
                axis,
                radius,
                tan_a,
            } => {
                let q = p - *origin;
                let t = q.dot(*axis);
                let radial = q - *axis * t;
                let rho = radial.len();
                let dir = if rho > 1e-30 {
                    radial / rho
                } else {
                    perp(*axis)
                };
                // cone generator line in the (t, rho) half-plane: rho = radius + t * tan_a
                // direction (1, tan_a) normalised; project (t, rho) onto it
                let g = (1.0 + tan_a * tan_a).sqrt();
                let (gt, gr) = (1.0 / g, tan_a / g);
                let s = t * gt + (rho - radius) * gr;
                let (tt, rr) = (s * gt, radius + s * gr);
                *origin + *axis * tt + dir * rr
            }
            Surface::Sphere { center, radius } => {
                let d = p - *center;
                let dir = if d.len_sq() > 1e-30 {
                    d.normalized()
                } else {
                    Vec3::Z
                };
                *center + dir * *radius
            }
            Surface::Torus {
                center,
                axis,
                major,
                minor,
            } => {
                let q = p - *center;
                let t = q.dot(*axis);
                let radial = q - *axis * t;
                let dir = if radial.len_sq() > 1e-30 {
                    radial.normalized()
                } else {
                    perp(*axis)
                };
                let ring = *center + dir * *major;
                let d = p - ring;
                let dn = if d.len_sq() > 1e-30 {
                    d.normalized()
                } else {
                    dir
                };
                ring + dn * *minor
            }
            Surface::BSpline(b) => {
                let (u, v) = b.invert(p);
                b.eval(u, v)
            }
        }
    }

    pub fn distance(&self, p: Vec3) -> f64 {
        (self.project(p) - p).len()
    }

    /// Outward surface normal per the STEP convention for each surface type.
    pub fn normal_at(&self, p: Vec3) -> Vec3 {
        match self {
            Surface::Cylinder { origin, axis, .. } => {
                let q = p - *origin;
                (q - *axis * q.dot(*axis)).normalized()
            }
            Surface::Cone {
                origin,
                axis,
                tan_a,
                ..
            } => {
                let q = p - *origin;
                let radial = (q - *axis * q.dot(*axis)).normalized();
                (radial - *axis * *tan_a).normalized()
            }
            Surface::Sphere { center, .. } => (p - *center).normalized(),
            Surface::Torus {
                center,
                axis,
                major,
                ..
            } => {
                let q = p - *center;
                let radial = (q - *axis * q.dot(*axis)).normalized();
                (p - (*center + radial * *major)).normalized()
            }
            Surface::BSpline(b) => {
                let (u, v) = b.invert(p);
                let (su, sv) = b.partials(u, v);
                su.cross(sv).normalized()
            }
        }
    }

    /// Length scale used to derive validation tolerances.
    pub fn feature_size(&self, near: Vec3) -> f64 {
        match self {
            Surface::Cylinder { radius, .. } | Surface::Sphere { radius, .. } => *radius,
            Surface::Cone {
                origin,
                axis,
                radius,
                tan_a,
            } => {
                let t = (near - *origin).dot(*axis);
                (radius + t * tan_a)
                    .abs()
                    .max(radius.abs() * 0.25)
                    .max(1e-9)
            }
            Surface::Torus { minor, .. } => *minor,
            Surface::BSpline(b) => {
                let mut lo = Vec3::splat(f64::INFINITY);
                let mut hi = Vec3::splat(f64::NEG_INFINITY);
                for &c in &b.ctrl {
                    lo = lo.min(c);
                    hi = hi.max(c);
                }
                (hi - lo).len() * 0.05
            }
        }
    }

    /// Image under an affine map, or `None` if the map destroys the surface type (e.g. a
    /// non-uniform scale turning a cylinder into an elliptic one).
    pub fn transformed(&self, a: &Affine) -> Option<Surface> {
        if let Surface::BSpline(b) = self {
            let mut nb = b.clone();
            for c in &mut nb.ctrl {
                *c = a.point(*c);
            }
            return Some(Surface::BSpline(nb));
        }
        if let Some(s) = a.similarity_scale() {
            return Some(match self {
                Surface::Cylinder {
                    origin,
                    axis,
                    radius,
                } => Surface::Cylinder {
                    origin: a.point(*origin),
                    axis: a.dir(*axis).normalized(),
                    radius: radius * s,
                },
                Surface::Cone {
                    origin,
                    axis,
                    radius,
                    tan_a,
                } => Surface::Cone {
                    origin: a.point(*origin),
                    axis: a.dir(*axis).normalized(),
                    radius: radius * s,
                    tan_a: *tan_a,
                },
                Surface::Sphere { center, radius } => Surface::Sphere {
                    center: a.point(*center),
                    radius: radius * s,
                },
                Surface::Torus {
                    center,
                    axis,
                    major,
                    minor,
                } => Surface::Torus {
                    center: a.point(*center),
                    axis: a.dir(*axis).normalized(),
                    major: major * s,
                    minor: minor * s,
                },
                Surface::BSpline(_) => unreachable!(),
            });
        }
        // Non-uniform scale: cylinders/cones survive when the cross-section scales uniformly.
        let (origin, axis) = match self {
            Surface::Cylinder { origin, axis, .. } | Surface::Cone { origin, axis, .. } => {
                (*origin, *axis)
            }
            _ => return None,
        };
        let e1 = perp(axis);
        let e2 = axis.cross(e1);
        let (ma, m1, m2) = (a.dir(axis), a.dir(e1), a.dir(e2));
        let sp = m1.len();
        let tol = 1e-9 * (1.0 + sp * sp);
        if (m2.len() - sp).abs() > 1e-9 * (1.0 + sp)
            || m1.dot(m2).abs() > tol
            || m1.dot(ma).abs() > tol
            || m2.dot(ma).abs() > tol
        {
            return None;
        }
        let sa = ma.len();
        Some(match self {
            Surface::Cylinder { radius, .. } => Surface::Cylinder {
                origin: a.point(origin),
                axis: ma / sa,
                radius: radius * sp,
            },
            Surface::Cone { radius, tan_a, .. } => Surface::Cone {
                origin: a.point(origin),
                axis: ma / sa,
                radius: radius * sp,
                tan_a: tan_a * sp / sa,
            },
            _ => unreachable!(),
        })
    }

    /// Geometric equality (same infinite surface), independent of parametrisation.
    pub fn same_as(&self, o: &Surface, tol: f64) -> bool {
        let same_line = |p0: Vec3, a0: Vec3, p1: Vec3, a1: Vec3| -> bool {
            if a0.cross(a1).len() > 1e-7 {
                return false;
            }
            let d = p1 - p0;
            (d - a0 * d.dot(a0)).len() <= tol
        };
        match (self, o) {
            (
                Surface::Cylinder {
                    origin: o0,
                    axis: a0,
                    radius: r0,
                },
                Surface::Cylinder {
                    origin: o1,
                    axis: a1,
                    radius: r1,
                },
            ) => (r0 - r1).abs() <= tol && same_line(*o0, *a0, *o1, *a1),
            (
                Surface::Cone {
                    origin: o0,
                    axis: a0,
                    radius: r0,
                    tan_a: t0,
                },
                Surface::Cone {
                    origin: o1,
                    axis: a1,
                    radius: r1,
                    tan_a: t1,
                },
            ) => {
                if !same_line(*o0, *a0, *o1, *a1) {
                    return false;
                }
                // compare radius functions along a common axis direction
                let s = if a0.dot(*a1) >= 0.0 { 1.0 } else { -1.0 };
                let dt = (*o1 - *o0).dot(*a0);
                // r1(t') with t' measured along a1 from o1 == r0(t) with t = dt + s*t'
                ((t0 * s) - t1).abs() <= 1e-7 * (1.0 + t0.abs()) && (r0 + t0 * dt - r1).abs() <= tol
            }
            (
                Surface::Sphere {
                    center: c0,
                    radius: r0,
                },
                Surface::Sphere {
                    center: c1,
                    radius: r1,
                },
            ) => (r0 - r1).abs() <= tol && (*c0 - *c1).len() <= tol,
            (
                Surface::Torus {
                    center: c0,
                    axis: a0,
                    major: m0,
                    minor: n0,
                },
                Surface::Torus {
                    center: c1,
                    axis: a1,
                    major: m1,
                    minor: n1,
                },
            ) => {
                (*c0 - *c1).len() <= tol
                    && a0.cross(*a1).len() <= 1e-7
                    && (m0 - m1).abs() <= tol
                    && (n0 - n1).abs() <= tol
            }
            (Surface::BSpline(b0), Surface::BSpline(b1)) => b0 == b1,
            _ => false,
        }
    }

    /// Axis frame (origin, axis) for periodic surfaces, used to split full rings into halves.
    pub fn axis_frame(&self) -> Option<(Vec3, Vec3)> {
        match self {
            Surface::Cylinder { origin, axis, .. } | Surface::Cone { origin, axis, .. } => {
                Some((*origin, *axis))
            }
            Surface::Sphere { center, .. } => Some((*center, Vec3::Z)),
            Surface::Torus { center, axis, .. } => Some((*center, *axis)),
            Surface::BSpline(_) => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Interpolation helpers (global interpolation, The NURBS Book A9.1)
// ---------------------------------------------------------------------------------------------

/// Solve a dense linear system A x = b (A row-major n x n) with partial pivoting; b has `k` columns.
pub fn solve_dense(mut a: Vec<f64>, mut b: Vec<Vec3>, n: usize) -> Option<Vec<Vec3>> {
    for col in 0..n {
        let mut piv = col;
        for r in col + 1..n {
            if a[r * n + col].abs() > a[piv * n + col].abs() {
                piv = r;
            }
        }
        if a[piv * n + col].abs() < 1e-14 {
            return None;
        }
        if piv != col {
            for c in 0..n {
                a.swap(col * n + c, piv * n + c);
            }
            b.swap(col, piv);
        }
        let d = a[col * n + col];
        for r in col + 1..n {
            let f = a[r * n + col] / d;
            if f == 0.0 {
                continue;
            }
            for c in col..n {
                a[r * n + c] -= f * a[col * n + c];
            }
            let bc = b[col];
            b[r] = b[r] - bc * f;
        }
    }
    let mut x = vec![Vec3::ZERO; n];
    for r in (0..n).rev() {
        let mut acc = b[r];
        for c in r + 1..n {
            acc = acc - x[c] * a[r * n + c];
        }
        x[r] = acc / a[r * n + r];
    }
    Some(x)
}

/// Parameters and knots for interpolating `pts` with a clamped B-spline of degree `deg`.
/// Returns (params, full knot vector).
pub fn interp_params_knots(pts: &[Vec3], deg: usize) -> (Vec<f64>, Vec<f64>) {
    let n = pts.len();
    let mut d = vec![0.0; n];
    let mut total = 0.0;
    for i in 1..n {
        total += (pts[i] - pts[i - 1]).len().sqrt(); // centripetal
        d[i] = total;
    }
    let params: Vec<f64> = if total > 1e-300 {
        d.iter().map(|x| x / total).collect()
    } else {
        (0..n).map(|i| i as f64 / (n - 1).max(1) as f64).collect()
    };
    let mut knots = vec![0.0; n + deg + 1];
    for k in knots.iter_mut().skip(n) {
        *k = 1.0;
    }
    for j in 1..n.saturating_sub(deg) {
        let s: f64 = params[j..j + deg].iter().sum();
        knots[j + deg] = s / deg as f64;
    }
    (params, knots)
}

/// Clamped global interpolation of `pts` (degree reduced if too few points).
/// Returns (degree, control points, full knots).
pub fn interpolate_curve(pts: &[Vec3], deg: usize) -> Option<(usize, Vec<Vec3>, Vec<f64>)> {
    let n = pts.len();
    if n < 2 {
        return None;
    }
    let deg = deg.min(n - 1).max(1);
    let (params, knots) = interp_params_knots(pts, deg);
    if deg == 1 {
        return Some((1, pts.to_vec(), knots));
    }
    let mut a = vec![0.0; n * n];
    for (r, &t) in params.iter().enumerate() {
        let span = find_span(&knots, deg, n, t);
        let b = basis_funs(&knots, deg, span, t);
        for (k, &v) in b.iter().enumerate() {
            a[r * n + span - deg + k] = v;
        }
    }
    let ctrl = solve_dense(a, pts.to_vec(), n)?;
    Some((deg, ctrl, knots))
}

/// Compress a full knot vector into (distinct knots, multiplicities) for STEP.
pub fn compress_knots(full: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let mut ks: Vec<f64> = Vec::new();
    let mut ms: Vec<usize> = Vec::new();
    for &k in full {
        if let Some(&last) = ks.last() {
            if (k - last).abs() < 1e-12 {
                *ms.last_mut().unwrap() += 1;
                continue;
            }
        }
        ks.push(k);
        ms.push(1);
    }
    (ks, ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cylinder_projection_and_transform() {
        let c = Surface::Cylinder {
            origin: Vec3::ZERO,
            axis: Vec3::Z,
            radius: 2.0,
        };
        let p = c.project(Vec3::new(3.0, 0.0, 5.0));
        assert!((p - Vec3::new(2.0, 0.0, 5.0)).len() < 1e-12);
        let r = Affine::rotation_euler_xyz_deg(90.0, 0.0, 0.0);
        let c2 = c.transformed(&r).unwrap();
        let q = Vec3::new(2.0, 0.0, 0.0).rotate_euler_xyz_deg(90.0, 0.0, 0.0);
        assert!(c2.distance(q) < 1e-12);
        // non-uniform scale across the section destroys a cylinder
        assert!(c
            .transformed(&Affine::scale(Vec3::new(2.0, 1.0, 1.0)))
            .is_none());
        // ...but scaling along the axis keeps it
        assert!(c
            .transformed(&Affine::scale(Vec3::new(2.0, 2.0, 5.0)))
            .is_some());
    }

    #[test]
    fn cone_projection() {
        // r = 1 at z=0, r = 0 at z=1
        let c = Surface::Cone {
            origin: Vec3::ZERO,
            axis: Vec3::Z,
            radius: 1.0,
            tan_a: -1.0,
        };
        assert!(c.distance(Vec3::new(0.5, 0.0, 0.5)) < 1e-12);
        assert!((c.distance(Vec3::new(1.0, 0.0, 1.0)) - (0.5f64).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn curve_interpolation_passes_through_points() {
        let pts: Vec<Vec3> = (0..9)
            .map(|i| {
                let a = i as f64 * 0.3;
                Vec3::new(a.cos(), a.sin(), 0.1 * i as f64)
            })
            .collect();
        let (deg, ctrl, knots) = interpolate_curve(&pts, 3).unwrap();
        let (params, _) = interp_params_knots(&pts, deg);
        for (i, &t) in params.iter().enumerate() {
            let span = find_span(&knots, deg, ctrl.len(), t);
            let b = basis_funs(&knots, deg, span, t);
            let mut p = Vec3::ZERO;
            for (k, &w) in b.iter().enumerate() {
                p += ctrl[span - deg + k] * w;
            }
            assert!((p - pts[i]).len() < 1e-9, "pt {i}");
        }
    }
}
