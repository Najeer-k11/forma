//! Exact-geometry STEP (ISO 10303-21, AP214) B-rep writer.
//!
//! Turns a watertight polyhedral mesh whose faces carry exact surface identity
//! (`Face::surf`) into a proper CAD solid:
//!
//! 1. every face is validated against its claimed surface (anything a non-rigid op moved off its
//!    surface silently falls back to planar facets, so the file never lies about geometry);
//! 2. vertices are snapped onto all surfaces/planes that meet there (boolean intersection points
//!    sit on facets, not on the true surfaces);
//! 3. adjacent facets sharing a surface (or coplanar planar facets) merge into one CAD face;
//!    periodic surfaces are split into half-sectors so no face wraps around its axis;
//! 4. region boundaries become edges fitted as LINE, CIRCLE or interpolating cubic
//!    B_SPLINE_CURVE_WITH_KNOTS;
//! 5. faces are emitted as PLANE / CYLINDRICAL / CONICAL / SPHERICAL / TOROIDAL /
//!    B_SPLINE_SURFACE_WITH_KNOTS advanced faces, one MANIFOLD_SOLID_BREP per shell.
//!
//! Any topological inconsistency returns `Err`, and the caller falls back to the faceted writer.

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::surface::{compress_knots, interpolate_curve, perp, Surface};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;

#[derive(Debug, Default, Clone)]
pub struct StepReport {
    pub faces: BTreeMap<&'static str, usize>,
    pub edges: BTreeMap<&'static str, usize>,
    pub solids: usize,
    /// Input facets whose claimed exact surface failed validation (exported as planes).
    pub demoted_facets: usize,
}

impl StepReport {
    pub fn summary(&self) -> String {
        let f: Vec<String> = self.faces.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let e: Vec<String> = self.edges.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let mut s = format!(
            "step: exact B-rep solids={} faces[{}] edges[{}]",
            self.solids,
            f.join(" "),
            e.join(" ")
        );
        if self.demoted_facets > 0 {
            s.push_str(&format!(
                " (demoted {} off-surface facets to planes)",
                self.demoted_facets
            ));
        }
        s
    }
}

#[derive(Clone)]
enum Geom {
    Plane { n: Vec3, d: f64 },
    Exact(usize), // index into `surfs`
}

struct Region {
    faces: Vec<usize>,
    geom: Geom,
}

struct Chain {
    verts: Vec<usize>,
    closed: bool,
    regions: (usize, usize),
}

enum Curve {
    Line,
    Circle {
        center: Vec3,
        normal: Vec3,
        radius: f64,
    },
    BSpline {
        deg: usize,
        ctrl: Vec<Vec3>,
        knots: Vec<f64>,
    },
}

struct Dsu(Vec<usize>);
impl Dsu {
    fn new(n: usize) -> Self {
        Self((0..n).collect())
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[rb] = ra;
        }
    }
}

fn newell(pts: &[Vec3]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for i in 0..pts.len() {
        let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    n
}

fn centroid(pts: &[Vec3]) -> Vec3 {
    let mut c = Vec3::ZERO;
    for &p in pts {
        c += p;
    }
    c / pts.len().max(1) as f64
}

/// Sector id splitting periodic surfaces into non-wrapping halves (quarters for tori).
fn sector(s: &Surface, p: Vec3) -> u8 {
    if let Surface::BSpline(b) = s {
        if !b.closed_u {
            return 0;
        }
        let (u0, u1) = b.domain_u();
        let (u, _) = b.invert(p);
        return u8::from(u >= 0.5 * (u0 + u1));
    }
    let Some((o, a)) = s.axis_frame() else {
        return 0;
    };
    let e1 = perp(a);
    let e2 = a.cross(e1);
    let q = p - o;
    let th = q.dot(e2).atan2(q.dot(e1));
    let mut sec = u8::from(th >= 0.0);
    if let Surface::Torus { major, .. } = s {
        let rho = (q - a * q.dot(a)).len();
        let ph = q.dot(a).atan2(rho - major);
        sec += 2 * u8::from(ph >= 0.0);
    }
    sec
}

fn fmt_f(v: f64) -> String {
    let v = if v.abs() < 1e-15 { 0.0 } else { v };
    // STEP reals need a decimal point in the mantissa: 1.0000000000E0 is fine
    format!("{v:.10E}")
}

struct Writer {
    s: String,
    next: usize,
}

impl Writer {
    fn add(&mut self, body: String) -> usize {
        let id = self.next;
        self.next += 1;
        let _ = writeln!(self.s, "#{id}={body};");
        id
    }
    fn point(&mut self, p: Vec3) -> usize {
        self.add(format!(
            "CARTESIAN_POINT('',({},{},{}))",
            fmt_f(p.x),
            fmt_f(p.y),
            fmt_f(p.z)
        ))
    }
    fn dir(&mut self, d: Vec3) -> usize {
        let d = d.normalized();
        self.add(format!(
            "DIRECTION('',({},{},{}))",
            fmt_f(d.x),
            fmt_f(d.y),
            fmt_f(d.z)
        ))
    }
    fn placement(&mut self, o: Vec3, axis: Vec3, refd: Vec3) -> usize {
        let p = self.point(o);
        let a = self.dir(axis);
        // make ref exactly perpendicular to axis
        let an = axis.normalized();
        let mut r = refd - an * refd.dot(an);
        if r.len_sq() < 1e-20 {
            r = perp(an);
        }
        let r = self.dir(r);
        self.add(format!("AXIS2_PLACEMENT_3D('',#{p},#{a},#{r})"))
    }
}

fn id_list(ids: &[usize]) -> String {
    ids.iter()
        .map(|i| format!("#{i}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn usize_list(v: &[usize]) -> String {
    v.iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn real_list(v: &[f64]) -> String {
    v.iter().map(|x| fmt_f(*x)).collect::<Vec<_>>().join(",")
}

/// Build the exact B-rep STEP file. Returns bytes and a short report.
pub fn write_step_brep(mesh: &PolyMesh, name: &str) -> Result<(Vec<u8>, StepReport), String> {
    if mesh.faces.is_empty() {
        return Err("empty mesh".into());
    }
    let bb = mesh.aabb();
    let scale = bb.size().len().max(1e-9);
    let eps_len = scale * 1e-9;
    let mut report = StepReport::default();

    // ---------------------------------------------------------------------------------------
    // 1. Facets: validate exact surfaces, split non-planar polygon facets into triangles
    // ---------------------------------------------------------------------------------------
    let mut surfs: Vec<Arc<Surface>> = Vec::new();
    let mut surf_cache: HashMap<*const Surface, usize> = HashMap::new();
    let mut faces: Vec<Vec<usize>> = Vec::with_capacity(mesh.faces.len());
    let mut fgeom: Vec<Option<usize>> = Vec::with_capacity(mesh.faces.len()); // exact surface idx

    for (fi, f) in mesh.faces.iter().enumerate() {
        let vs: Vec<usize> = f.verts.iter().copied().collect();
        if vs.len() < 3 {
            continue;
        }
        let pts: Vec<Vec3> = vs.iter().map(|&v| mesh.verts[v]).collect();
        let mut exact = None;
        if let Some(s) = &f.surf {
            let c = centroid(&pts);
            let tol = 0.03 * s.feature_size(c) + 10.0 * eps_len;
            if pts.iter().all(|&p| s.distance(p) <= tol) {
                let key = Arc::as_ptr(s);
                let idx = if let Some(&i) = surf_cache.get(&key) {
                    i
                } else {
                    let i = surfs
                        .iter()
                        .position(|e| e.same_as(s, scale * 1e-7))
                        .unwrap_or_else(|| {
                            surfs.push(s.clone());
                            surfs.len() - 1
                        });
                    surf_cache.insert(key, i);
                    i
                };
                exact = Some(idx);
            } else {
                report.demoted_facets += 1;
            }
        }
        if exact.is_none() && vs.len() > 3 {
            // planar check; otherwise fan-triangulate with the mesh's own triangulation
            let n = newell(&pts);
            let nl = n.len();
            let planar = nl > 1e-30 && {
                let nn = n / nl;
                let d = nn.dot(centroid(&pts));
                pts.iter().all(|p| (nn.dot(*p) - d).abs() <= scale * 1e-7)
            };
            if !planar {
                for [a, b, c] in mesh.triangulate_face(fi) {
                    faces.push(vec![a, b, c]);
                    fgeom.push(None);
                }
                continue;
            }
        }
        faces.push(vs);
        fgeom.push(exact);
    }
    let nf = faces.len();

    // ---------------------------------------------------------------------------------------
    // 2. Edge adjacency (must be a closed 2-manifold)
    // ---------------------------------------------------------------------------------------
    let mut edge_faces: HashMap<(usize, usize), Vec<(usize, bool)>> =
        HashMap::with_capacity(nf * 3);
    for (fi, vs) in faces.iter().enumerate() {
        for i in 0..vs.len() {
            let (a, b) = (vs[i], vs[(i + 1) % vs.len()]);
            if a == b {
                return Err("degenerate facet edge".into());
            }
            let key = if a < b { (a, b) } else { (b, a) };
            edge_faces.entry(key).or_default().push((fi, a < b));
        }
    }
    for (k, v) in &edge_faces {
        if v.len() != 2 || v[0].1 == v[1].1 {
            return Err(format!("non-manifold or inconsistently wound edge {k:?}"));
        }
    }

    // facet normals / planes
    let fnorm: Vec<Vec3> = faces
        .iter()
        .map(|vs| {
            let pts: Vec<Vec3> = vs.iter().map(|&v| mesh.verts[v]).collect();
            newell(&pts).normalized()
        })
        .collect();
    let fcent: Vec<Vec3> = faces
        .iter()
        .map(|vs| centroid(&vs.iter().map(|&v| mesh.verts[v]).collect::<Vec<_>>()))
        .collect();
    let fsector: Vec<u8> = (0..nf)
        .map(|fi| fgeom[fi].map_or(0, |si| sector(&surfs[si], fcent[fi])))
        .collect();

    // ---------------------------------------------------------------------------------------
    // 3. Regions (CAD faces)
    // ---------------------------------------------------------------------------------------
    let mut dsu = Dsu::new(nf);
    for v in edge_faces.values() {
        let (f, g) = (v[0].0, v[1].0);
        let merge = match (fgeom[f], fgeom[g]) {
            (Some(a), Some(b)) => a == b && fsector[f] == fsector[g],
            (None, None) => {
                fnorm[f].dot(fnorm[g]) > 1.0 - 1e-10
                    && (fnorm[f].dot(fcent[g]) - fnorm[f].dot(fcent[f])).abs() <= scale * 1e-8
            }
            _ => false,
        };
        if merge {
            dsu.union(f, g);
        }
    }
    let mut region_of = vec![usize::MAX; nf];
    let mut regions: Vec<Region> = Vec::new();
    let mut root_to_region: HashMap<usize, usize> = HashMap::new();
    for fi in 0..nf {
        let r = dsu.find(fi);
        let ri = *root_to_region.entry(r).or_insert_with(|| {
            regions.push(Region {
                faces: Vec::new(),
                geom: match fgeom[fi] {
                    Some(si) => Geom::Exact(si),
                    None => Geom::Plane {
                        n: fnorm[fi],
                        d: fnorm[fi].dot(fcent[fi]),
                    },
                },
            });
            regions.len() - 1
        });
        regions[ri].faces.push(fi);
        region_of[fi] = ri;
    }
    // area-weighted plane per planar region
    for reg in &mut regions {
        if let Geom::Plane { .. } = reg.geom {
            let mut n = Vec3::ZERO;
            let mut c = Vec3::ZERO;
            let mut w = 0.0;
            for &fi in &reg.faces {
                let pts: Vec<Vec3> = faces[fi].iter().map(|&v| mesh.verts[v]).collect();
                let nv = newell(&pts);
                let a = nv.len();
                n += nv;
                c += fcent[fi] * a;
                w += a;
            }
            let n = n.normalized();
            let c = if w > 0.0 { c / w } else { fcent[reg.faces[0]] };
            reg.geom = Geom::Plane { n, d: n.dot(c) };
        }
    }

    // ---------------------------------------------------------------------------------------
    // 4. Snap vertices onto every surface/plane meeting there (alternating projections)
    // ---------------------------------------------------------------------------------------
    let mut vregions: Vec<Vec<usize>> = vec![Vec::new(); mesh.verts.len()];
    for (fi, vs) in faces.iter().enumerate() {
        for &v in vs {
            let r = region_of[fi];
            if !vregions[v].contains(&r) {
                vregions[v].push(r);
            }
        }
    }
    let mut pos: Vec<Vec3> = mesh.verts.clone();
    for (v, regs) in vregions.iter().enumerate() {
        if regs.is_empty() {
            continue;
        }
        // distinct constraints
        let mut exact: Vec<usize> = Vec::new();
        let mut planes: Vec<(Vec3, f64)> = Vec::new();
        for &r in regs {
            match &regions[r].geom {
                Geom::Exact(si) => {
                    if !exact.contains(si) {
                        exact.push(*si);
                    }
                }
                Geom::Plane { n, d } => {
                    if !planes
                        .iter()
                        .any(|(pn, pd)| pn.dot(*n) > 1.0 - 1e-12 && (pd - d).abs() < eps_len)
                    {
                        planes.push((*n, *d));
                    }
                }
            }
        }
        if exact.is_empty() && planes.len() <= 1 {
            if let Some(&(n, d)) = planes.first() {
                pos[v] = pos[v] - n * (n.dot(pos[v]) - d);
            }
            continue;
        }
        let mut p = pos[v];
        for _ in 0..60 {
            let prev = p;
            for &si in &exact {
                p = surfs[si].project(p);
            }
            for &(n, d) in &planes {
                p = p - n * (n.dot(p) - d);
            }
            if (p - prev).len() < eps_len {
                break;
            }
        }
        pos[v] = p;
    }

    // ---------------------------------------------------------------------------------------
    // 5. Boundary half-edges, corners, chains
    // ---------------------------------------------------------------------------------------
    // boundary half-edge (a -> b) of region r (direction = facet winding)
    let mut bnd_out: HashMap<(usize, usize), Vec<usize>> = HashMap::new(); // (region, a) -> [b...]
    let mut bnd_edges: HashMap<(usize, usize), (usize, usize)> = HashMap::new(); // undirected -> (region of a<b side, other)
    let mut vert_bnd_deg: HashMap<usize, Vec<(usize, usize)>> = HashMap::new(); // v -> undirected boundary edges
    for (fi, vs) in faces.iter().enumerate() {
        let r = region_of[fi];
        for i in 0..vs.len() {
            let (a, b) = (vs[i], vs[(i + 1) % vs.len()]);
            let key = if a < b { (a, b) } else { (b, a) };
            let other = edge_faces[&key]
                .iter()
                .find(|(g, _)| *g != fi)
                .map(|x| x.0)
                .unwrap();
            let ro = region_of[other];
            if ro == r {
                continue;
            }
            bnd_out.entry((r, a)).or_default().push(b);
            if a < b {
                bnd_edges.insert(key, (r, ro));
                vert_bnd_deg.entry(a).or_default().push(key);
                vert_bnd_deg.entry(b).or_default().push(key);
            }
        }
    }
    let pair = |e: &(usize, usize)| -> (usize, usize) {
        let (x, y) = bnd_edges[e];
        if x < y {
            (x, y)
        } else {
            (y, x)
        }
    };
    let mut corner: HashSet<usize> = HashSet::new();
    for (&v, es) in &vert_bnd_deg {
        if vregions[v].len() >= 3 || es.len() != 2 || pair(&es[0]) != pair(&es[1]) {
            corner.insert(v);
            continue;
        }
        // sharp turn along the boundary => corner (keeps polyline boundaries as straight lines)
        let other = |e: (usize, usize)| if e.0 == v { e.1 } else { e.0 };
        let d0 = (pos[v] - pos[other(es[0])]).normalized();
        let d1 = (pos[other(es[1])] - pos[v]).normalized();
        if d0.dot(d1) < 0.82 {
            corner.insert(v);
        }
    }

    let mut chains: Vec<Chain> = Vec::new();
    let mut edge_chain: HashMap<(usize, usize), usize> = HashMap::new();
    let mut keys: Vec<(usize, usize)> = bnd_edges.keys().copied().collect();
    keys.sort_unstable();
    for &e0 in &keys {
        if edge_chain.contains_key(&e0) {
            continue;
        }
        let rp = pair(&e0);
        let step = |v: usize, from: (usize, usize)| -> Option<(usize, usize)> {
            vert_bnd_deg[&v]
                .iter()
                .copied()
                .find(|e| *e != from && pair(e) == rp)
        };
        // walk backward from e0.0 to a corner (or detect a closed loop)
        let mut start = e0.0;
        let mut start_edge = e0;
        let mut closed = false;
        let mut guard = 0;
        while !corner.contains(&start) {
            let Some(pe) = step(start, start_edge) else {
                break;
            };
            if pe == e0 {
                closed = true;
                break;
            }
            start = if pe.0 == start { pe.1 } else { pe.0 };
            start_edge = pe;
            guard += 1;
            if guard > keys.len() + 2 {
                return Err("chain walk did not terminate".into());
            }
        }
        if closed {
            start = e0.0;
            start_edge = e0;
            corner.insert(start);
        }
        // walk forward from `start` along `start_edge`
        let ci = chains.len();
        let mut verts = vec![start];
        let mut cur = start;
        let mut e = start_edge;
        loop {
            edge_chain.insert(e, ci);
            let nxt = if e.0 == cur { e.1 } else { e.0 };
            verts.push(nxt);
            cur = nxt;
            if corner.contains(&cur) {
                break;
            }
            match step(cur, e) {
                Some(ne) if !edge_chain.contains_key(&ne) => e = ne,
                _ => break,
            }
        }
        let is_closed = verts.len() > 2 && verts[0] == *verts.last().unwrap();
        chains.push(Chain {
            verts,
            closed: is_closed,
            regions: rp,
        });
    }

    // ---------------------------------------------------------------------------------------
    // 6. Loops per region as sequences of (chain, sense)
    // ---------------------------------------------------------------------------------------
    let mut region_loops: Vec<Vec<Vec<(usize, bool)>>> = vec![Vec::new(); regions.len()];
    let mut used: HashSet<(usize, usize)> = HashSet::new();
    let mut starts: Vec<(usize, usize)> = bnd_out.keys().copied().collect();
    starts.sort_unstable();
    for (r, a0) in starts {
        for &b0 in &bnd_out[&(r, a0)].clone() {
            if used.contains(&(a0, b0)) {
                continue;
            }
            let mut hes: Vec<(usize, usize)> = Vec::new();
            let (mut a, mut b) = (a0, b0);
            loop {
                used.insert((a, b));
                hes.push((a, b));
                if b == a0 {
                    break;
                }
                let nexts = bnd_out.get(&(r, b)).ok_or("open boundary loop")?;
                let Some(&c) = nexts.iter().find(|&&c| !used.contains(&(b, c))) else {
                    return Err("boundary loop could not be closed".into());
                };
                a = b;
                b = c;
                if hes.len() > keys.len() + 2 {
                    return Err("boundary loop did not terminate".into());
                }
            }
            // rotate so the loop starts at a chain start/end vertex
            let is_chain_end = |v: usize, ci: usize| -> bool {
                let ch = &chains[ci];
                v == ch.verts[0] || v == *ch.verts.last().unwrap()
            };
            let rot = hes
                .iter()
                .position(|&(x, y)| {
                    let key = if x < y { (x, y) } else { (y, x) };
                    is_chain_end(x, edge_chain[&key])
                })
                .ok_or("loop has no chain endpoint")?;
            hes.rotate_left(rot);
            let mut uses: Vec<(usize, bool)> = Vec::new();
            let mut count: Vec<usize> = Vec::new();
            for &(x, y) in &hes {
                let key = if x < y { (x, y) } else { (y, x) };
                let ci = edge_chain[&key];
                let ch = &chains[ci];
                // chain sense: does the chain traverse x -> y?
                let k = ch
                    .verts
                    .windows(2)
                    .position(|w| (w[0] == x && w[1] == y) || (w[0] == y && w[1] == x))
                    .unwrap();
                let sense = ch.verts[k] == x;
                if let Some(last) = uses.last() {
                    if last.0 == ci && last.1 == sense {
                        *count.last_mut().unwrap() += 1;
                        continue;
                    }
                }
                uses.push((ci, sense));
                count.push(1);
            }
            for (u, &c) in uses.iter().zip(&count) {
                if c != chains[u.0].verts.len() - 1 {
                    return Err("loop uses a partial chain".into());
                }
            }
            region_loops[r].push(uses);
        }
    }

    // ---------------------------------------------------------------------------------------
    // 7. Fit curves
    // ---------------------------------------------------------------------------------------
    let geom_surface = |r: usize| -> Option<&Surface> {
        match regions[r].geom {
            Geom::Exact(si) => Some(&*surfs[si]),
            Geom::Plane { .. } => None,
        }
    };
    let tol_fit = scale * 1e-7;
    let curves: Vec<Curve> = chains
        .iter()
        .map(|ch| {
            let pts: Vec<Vec3> = ch.verts.iter().map(|&v| pos[v]).collect();
            let adj: Vec<&Surface> = [ch.regions.0, ch.regions.1]
                .iter()
                .filter_map(|&r| geom_surface(r))
                .collect();
            fit_curve(&pts, ch.closed, &adj, tol_fit)
        })
        .collect();

    // ---------------------------------------------------------------------------------------
    // 8. Emit STEP
    // ---------------------------------------------------------------------------------------
    let mut w = Writer {
        s: String::with_capacity(faces.len() * 200 + 4096),
        next: 20,
    };
    let mut vp: HashMap<usize, usize> = HashMap::new();
    let mut vertex_point = |w: &mut Writer, v: usize| -> usize {
        if let Some(&id) = vp.get(&v) {
            return id;
        }
        let p = w.point(pos[v]);
        let id = w.add(format!("VERTEX_POINT('',#{p})"));
        vp.insert(v, id);
        id
    };
    let mut edge_ids = Vec::with_capacity(chains.len());
    for (ch, cv) in chains.iter().zip(&curves) {
        let p0 = pos[ch.verts[0]];
        let pn = pos[*ch.verts.last().unwrap()];
        let geom_id = match cv {
            Curve::Line => {
                *report.edges.entry("line").or_default() += 1;
                let d = pn - p0;
                let pid = w.point(p0);
                let did = w.dir(if d.len_sq() > 0.0 { d } else { Vec3::X });
                let vid = w.add(format!("VECTOR('',#{did},{})", fmt_f(d.len().max(eps_len))));
                w.add(format!("LINE('',#{pid},#{vid})"))
            }
            Curve::Circle {
                center,
                normal,
                radius,
            } => {
                *report.edges.entry("circle").or_default() += 1;
                let ax = w.placement(*center, *normal, p0 - *center);
                w.add(format!("CIRCLE('',#{ax},{})", fmt_f(*radius)))
            }
            Curve::BSpline { deg, ctrl, knots } => {
                *report.edges.entry("bspline").or_default() += 1;
                let cps: Vec<usize> = ctrl.iter().map(|&c| w.point(c)).collect();
                let (ks, ms) = compress_knots(knots);
                w.add(format!(
                    "B_SPLINE_CURVE_WITH_KNOTS('',{deg},({}),.UNSPECIFIED.,.F.,.F.,({}),({}),.UNSPECIFIED.)",
                    id_list(&cps),
                    usize_list(&ms),
                    real_list(&ks)
                ))
            }
        };
        let v0 = vertex_point(&mut w, ch.verts[0]);
        let v1 = vertex_point(&mut w, *ch.verts.last().unwrap());
        edge_ids.push(w.add(format!("EDGE_CURVE('',#{v0},#{v1},#{geom_id},.T.)")));
    }

    // surfaces (exact ones are shared between regions)
    let mut surf_ids: HashMap<usize, usize> = HashMap::new();
    let mut face_ids_by_region: Vec<usize> = Vec::with_capacity(regions.len());
    for (ri, reg) in regions.iter().enumerate() {
        let (sid, same_sense, kind) = match &reg.geom {
            Geom::Plane { n, d } => {
                let p = pos[faces[reg.faces[0]][0]];
                let o = p - *n * (n.dot(p) - d);
                let ax = w.placement(o, *n, perp(*n));
                (w.add(format!("PLANE('',#{ax})")), true, "plane")
            }
            Geom::Exact(si) => {
                let s = &surfs[*si];
                let id = if let Some(&id) = surf_ids.get(si) {
                    id
                } else {
                    let id = emit_surface(&mut w, s)?;
                    surf_ids.insert(*si, id);
                    id
                };
                // orientation: compare facet normal with the surface's natural normal
                let fi = reg.faces[0];
                let sn = s.normal_at(fcent[fi]);
                (id, sn.dot(fnorm[fi]) >= 0.0, surface_kind(s))
            }
        };
        *report.faces.entry(kind).or_default() += 1;
        let loops = &region_loops[ri];
        if loops.is_empty() {
            return Err("region without boundary".into());
        }
        // outer loop: largest projected area (planar: positive w.r.t. normal)
        let ref_n = match &reg.geom {
            Geom::Plane { n, .. } => *n,
            Geom::Exact(_) => {
                let mut n = Vec3::ZERO;
                for &fi in &reg.faces {
                    n += fnorm[fi];
                }
                n.normalized()
            }
        };
        let mut best = (0usize, f64::NEG_INFINITY);
        let mut bound_ids = Vec::with_capacity(loops.len());
        let mut loop_ids = Vec::with_capacity(loops.len());
        for (li, lp) in loops.iter().enumerate() {
            let mut poly: Vec<Vec3> = Vec::new();
            let mut oes = Vec::with_capacity(lp.len());
            for &(ci, sense) in lp {
                let ch = &chains[ci];
                if sense {
                    poly.extend(ch.verts[..ch.verts.len() - 1].iter().map(|&v| pos[v]));
                } else {
                    poly.extend(ch.verts[1..].iter().rev().map(|&v| pos[v]));
                }
                oes.push(w.add(format!(
                    "ORIENTED_EDGE('',*,*,#{},{})",
                    edge_ids[ci],
                    if sense { ".T." } else { ".F." }
                )));
            }
            let area = newell(&poly).dot(ref_n);
            if area > best.1 {
                best = (li, area);
            }
            loop_ids.push(w.add(format!("EDGE_LOOP('',({}))", id_list(&oes))));
        }
        for (li, &lid) in loop_ids.iter().enumerate() {
            let kind = if li == best.0 {
                "FACE_OUTER_BOUND"
            } else {
                "FACE_BOUND"
            };
            bound_ids.push(w.add(format!("{kind}('',#{lid},.T.)")));
        }
        face_ids_by_region.push(w.add(format!(
            "ADVANCED_FACE('',({}),#{sid},{})",
            id_list(&bound_ids),
            if same_sense { ".T." } else { ".F." }
        )));
    }

    // shells: connected components of regions
    let mut rdsu = Dsu::new(regions.len());
    for ch in &chains {
        rdsu.union(ch.regions.0, ch.regions.1);
    }
    let mut shells: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (ri, &fid) in face_ids_by_region.iter().enumerate() {
        shells.entry(rdsu.find(ri)).or_default().push(fid);
    }
    let mut solids = Vec::new();
    for (k, fids) in shells.values().enumerate() {
        let sh = w.add(format!("CLOSED_SHELL('',({}))", id_list(fids)));
        solids.push(w.add(format!("MANIFOLD_SOLID_BREP('{name}_{k}',#{sh})")));
    }
    report.solids = solids.len();
    let rep = w.add(format!(
        "ADVANCED_BREP_SHAPE_REPRESENTATION('{name}',({}),#13)",
        id_list(&solids)
    ));
    w.add(format!("SHAPE_DEFINITION_REPRESENTATION(#8,#{rep})"));

    let mut out = String::with_capacity(w.s.len() + 2048);
    out.push_str(&step_header(
        name,
        "Forma exact B-rep solid (analytic + B-spline surfaces)",
    ));
    out.push_str(&w.s);
    out.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    Ok((out.into_bytes(), report))
}

fn surface_kind(s: &Surface) -> &'static str {
    match s {
        Surface::Cylinder { .. } => "cylinder",
        Surface::Cone { .. } => "cone",
        Surface::Sphere { .. } => "sphere",
        Surface::Torus { .. } => "torus",
        Surface::BSpline(_) => "bspline",
    }
}

fn emit_surface(w: &mut Writer, s: &Surface) -> Result<usize, String> {
    Ok(match s {
        Surface::Cylinder {
            origin,
            axis,
            radius,
        } => {
            let ax = w.placement(*origin, *axis, perp(*axis));
            w.add(format!("CYLINDRICAL_SURFACE('',#{ax},{})", fmt_f(*radius)))
        }
        Surface::Cone {
            origin,
            axis,
            radius,
            tan_a,
        } => {
            // STEP: semi_angle in (0, pi/2), radius >= 0 at the placement origin
            let (mut o, mut a, r0, mut t) = (*origin, *axis, *radius, *tan_a);
            if t < 0.0 {
                a = -a;
                t = -t;
            }
            if t <= 1e-12 {
                return Err("degenerate cone".into());
            }
            let mut r = r0;
            if r <= 1e-9 * (1.0 + r0.abs()) {
                // move off the apex so the placement radius is strictly positive
                o += a;
                r = t;
            }
            let ax = w.placement(o, a, perp(a));
            w.add(format!(
                "CONICAL_SURFACE('',#{ax},{},{})",
                fmt_f(r),
                fmt_f(t.atan())
            ))
        }
        Surface::Sphere { center, radius } => {
            let ax = w.placement(*center, Vec3::Z, Vec3::X);
            w.add(format!("SPHERICAL_SURFACE('',#{ax},{})", fmt_f(*radius)))
        }
        Surface::Torus {
            center,
            axis,
            major,
            minor,
        } => {
            let ax = w.placement(*center, *axis, perp(*axis));
            w.add(format!(
                "TOROIDAL_SURFACE('',#{ax},{},{})",
                fmt_f(*major),
                fmt_f(*minor)
            ))
        }
        Surface::BSpline(b) => {
            let mut rows = Vec::with_capacity(b.nu);
            for i in 0..b.nu {
                let ids: Vec<usize> = (0..b.nv).map(|j| w.point(b.ctrl[i * b.nv + j])).collect();
                rows.push(format!("({})", id_list(&ids)));
            }
            let (ku, mu) = compress_knots(&b.knots_u);
            let (kv, mv) = compress_knots(&b.knots_v);
            w.add(format!(
                "B_SPLINE_SURFACE_WITH_KNOTS('',{},{},({}),.UNSPECIFIED.,{},.F.,.F.,({}),({}),({}),({}),.UNSPECIFIED.)",
                b.deg_u,
                b.deg_v,
                rows.join(","),
                if b.closed_u { ".T." } else { ".F." },
                usize_list(&mu),
                usize_list(&mv),
                real_list(&ku),
                real_list(&kv)
            ))
        }
    })
}

/// Fit the exact curve through a boundary chain.
fn fit_curve(pts: &[Vec3], closed: bool, adj: &[&Surface], tol: f64) -> Curve {
    let n = pts.len();
    let p0 = pts[0];
    let pn = pts[n - 1];
    let on_all = |q: Vec3| adj.iter().all(|s| s.distance(q) <= tol * 10.0);
    // straight segment that truly lies on every adjacent surface (planes, rulings)
    if !closed {
        let d = pn - p0;
        let dl = d.len();
        if dl > 0.0 {
            let dn = d / dl;
            let collinear = pts
                .iter()
                .all(|&p| ((p - p0) - dn * (p - p0).dot(dn)).len() <= tol);
            if collinear && on_all(p0 + d * 0.5) && on_all(p0 + d * 0.25) {
                return Curve::Line;
            }
        }
    }
    // circle through three chain points, verified on all points and on the adjacent surfaces
    let circle3 = |a: Vec3, b: Vec3, c: Vec3| -> Option<(Vec3, Vec3, f64)> {
        let ab = b - a;
        let ac = c - a;
        let nrm = ab.cross(ac);
        let l2 = nrm.len_sq();
        if l2 < 1e-30 {
            return None;
        }
        let center = a + (nrm.cross(ab) * ac.len_sq() + ac.cross(nrm) * ab.len_sq()) / (2.0 * l2);
        Some((center, nrm / l2.sqrt(), (a - center).len()))
    };
    // boundaries running along a B-spline face's parameter lines are emitted exactly
    for s in adj {
        if let Surface::BSpline(b) = s {
            if let Some(c) = bspline_iso_curve(b, pts, tol) {
                return c;
            }
        }
    }
    if n >= 3 {
        let (ia, ib, ic) = if closed {
            (0, n / 3, (2 * n) / 3)
        } else {
            (0, n / 2, n - 1)
        };
        if let Some((c, nrm, r)) = circle3(pts[ia], pts[ib], pts[ic]) {
            let ok_pts = pts
                .iter()
                .all(|&p| ((p - c).len() - r).abs() <= tol && (p - c).dot(nrm).abs() <= tol);
            // a mid-arc sample must lie on the adjacent surfaces too
            let mid = {
                let (a, b) = (pts[0] - c, pts[1] - c);
                let m = (a + b).normalized() * r;
                c + m
            };
            if ok_pts && on_all(mid) {
                return Curve::Circle {
                    center: c,
                    normal: nrm,
                    radius: r,
                };
            }
        }
    } else {
        // two-point chain: the arc implied by an adjacent periodic surface
        for s in adj {
            if let Some((c, nrm, r)) = implied_arc(s, p0, pn, tol) {
                return Curve::Circle {
                    center: c,
                    normal: nrm,
                    radius: r,
                };
            }
        }
        return Curve::Line;
    }
    // general space curve: interpolating cubic B-spline through the snapped vertices
    match interpolate_curve(pts, 3) {
        Some((deg, ctrl, knots)) => Curve::BSpline { deg, ctrl, knots },
        None => Curve::Line,
    }
}

/// Exact edge geometry for a chain lying on a parameter line of a B-spline surface:
/// - constant v with `deg_u == 1`: the iso-curve is the polyline through the chain points;
/// - constant u at a column knot with `deg_u == 1`: the iso-curve is that control column.
fn bspline_iso_curve(b: &crate::surface::BSplineSurf, pts: &[Vec3], tol: f64) -> Option<Curve> {
    if b.deg_u != 1 || pts.len() < 2 {
        return None;
    }
    let uv: Vec<(f64, f64)> = pts.iter().map(|&p| b.invert(p)).collect();
    if uv
        .iter()
        .zip(pts)
        .any(|(&(u, v), &p)| (b.eval(u, v) - p).len() > tol * 10.0)
    {
        return None;
    }
    let ptol = 1e-7;
    let (u0, v0) = uv[0];
    if uv.iter().all(|&(_, v)| (v - v0).abs() <= ptol) {
        // iso-v polyline (exact because the surface is linear in u)
        if pts.len() == 2 {
            return Some(Curve::Line);
        }
        let (deg, ctrl, knots) = interpolate_curve(pts, 1)?;
        return Some(Curve::BSpline { deg, ctrl, knots });
    }
    if uv.iter().all(|&(u, _)| (u - u0).abs() <= ptol) {
        // iso-u: must sit on a control column (a knot of the linear u direction)
        let col = (1..=b.nu)
            .find(|&i| (b.knots_u[i] - u0).abs() <= ptol)
            .map(|i| i - 1)?;
        let (vs, ve) = (uv[0].1, uv[uv.len() - 1].1);
        let (d0, d1) = b.domain_v();
        let full_fwd = (vs - d0).abs() <= ptol && (ve - d1).abs() <= ptol;
        let full_rev = (vs - d1).abs() <= ptol && (ve - d0).abs() <= ptol;
        if !(full_fwd || full_rev) {
            return None;
        }
        let mut ctrl: Vec<Vec3> = (0..b.nv).map(|j| b.ctrl[col * b.nv + j]).collect();
        let mut knots = b.knots_v.clone();
        if full_rev {
            ctrl.reverse();
            knots = knots.iter().rev().map(|k| d0 + d1 - k).collect();
        }
        if b.deg_v == 1 && ctrl.len() == 2 {
            return Some(Curve::Line);
        }
        return Some(Curve::BSpline {
            deg: b.deg_v,
            ctrl,
            knots,
        });
    }
    None
}

/// Circle through p0 -> p1 lying on surface `s` (short arc), if one exists.
fn implied_arc(s: &Surface, p0: Vec3, p1: Vec3, tol: f64) -> Option<(Vec3, Vec3, f64)> {
    let (o, a) = s.axis_frame()?;
    let t0 = (p0 - o).dot(a);
    let t1 = (p1 - o).dot(a);
    // parallel circle (same axial height) on cylinder / cone / sphere / torus
    if (t0 - t1).abs() <= tol {
        let c = o + a * t0;
        let r0 = (p0 - c).len();
        let r1 = (p1 - c).len();
        if (r0 - r1).abs() <= tol && r0 > tol {
            let nrm = (p0 - c).cross(p1 - c);
            if nrm.len_sq() > 1e-30 {
                return Some((c, nrm.normalized(), r0));
            }
        }
    }
    match s {
        Surface::Sphere { center, radius } => {
            // great circle through both points
            let nrm = (p0 - *center).cross(p1 - *center);
            if nrm.len_sq() > 1e-30 {
                return Some((*center, nrm.normalized(), *radius));
            }
            None
        }
        Surface::Torus {
            center,
            axis,
            major,
            minor,
        } => {
            // meridian (minor) circle: both points share the same major angle
            let q0 = p0 - *center;
            let q1 = p1 - *center;
            let r0 = (q0 - *axis * q0.dot(*axis)).normalized();
            let r1 = (q1 - *axis * q1.dot(*axis)).normalized();
            if r0.dot(r1) > 1.0 - 1e-12 {
                let c = *center + r0 * *major;
                let nrm = (p0 - c).cross(p1 - c);
                if nrm.len_sq() > 1e-30 {
                    return Some((c, nrm.normalized(), *minor));
                }
            }
            None
        }
        _ => None,
    }
}

/// Standard AP214 header + product/context entities #1..#13 shared by both STEP writers.
pub fn step_header(name: &str, description: &str) -> String {
    format!(
        "ISO-10303-21;\n\
         HEADER;\n\
         FILE_DESCRIPTION(('{description}'),'2;1');\n\
         FILE_NAME('{name}.step','2026-12-03T00:00:00',('forma'),('forma-core'),'forma-core','forma','');\n\
         FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));\n\
         ENDSEC;\n\
         DATA;\n\
         #1=APPLICATION_CONTEXT('automotive design');\n\
         #2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);\n\
         #3=PRODUCT_CONTEXT('',#1,'mechanical');\n\
         #4=PRODUCT('{name}','{name}','',(#3));\n\
         #5=PRODUCT_DEFINITION_FORMATION('','',#4);\n\
         #6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');\n\
         #7=PRODUCT_DEFINITION('design','',#5,#6);\n\
         #8=PRODUCT_DEFINITION_SHAPE('','',#7);\n\
         #9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));\n\
         #10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n\
         #11=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());\n\
         #12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#9,'distance_accuracy_value','');\n\
         #13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('Context3D','3D Context'));\n"
    )
}
