//! Procedural terrain (fractal heightfield solids with height/slope biome colouring) and
//! surface scattering (instancing parts onto a surface without boolean merging).
//!
//! Everything is deterministic for a given `seed`.

use crate::math::Vec3;
use crate::mesh::{Face, Material, PolyMesh};
use smallvec::smallvec;

// ---------------------------------------------------------------------------------------------
// Deterministic RNG + 2D gradient noise
// ---------------------------------------------------------------------------------------------

/// SplitMix64: tiny, fast, well-distributed deterministic RNG.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
}

/// Seeded 2D Perlin-style gradient noise, output roughly in [-1, 1].
pub struct Noise2 {
    perm: [u8; 512],
}

impl Noise2 {
    pub fn new(seed: u64) -> Self {
        let mut p: [u8; 256] = [0; 256];
        for (i, v) in p.iter_mut().enumerate() {
            *v = i as u8;
        }
        let mut rng = Rng::new(seed);
        for i in (1..256).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            p.swap(i, j);
        }
        let mut perm = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
        }
        Self { perm }
    }

    #[inline]
    fn grad(&self, ix: i64, iy: i64, dx: f64, dy: f64) -> f64 {
        let h =
            self.perm[(self.perm[(ix & 255) as usize] as usize + (iy & 255) as usize) & 511] & 7;
        // 8 unit-ish gradient directions
        match h {
            0 => dx + dy,
            1 => dx - dy,
            2 => -dx + dy,
            3 => -dx - dy,
            4 => dx * 1.414,
            5 => -dx * 1.414,
            6 => dy * 1.414,
            _ => -dy * 1.414,
        }
    }

    pub fn get(&self, x: f64, y: f64) -> f64 {
        let x0 = x.floor();
        let y0 = y.floor();
        let (ix, iy) = (x0 as i64, y0 as i64);
        let (fx, fy) = (x - x0, y - y0);
        let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let (u, v) = (fade(fx), fade(fy));
        let n00 = self.grad(ix, iy, fx, fy);
        let n10 = self.grad(ix + 1, iy, fx - 1.0, fy);
        let n01 = self.grad(ix, iy + 1, fx, fy - 1.0);
        let n11 = self.grad(ix + 1, iy + 1, fx - 1.0, fy - 1.0);
        let a = n00 + u * (n10 - n00);
        let b = n01 + u * (n11 - n01);
        (a + v * (b - a)) * 0.95
    }

    /// Fractal Brownian motion blended with ridged multifractal (`ridged` in 0..1).
    /// Output normalised to approximately [0, 1].
    pub fn fbm(&self, x: f64, y: f64, octaves: usize, gain: f64, ridged: f64) -> f64 {
        let mut amp = 1.0;
        let mut freq = 1.0;
        let mut sum_s = 0.0;
        let mut sum_r = 0.0;
        let mut norm = 0.0;
        let mut weight = 1.0;
        for o in 0..octaves.max(1) {
            // offset octaves so they don't share lattice points
            let ox = o as f64 * 17.13;
            let oy = o as f64 * -9.71;
            let n = self.get(x * freq + ox, y * freq + oy);
            sum_s += amp * (0.5 + 0.5 * n);
            // ridged: sharp crests where noise crosses zero; weighted by previous octave
            let r = (1.0 - n.abs()).powi(2) * weight;
            weight = (r * 1.6).clamp(0.0, 1.0);
            sum_r += amp * r;
            norm += amp;
            amp *= gain;
            freq *= 2.0;
        }
        let s = sum_s / norm;
        let r = sum_r / norm;
        s * (1.0 - ridged) + r * ridged
    }
}

// ---------------------------------------------------------------------------------------------
// Terrain
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TerrainParams {
    /// Footprint along X and Y, and maximum peak height (Z-up).
    pub w: f64,
    pub d: f64,
    pub h: f64,
    /// Grid cells along the longer side (clamped 8..=400).
    pub res: usize,
    pub seed: u64,
    pub octaves: usize,
    /// Amplitude falloff per octave (roughness), 0.3..0.7 typical.
    pub gain: f64,
    /// 0 = rolling hills, 1 = sharp alpine ridges.
    pub ridged: f64,
    /// Characteristic feature size in world units (default: max(w,d)/2.5).
    pub feature: f64,
    /// Height exponent: >1 flattens valleys and sharpens peaks.
    pub sharp: f64,
    /// Fraction of the footprint over which heights fall to zero at the borders.
    pub edge: f64,
    /// Ramp along +Y in -1..1: positive raises the far side (mountains behind a valley).
    pub ramp: f64,
    /// Solid thickness below z = 0.
    pub base: f64,
    /// Apply grass/rock/snow materials by height & slope.
    pub biomes: bool,
    /// Snowline as a fraction of `h`.
    pub snow: f64,
    /// Slopes steeper than this (degrees) become bare rock.
    pub rock_slope: f64,
    /// Heights below this fraction of `h` become sand/shore (0 disables).
    pub shore: f64,
}

impl TerrainParams {
    pub fn new(w: f64, d: f64, h: f64) -> Self {
        Self {
            w,
            d,
            h,
            res: 160,
            seed: 1,
            octaves: 6,
            gain: 0.5,
            ridged: 0.6,
            feature: w.max(d) / 2.5,
            sharp: 1.6,
            edge: 0.12,
            ramp: 0.0,
            base: 0.5,
            biomes: true,
            snow: 0.62,
            rock_slope: 38.0,
            shore: 0.0,
        }
    }
}

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Height (z) of the terrain at local (x, y) in [-w/2, w/2] x [-d/2, d/2].
pub fn terrain_height(p: &TerrainParams, noise: &Noise2, x: f64, y: f64) -> f64 {
    let s = 1.0 / p.feature.max(1e-6);
    let n = noise.fbm(x * s, y * s, p.octaves, p.gain, p.ridged);
    // rescale so typical fbm range [0.25, 0.8] spans [0, 1]
    let mut t = ((n - 0.22) / 0.6).clamp(0.0, 1.0).powf(p.sharp);
    if p.edge > 0.0 {
        let ex = (0.5 - (x / p.w).abs()) / p.edge;
        let ey = (0.5 - (y / p.d).abs()) / p.edge;
        t *= smoothstep(0.0, 1.0, ex.min(ey));
    }
    if p.ramp != 0.0 {
        let yn = (y / p.d + 0.5).clamp(0.0, 1.0); // 0 near, 1 far
        let k = if p.ramp > 0.0 { yn } else { 1.0 - yn };
        t *= (1.0 - p.ramp.abs()) + p.ramp.abs() * smoothstep(0.0, 1.0, k * 1.35 - 0.1);
    }
    t * p.h
}

/// Build a watertight terrain solid: fractal top surface, vertical skirts, flat bottom at -base.
/// Faces are tagged `snow` / `rock` / `grass` / `shore` (top) and `skirt` / `bottom`.
pub fn make_terrain(p: &TerrainParams, op_id: u32) -> PolyMesh {
    let noise = Noise2::new(p.seed);
    let res = p.res.clamp(8, 400);
    let (nx, ny) = if p.w >= p.d {
        (res, ((res as f64 * p.d / p.w).round() as usize).max(4))
    } else {
        (((res as f64 * p.w / p.d).round() as usize).max(4), res)
    };
    let mut m = PolyMesh::new();
    let x0 = -p.w * 0.5;
    let y0 = -p.d * 0.5;
    let dx = p.w / nx as f64;
    let dy = p.d / ny as f64;
    let zb = -p.base.max(1e-3);

    // top grid vertices
    let idx = |i: usize, j: usize| j * (nx + 1) + i;
    for j in 0..=ny {
        for i in 0..=nx {
            let x = x0 + i as f64 * dx;
            let y = y0 + j as f64 * dy;
            m.verts
                .push(Vec3::new(x, y, terrain_height(p, &noise, x, y)));
        }
    }
    // bottom ring vertices (perimeter, CCW seen from above), indexed by perimeter position
    let top_count = m.verts.len();
    let mut perim: Vec<usize> = Vec::new(); // top-grid indices around the border, CCW
    for i in 0..nx {
        perim.push(idx(i, 0));
    }
    for j in 0..ny {
        perim.push(idx(nx, j));
    }
    for i in (1..=nx).rev() {
        perim.push(idx(i, ny));
    }
    for j in (1..=ny).rev() {
        perim.push(idx(0, j));
    }
    for &ti in &perim {
        let v = m.verts[ti];
        m.verts.push(Vec3::new(v.x, v.y, zb));
    }
    let bottom_center = m.verts.len();
    m.verts.push(Vec3::new(0.0, 0.0, zb));

    let mats = if p.biomes {
        Some([
            m.add_material(Material {
                name: "grass".into(),
                color: [0.36, 0.45, 0.24, 1.0],
                metallic: 0.0,
                roughness: 0.9,
            }),
            m.add_material(Material {
                name: "rock".into(),
                color: [0.47, 0.43, 0.40, 1.0],
                metallic: 0.0,
                roughness: 0.85,
            }),
            m.add_material(Material {
                name: "snow".into(),
                color: [0.93, 0.95, 0.98, 1.0],
                metallic: 0.0,
                roughness: 0.6,
            }),
            m.add_material(Material {
                name: "soil".into(),
                color: [0.32, 0.24, 0.17, 1.0],
                metallic: 0.0,
                roughness: 0.95,
            }),
            m.add_material(Material {
                name: "shore".into(),
                color: [0.70, 0.64, 0.48, 1.0],
                metallic: 0.0,
                roughness: 0.9,
            }),
        ])
    } else {
        None
    };
    let jitter = Noise2::new(p.seed.wrapping_add(991));
    let cos_rock = p.rock_slope.to_radians().cos();

    // top faces: two triangles per cell, diagonal chosen to follow the shorter height jump
    for j in 0..ny {
        for i in 0..nx {
            let a = idx(i, j);
            let b = idx(i + 1, j);
            let c = idx(i + 1, j + 1);
            let d = idx(i, j + 1);
            let (za, zb2, zc, zd) = (m.verts[a].z, m.verts[b].z, m.verts[c].z, m.verts[d].z);
            let tris: [[usize; 3]; 2] = if (za - zc).abs() <= (zb2 - zd).abs() {
                [[a, b, c], [a, c, d]]
            } else {
                [[a, b, d], [b, c, d]]
            };
            for t in tris {
                let mut f = Face::new(smallvec![t[0], t[1], t[2]], m.alloc_lineage(), op_id);
                let (pa, pb, pc) = (m.verts[t[0]], m.verts[t[1]], m.verts[t[2]]);
                let n = (pb - pa).cross(pc - pa).normalized();
                let cz = (pa.z + pb.z + pc.z) / 3.0;
                let cx = (pa.x + pb.x + pc.x) / 3.0;
                let cy = (pa.y + pb.y + pc.y) / 3.0;
                let hf = cz / p.h.max(1e-9);
                // ragged snowline / rockline
                let jn =
                    jitter.get(cx * 0.35, cy * 0.35) * 0.07 + jitter.get(cx * 1.7, cy * 1.7) * 0.03;
                let tag = if hf > p.snow + jn && n.z > 0.45 {
                    2
                } else if n.z < cos_rock || hf > p.snow + 0.12 + jn {
                    1
                } else if p.shore > 0.0 && hf < p.shore + jn * 0.04 && n.z > 0.8 {
                    4
                } else {
                    0
                };
                let name = ["grass", "rock", "snow", "soil", "shore"][tag];
                f.add_tag(name);
                f.add_tag("top");
                if let Some(ms) = mats {
                    f.mat_id = ms[tag];
                }
                m.faces.push(f);
            }
        }
    }
    // skirts: quads from top border down to bottom ring (outward-facing, CCW from outside)
    let np = perim.len();
    for k in 0..np {
        let t0 = perim[k];
        let t1 = perim[(k + 1) % np];
        let b0 = top_count + k;
        let b1 = top_count + (k + 1) % np;
        let mut f = Face::new(smallvec![t0, b0, b1, t1], m.alloc_lineage(), op_id);
        f.add_tag("skirt");
        f.add_tag("side");
        if let Some(ms) = mats {
            f.mat_id = ms[3];
        }
        m.faces.push(f);
    }
    // bottom: triangle fan (normal -Z)
    for k in 0..np {
        let b0 = top_count + k;
        let b1 = top_count + (k + 1) % np;
        let mut f = Face::new(smallvec![bottom_center, b1, b0], m.alloc_lineage(), op_id);
        f.add_tag("bottom");
        if let Some(ms) = mats {
            f.mat_id = ms[3];
        }
        m.faces.push(f);
    }
    if m.signed_volume() < 0.0 {
        m.flip_winding();
    }
    m
}

// ---------------------------------------------------------------------------------------------
// Downward ray casting onto a surface (XY grid-accelerated)
// ---------------------------------------------------------------------------------------------

pub struct DownCaster {
    tris: Vec<[Vec3; 3]>,
    normals: Vec<Vec3>,
    min: (f64, f64),
    cell: f64,
    nx: usize,
    ny: usize,
    grid: Vec<Vec<u32>>,
}

impl DownCaster {
    /// Index all upward-facing triangles of `mesh`.
    pub fn new(mesh: &PolyMesh) -> Self {
        let mut tris = Vec::new();
        let mut normals = Vec::new();
        for fi in 0..mesh.faces.len() {
            for [a, b, c] in mesh.triangulate_face(fi) {
                let (pa, pb, pc) = (mesh.verts[a], mesh.verts[b], mesh.verts[c]);
                let n = (pb - pa).cross(pc - pa);
                if n.len_sq() < 1e-24 || n.z <= 0.0 {
                    continue;
                }
                tris.push([pa, pb, pc]);
                normals.push(n.normalized());
            }
        }
        let bb = mesh.aabb();
        let area = ((bb.max.x - bb.min.x) * (bb.max.y - bb.min.y)).max(1e-9);
        let cell = (area / (tris.len().max(1) as f64)).sqrt().max(1e-6) * 1.5;
        let nx = (((bb.max.x - bb.min.x) / cell).ceil() as usize).clamp(1, 2048);
        let ny = (((bb.max.y - bb.min.y) / cell).ceil() as usize).clamp(1, 2048);
        let mut grid = vec![Vec::new(); nx * ny];
        for (ti, t) in tris.iter().enumerate() {
            let lo_x = t.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
            let hi_x = t.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max);
            let lo_y = t.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
            let hi_y = t.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
            let i0 =
                (((lo_x - bb.min.x) / cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let i1 =
                (((hi_x - bb.min.x) / cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let j0 =
                (((lo_y - bb.min.y) / cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let j1 =
                (((hi_y - bb.min.y) / cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            for j in j0..=j1 {
                for i in i0..=i1 {
                    grid[j * nx + i].push(ti as u32);
                }
            }
        }
        Self {
            tris,
            normals,
            min: (bb.min.x, bb.min.y),
            cell,
            nx,
            ny,
            grid,
        }
    }

    /// Highest surface hit straight below/above (x, y): returns (z, normal, triangle index).
    pub fn hit(&self, x: f64, y: f64) -> Option<(f64, Vec3, usize)> {
        let i = ((x - self.min.0) / self.cell).floor();
        let j = ((y - self.min.1) / self.cell).floor();
        if i < 0.0 || j < 0.0 || i as usize >= self.nx || j as usize >= self.ny {
            return None;
        }
        let mut best: Option<(f64, Vec3, usize)> = None;
        for &ti in &self.grid[j as usize * self.nx + i as usize] {
            let [a, b, c] = self.tris[ti as usize];
            let det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
            if det.abs() < 1e-18 {
                continue;
            }
            let l1 = ((x - a.x) * (c.y - a.y) - (c.x - a.x) * (y - a.y)) / det;
            let l2 = ((b.x - a.x) * (y - a.y) - (x - a.x) * (b.y - a.y)) / det;
            if l1 < -1e-9 || l2 < -1e-9 || l1 + l2 > 1.0 + 1e-9 {
                continue;
            }
            let z = a.z + l1 * (b.z - a.z) + l2 * (c.z - a.z);
            if best.is_none_or(|(bz, _, _)| z > bz) {
                best = Some((z, self.normals[ti as usize], ti as usize));
            }
        }
        best
    }
}

// ---------------------------------------------------------------------------------------------
// Scatter
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ScatterParams {
    pub n: usize,
    pub seed: u64,
    /// Minimum XY spacing between instance origins.
    pub min_dist: f64,
    pub scale: (f64, f64),
    /// Reject placements on surfaces steeper than this (degrees).
    pub max_slope: f64,
    pub zmin: f64,
    pub zmax: f64,
    /// Optional XY region (x0, y0, x1, y1); defaults to the surface's footprint.
    pub region: Option<(f64, f64, f64, f64)>,
    /// Bury each instance this far (scaled) below the hit point so it never floats on slopes.
    pub sink: f64,
    /// Random yaw rotation about Z.
    pub yaw: bool,
    /// Tilt instances to the surface normal by this fraction (0 = upright like trees, 1 = aligned like rocks).
    pub tilt: f64,
}

impl Default for ScatterParams {
    fn default() -> Self {
        Self {
            n: 50,
            seed: 1,
            min_dist: 0.0,
            scale: (1.0, 1.0),
            max_slope: 90.0,
            zmin: f64::NEG_INFINITY,
            zmax: f64::INFINITY,
            region: None,
            sink: 0.0,
            yaw: true,
            tilt: 0.0,
        }
    }
}

/// Scatter copies of `inst` (its local origin is the contact point) onto the upward-facing
/// surface of `on`. `avoid` surfaces (e.g. a lake) reject placements whose XY projection lands on
/// them. Returns an assembly mesh of the placed instances and the number placed.
pub fn scatter(
    inst: &PolyMesh,
    on: &PolyMesh,
    avoid: &[&PolyMesh],
    sp: &ScatterParams,
) -> (PolyMesh, usize) {
    let caster = DownCaster::new(on);
    let avoiders: Vec<DownCaster> = avoid.iter().map(|m| DownCaster::new(m)).collect();
    let bb = on.aabb();
    // default region: the surface footprint inset by the instance's own XY radius so nothing overhangs
    let ib = inst.aabb();
    let inst_r = (ib
        .max
        .x
        .abs()
        .max(ib.min.x.abs())
        .max(ib.max.y.abs())
        .max(ib.min.y.abs()))
        * sp.scale.1.max(sp.scale.0);
    let (rx0, ry0, rx1, ry1) = sp.region.unwrap_or((
        bb.min.x + inst_r,
        bb.min.y + inst_r,
        bb.max.x - inst_r,
        bb.max.y - inst_r,
    ));
    let cos_max = sp.max_slope.clamp(0.0, 90.0).to_radians().cos();
    let mut rng = Rng::new(sp.seed);
    let mut placed: Vec<(f64, f64)> = Vec::new();
    let mut out = PolyMesh::new();
    let target = sp.n.min(5000);
    let max_tries = target * 60 + 200;
    let md2 = sp.min_dist * sp.min_dist;
    let mut tries = 0;
    while placed.len() < target && tries < max_tries {
        tries += 1;
        let x = rng.range(rx0, rx1);
        let y = rng.range(ry0, ry1);
        let Some((z, n, _)) = caster.hit(x, y) else {
            continue;
        };
        if n.z < cos_max || z < sp.zmin || z > sp.zmax {
            continue;
        }
        if avoiders.iter().any(|a| a.hit(x, y).is_some()) {
            continue;
        }
        if md2 > 0.0
            && placed
                .iter()
                .any(|&(px, py)| (px - x).powi(2) + (py - y).powi(2) < md2)
        {
            continue;
        }
        let s = rng.range(sp.scale.0, sp.scale.1);
        let yaw = if sp.yaw { rng.range(0.0, 360.0) } else { 0.0 };
        let mut m = inst.clone();
        m.scale(Vec3::splat(s));
        m.rotate_deg(0.0, 0.0, yaw);
        if sp.tilt > 0.0 {
            // rotate so local +Z leans toward the surface normal
            let up = Vec3::Z.lerp(n, sp.tilt.clamp(0.0, 1.0)).normalized();
            let ax = Vec3::Z.cross(up);
            let sin_a = ax.len();
            if sin_a > 1e-6 {
                let axis = ax * (1.0 / sin_a);
                let ang = sin_a.atan2(Vec3::Z.dot(up));
                for v in &mut m.verts {
                    *v = rotate_axis(*v, axis, ang);
                }
            }
        }
        m.translate(Vec3::new(x, y, z - sp.sink * s));
        if out.faces.is_empty() {
            out = m;
        } else {
            out.append_mesh(&m);
        }
        placed.push((x, y));
    }
    out.assembly = true;
    (out, placed.len())
}

fn rotate_axis(v: Vec3, k: Vec3, ang: f64) -> Vec3 {
    // Rodrigues' rotation formula
    let (s, c) = ang.sin_cos();
    v * c + k.cross(v) * s + k * (k.dot(v) * (1.0 - c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::invariants::MeshInvariants;

    #[test]
    fn terrain_is_watertight_and_deterministic() {
        let mut p = TerrainParams::new(20.0, 14.0, 6.0);
        p.res = 48;
        let a = make_terrain(&p, 1);
        let b = make_terrain(&p, 1);
        let inv = MeshInvariants::compute(&a);
        assert!(inv.watertight, "terrain must be watertight");
        assert_eq!(inv.non_manifold_edges, 0);
        assert!(inv.signed_volume > 0.0);
        assert_eq!(a.verts, b.verts);
        let bb = a.aabb();
        assert!(bb.max.z <= 6.0 + 1e-9 && bb.max.z > 1.0);
    }

    #[test]
    fn scatter_respects_spacing_and_slope() {
        let mut p = TerrainParams::new(30.0, 30.0, 8.0);
        p.res = 64;
        let land = make_terrain(&p, 1);
        let tree = crate::primitives::make_cone(0.5, 0.0, 2.0, 8, 2);
        let sp = ScatterParams {
            n: 40,
            min_dist: 1.5,
            max_slope: 25.0,
            ..Default::default()
        };
        let (forest, placed) = scatter(&tree, &land, &[], &sp);
        assert!(placed > 10);
        assert!(forest.assembly);
        let inv = MeshInvariants::compute(&forest);
        assert_eq!(inv.components, placed);
        assert!(inv.watertight);
    }
}
