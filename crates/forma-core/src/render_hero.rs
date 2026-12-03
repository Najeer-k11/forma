//! "Hero" beauty renderer: a single perspective shot with sun lighting, soft shadow-mapped
//! shadows, sky-dome ambient, specular + sky reflections, aerial-perspective fog and a
//! procedural sky. Pure Rust, zero GPU, deterministic.
//!
//! Pipeline: (1) build a sun shadow map, (2) rasterize a visibility buffer at `ssaa`x resolution
//! (triangle id + perspective-correct barycentrics, near-plane clipped), (3) shade every pixel
//! once (threaded on native targets), (4) box-downsample and encode PNG.

use crate::math::Vec3;
use crate::mesh::PolyMesh;

#[derive(Debug, Clone)]
pub struct HeroOptions {
    pub width: usize,
    pub height: usize,
    /// Camera azimuth in degrees: 0 = looking from -Y (front) toward +Y; positive orbits toward +X.
    pub cam_az: f64,
    /// Camera elevation in degrees above the horizon.
    pub cam_el: f64,
    /// Distance multiplier relative to the auto-fit distance (1.0 = whole scene in frame).
    pub dist: f64,
    /// Vertical field of view in degrees.
    pub fov: f64,
    /// Look-at point; default: bbox centre lowered toward the ground.
    pub target: Option<Vec3>,
    /// Sun azimuth (same convention as the camera) and elevation in degrees.
    pub sun_az: f64,
    pub sun_el: f64,
    /// Aerial fog strength (0 = off, 1 = natural haze).
    pub fog: f64,
    /// Supersampling factor per axis (1..=4).
    pub ssaa: usize,
    pub shadows: bool,
    /// Auto-smooth angle for shading normals when the mesh doesn't set one.
    pub smooth_deg: f64,
    pub exposure: f64,
}

impl Default for HeroOptions {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            cam_az: -28.0,
            cam_el: 24.0,
            dist: 1.0,
            fov: 38.0,
            target: None,
            sun_az: 125.0,
            sun_el: 32.0,
            fog: 1.0,
            ssaa: 2,
            shadows: true,
            smooth_deg: 40.0,
            exposure: 1.0,
        }
    }
}

fn dir_from_az_el(az_deg: f64, el_deg: f64) -> Vec3 {
    let (az, el) = (az_deg.to_radians(), el_deg.to_radians());
    Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalized()
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    c.max(0.0).powf(2.2)
}

#[derive(Clone, Copy)]
struct Tri {
    p: [Vec3; 3],
    n: [Vec3; 3],
    albedo: [f32; 3],
    metallic: f32,
    rough: f32,
}

struct Sky {
    zenith: [f32; 3],
    horizon: [f32; 3],
    ground: [f32; 3],
    sun_dir: Vec3,
    sun_col: [f32; 3],
}

impl Sky {
    fn new(sun_dir: Vec3) -> Self {
        // warmer, dimmer sun as it approaches the horizon
        let low = (1.0 - (sun_dir.z.max(0.0) as f32 * 2.2)).clamp(0.0, 1.0);
        Self {
            zenith: [0.10, 0.26, 0.66],
            horizon: [0.50 + 0.30 * low, 0.66 + 0.06 * low, 0.88 - 0.22 * low],
            ground: [0.30, 0.30, 0.30],
            sun_dir,
            sun_col: [3.1, 2.85 - 0.6 * low, 2.55 - 1.1 * low],
        }
    }

    fn eval(&self, d: Vec3, with_sun: bool) -> [f32; 3] {
        let z = d.z as f32;
        let mut c = if z >= 0.0 {
            let t = z.powf(0.45);
            lerp3(self.horizon, self.zenith, t)
        } else {
            lerp3(self.horizon, mul3(self.horizon, 0.55), (-z * 4.0).min(1.0))
        };
        if with_sun {
            let cs = d.dot(self.sun_dir).max(0.0) as f32;
            let glow = cs.powf(10.0) * 0.25 + cs.powf(120.0) * 0.6;
            let disk = if cs > 0.99985 { 18.0 } else { 0.0 };
            for (ck, sk) in c.iter_mut().zip(self.sun_col) {
                *ck += (glow + disk) * sk * 0.33;
            }
        }
        c
    }

    fn ambient(&self, n: Vec3) -> [f32; 3] {
        let t = (0.5 + 0.5 * n.z as f32).clamp(0.0, 1.0);
        let skyc = lerp3(self.horizon, self.zenith, 0.5);
        lerp3(mul3(self.ground, 0.9), skyc, t)
    }
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}
#[inline]
fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Orthographic depth map from the sun.
struct ShadowMap {
    res: usize,
    depth: Vec<f32>,
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
    center: Vec3,
    half: f64,
    bias: f32,
}

impl ShadowMap {
    fn build(tris: &[Tri], sun_dir: Vec3, center: Vec3, radius: f64, res: usize) -> Self {
        let fwd = -sun_dir;
        let mut right = fwd.cross(Vec3::Z);
        if right.len_sq() < 1e-9 {
            right = Vec3::X;
        }
        let right = right.normalized();
        let up = right.cross(fwd).normalized();
        let mut sm = Self {
            res,
            depth: vec![f32::INFINITY; res * res],
            right,
            up,
            fwd,
            center,
            half: radius * 1.02,
            bias: (radius * 0.0035) as f32,
        };
        for t in tris {
            let q = [sm.project(t.p[0]), sm.project(t.p[1]), sm.project(t.p[2])];
            raster_depth_min(&mut sm.depth, res, res, q);
        }
        sm
    }

    #[inline]
    fn project(&self, p: Vec3) -> [f32; 3] {
        let d = p - self.center;
        let s = self.res as f64 / (2.0 * self.half);
        [
            ((d.dot(self.right) + self.half) * s) as f32,
            ((self.half - d.dot(self.up)) * s) as f32,
            d.dot(self.fwd) as f32,
        ]
    }

    /// Fraction of light reaching `p` (5x5 PCF), with a normal-scaled bias against acne.
    fn lit(&self, p: Vec3, n: Vec3) -> f32 {
        let q = self.project(p + n * (self.bias as f64 * 1.5));
        let ndl = n.dot(-self.fwd).abs().max(0.05) as f32;
        let bias = self.bias * (1.0 + (1.0 - ndl * ndl).sqrt() / ndl).min(6.0);
        let (cx, cy) = (q[0] - 0.5, q[1] - 0.5);
        let mut lit = 0.0f32;
        let mut cnt = 0.0f32;
        for oy in -2..=2 {
            for ox in -2..=2 {
                let x = (cx + ox as f32).round() as i64;
                let y = (cy + oy as f32).round() as i64;
                cnt += 1.0;
                if x < 0 || y < 0 || x >= self.res as i64 || y >= self.res as i64 {
                    lit += 1.0;
                    continue;
                }
                let d = self.depth[y as usize * self.res + x as usize];
                if q[2] - bias <= d {
                    lit += 1.0;
                }
            }
        }
        lit / cnt
    }
}

/// Rasterize a screen-space triangle (x, y, depth) keeping the minimum depth.
fn raster_depth_min(buf: &mut [f32], w: usize, h: usize, q: [[f32; 3]; 3]) {
    let [p0, p1, p2] = q;
    let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
    if area.abs() < 1e-9 {
        return;
    }
    let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as i64;
    let max_x = (p0[0].max(p1[0]).max(p2[0]).ceil() as i64).min(w as i64 - 1);
    let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as i64;
    let max_y = (p0[1].max(p1[1]).max(p2[1]).ceil() as i64).min(h as i64 - 1);
    if min_x > max_x || min_y > max_y {
        return;
    }
    let inv = 1.0 / area;
    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let l0 = ((p1[0] - px) * (p2[1] - py) - (p2[0] - px) * (p1[1] - py)) * inv;
            let l1 = ((p2[0] - px) * (p0[1] - py) - (p0[0] - px) * (p2[1] - py)) * inv;
            let l2 = 1.0 - l0 - l1;
            if l0 < -1e-5 || l1 < -1e-5 || l2 < -1e-5 {
                continue;
            }
            let z = l0 * p0[2] + l1 * p1[2] + l2 * p2[2];
            let i = y as usize * w + x as usize;
            if z < buf[i] {
                buf[i] = z;
            }
        }
    }
}

struct Camera {
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
    f_px: f64,
    cx: f64,
    cy: f64,
    near: f64,
}

impl Camera {
    #[inline]
    fn to_view(&self, p: Vec3) -> Vec3 {
        let d = p - self.eye;
        Vec3::new(d.dot(self.right), d.dot(self.up), d.dot(self.fwd))
    }
    #[inline]
    fn to_screen(&self, v: Vec3) -> [f64; 2] {
        [
            self.cx + v.x / v.z * self.f_px,
            self.cy - v.y / v.z * self.f_px,
        ]
    }
    fn ray(&self, sx: f64, sy: f64) -> Vec3 {
        (self.right * ((sx - self.cx) / self.f_px)
            + self.up * ((self.cy - sy) / self.f_px)
            + self.fwd)
            .normalized()
    }
}

/// Visibility buffer: per pixel 1/z (0 = empty), triangle id, and barycentrics (b1, b2).
struct VisBuf {
    w: usize,
    h: usize,
    inv_z: Vec<f32>,
    tri: Vec<u32>,
    bary: Vec<[f32; 2]>,
}

fn clip_near(v: &[(Vec3, [f32; 3])], near: f64) -> Vec<(Vec3, [f32; 3])> {
    let mut out = Vec::with_capacity(4);
    let n = v.len();
    for i in 0..n {
        let (a, ba) = v[i];
        let (b, bb) = v[(i + 1) % n];
        let ain = a.z >= near;
        let bin = b.z >= near;
        if ain {
            out.push((a, ba));
        }
        if ain != bin {
            let t = (near - a.z) / (b.z - a.z);
            let tf = t as f32;
            out.push((
                a + (b - a) * t,
                [
                    ba[0] + (bb[0] - ba[0]) * tf,
                    ba[1] + (bb[1] - ba[1]) * tf,
                    ba[2] + (bb[2] - ba[2]) * tf,
                ],
            ));
        }
    }
    out
}

fn raster_vis(vb: &mut VisBuf, cam: &Camera, tri_id: u32, t: &Tri) {
    let vs = [
        cam.to_view(t.p[0]),
        cam.to_view(t.p[1]),
        cam.to_view(t.p[2]),
    ];
    if vs.iter().all(|v| v.z < cam.near) {
        return;
    }
    let poly: Vec<(Vec3, [f32; 3])> = if vs.iter().all(|v| v.z >= cam.near) {
        vec![
            (vs[0], [1.0, 0.0, 0.0]),
            (vs[1], [0.0, 1.0, 0.0]),
            (vs[2], [0.0, 0.0, 1.0]),
        ]
    } else {
        clip_near(
            &[
                (vs[0], [1.0, 0.0, 0.0]),
                (vs[1], [0.0, 1.0, 0.0]),
                (vs[2], [0.0, 0.0, 1.0]),
            ],
            cam.near,
        )
    };
    if poly.len() < 3 {
        return;
    }
    for k in 1..poly.len() - 1 {
        let tri = [poly[0], poly[k], poly[k + 1]];
        let s: Vec<[f64; 2]> = tri.iter().map(|(v, _)| cam.to_screen(*v)).collect();
        let area =
            (s[1][0] - s[0][0]) * (s[2][1] - s[0][1]) - (s[2][0] - s[0][0]) * (s[1][1] - s[0][1]);
        if area.abs() < 1e-12 {
            continue;
        }
        let min_x = s
            .iter()
            .map(|p| p[0])
            .fold(f64::INFINITY, f64::min)
            .floor()
            .max(0.0) as i64;
        let max_x = (s
            .iter()
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as i64)
            .min(vb.w as i64 - 1);
        let min_y = s
            .iter()
            .map(|p| p[1])
            .fold(f64::INFINITY, f64::min)
            .floor()
            .max(0.0) as i64;
        let max_y = (s
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as i64)
            .min(vb.h as i64 - 1);
        if min_x > max_x || min_y > max_y {
            continue;
        }
        let inv = 1.0 / area;
        let iz = [1.0 / tri[0].0.z, 1.0 / tri[1].0.z, 1.0 / tri[2].0.z];
        for y in min_y..=max_y {
            let py = y as f64 + 0.5;
            for x in min_x..=max_x {
                let px = x as f64 + 0.5;
                let l0 = ((s[1][0] - px) * (s[2][1] - py) - (s[2][0] - px) * (s[1][1] - py)) * inv;
                let l1 = ((s[2][0] - px) * (s[0][1] - py) - (s[0][0] - px) * (s[2][1] - py)) * inv;
                let l2 = 1.0 - l0 - l1;
                if l0 < -1e-7 || l1 < -1e-7 || l2 < -1e-7 {
                    continue;
                }
                let w0 = l0 * iz[0];
                let w1 = l1 * iz[1];
                let w2 = l2 * iz[2];
                let inv_z = w0 + w1 + w2;
                let i = y as usize * vb.w + x as usize;
                if (inv_z as f32) > vb.inv_z[i] {
                    vb.inv_z[i] = inv_z as f32;
                    vb.tri[i] = tri_id;
                    let (w0, w1, w2) = (
                        (w0 / inv_z) as f32,
                        (w1 / inv_z) as f32,
                        (w2 / inv_z) as f32,
                    );
                    let b1 = w0 * tri[0].1[1] + w1 * tri[1].1[1] + w2 * tri[2].1[1];
                    let b2 = w0 * tri[0].1[2] + w1 * tri[1].1[2] + w2 * tri[2].1[2];
                    vb.bary[i] = [b1, b2];
                }
            }
        }
    }
}

struct ShadeCtx<'a> {
    tris: &'a [Tri],
    cam: &'a Camera,
    sky: &'a Sky,
    shadow: Option<&'a ShadowMap>,
    fog_density: f64,
    fog_start: f64,
    exposure: f32,
}

impl ShadeCtx<'_> {
    fn shade(&self, vb: &VisBuf, x: usize, y: usize) -> [f32; 3] {
        let i = y * vb.w + x;
        let view = self.cam.ray(x as f64 + 0.5, y as f64 + 0.5);
        if vb.inv_z[i] <= 0.0 {
            return self.sky.eval(view, true);
        }
        let t = &self.tris[vb.tri[i] as usize];
        let [b1, b2] = vb.bary[i];
        let b0 = 1.0 - b1 - b2;
        let (b0, b1, b2) = (b0 as f64, b1 as f64, b2 as f64);
        let p = t.p[0] * b0 + t.p[1] * b1 + t.p[2] * b2;
        let mut n = (t.n[0] * b0 + t.n[1] * b1 + t.n[2] * b2).normalized();
        let v = -view;
        if n.dot(v) < 0.0 {
            n = -n; // two-sided shading
        }
        let l = self.sky.sun_dir;
        let ndl = n.dot(l).max(0.0) as f32;
        let vis = if ndl > 0.0 {
            self.shadow.map_or(1.0, |s| s.lit(p, n))
        } else {
            0.0
        };
        let amb = self.sky.ambient(n);
        let metallic = t.metallic;
        let rough = t.rough.clamp(0.04, 1.0);
        let diff_col = mul3(t.albedo, 1.0 - metallic);
        let f0 = lerp3([0.04, 0.04, 0.04], t.albedo, metallic);
        let ndv = n.dot(v).max(1e-3) as f32;
        let fres = |cos: f32| -> [f32; 3] {
            let k = (1.0 - cos).powi(5);
            [
                f0[0] + (1.0 - f0[0]) * k,
                f0[1] + (1.0 - f0[1]) * k,
                f0[2] + (1.0 - f0[2]) * k,
            ]
        };
        let h = (l + v).normalized();
        let ndh = n.dot(h).max(0.0) as f32;
        let shin = (2.0 / (rough * rough * rough * rough) - 2.0).clamp(1.0, 4000.0);
        let spec_d = ndh.powf(shin) * (shin + 8.0) / (8.0 * std::f32::consts::PI);
        let fs = fres(h.dot(v).max(0.0) as f32);
        // sky reflection, strongest for smooth surfaces (water, polished metal)
        let r = (n * (2.0 * n.dot(v)) - v).normalized();
        let env = self
            .sky
            .eval(Vec3::new(r.x, r.y, r.z.max(0.0)), rough < 0.25);
        let fe = fres(ndv);
        let env_w = (1.0 - rough).powi(2);
        let mut c = [0.0f32; 3];
        for k in 0..3 {
            let direct = self.sky.sun_col[k] * ndl * vis;
            c[k] = diff_col[k] * (direct + amb[k] * 0.62)
                + fs[k] * spec_d * direct * 0.25
                + env[k] * fe[k] * env_w;
        }
        // aerial perspective
        if self.fog_density > 0.0 {
            let dist = (p - self.cam.eye).len();
            let f = (1.0 - (-(dist - self.fog_start).max(0.0) * self.fog_density).exp()) as f32;
            let haze = self
                .sky
                .eval(Vec3::new(view.x, view.y, view.z.clamp(0.02, 0.25)), false);
            c = lerp3(c, haze, f.clamp(0.0, 0.85));
        }
        c
    }

    fn tonemap(&self, c: [f32; 3]) -> [f32; 3] {
        // Narkowicz ACES fit + gamma
        let f = |x: f32| {
            let x = x * self.exposure * 0.8;
            let y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
            y.clamp(0.0, 1.0).powf(1.0 / 2.2)
        };
        [f(c[0]), f(c[1]), f(c[2])]
    }
}

/// Render a single perspective "hero" image of `mesh` to PNG bytes.
pub fn render_hero_png_bytes(mesh: &PolyMesh, o: &HeroOptions) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot render empty mesh".into());
    }
    let w = o.width.clamp(64, 4096);
    let h = o.height.clamp(64, 4096);
    let ss = o.ssaa.clamp(1, 4);
    let (sw, sh) = (w * ss, h * ss);

    // --- triangles with shading normals & linear PBR params
    let mut shaded = mesh.clone();
    if shaded.smooth_angle_deg.is_none() {
        shaded.smooth_angle_deg = Some(o.smooth_deg);
    }
    let corner_n = shaded.compute_corner_normals();
    let mut tris = Vec::with_capacity(mesh.faces.len() * 2);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let (albedo, metallic, rough) = match mesh.materials.get(f.mat_id as usize) {
            Some(m) => (
                [
                    srgb_to_linear(m.color[0]),
                    srgb_to_linear(m.color[1]),
                    srgb_to_linear(m.color[2]),
                ],
                m.metallic,
                m.roughness,
            ),
            None => ([0.5, 0.52, 0.56], 0.1, 0.55),
        };
        for [a, b, c] in mesh.triangulate_face_corners(fi) {
            let vi = [f.verts[a], f.verts[b], f.verts[c]];
            tris.push(Tri {
                p: [mesh.verts[vi[0]], mesh.verts[vi[1]], mesh.verts[vi[2]]],
                n: [corner_n[fi][a], corner_n[fi][b], corner_n[fi][c]],
                albedo,
                metallic: metallic.clamp(0.0, 1.0),
                rough,
            });
        }
    }

    // --- camera
    let bb = mesh.aabb();
    let center = bb.center();
    let radius = (bb.size().len() * 0.5).max(1e-6);
    let target = o.target.unwrap_or(Vec3::new(
        center.x,
        center.y,
        bb.min.z + 0.35 * (bb.max.z - bb.min.z),
    ));
    let fov = o.fov.clamp(5.0, 120.0).to_radians();
    let aspect_fit = (w as f64 / h as f64).min(1.0);
    let fit = radius / (fov * 0.5).tan() / aspect_fit.max(0.3) * 0.62;
    let eye = target + dir_from_az_el(o.cam_az, o.cam_el) * (fit * o.dist.max(0.05));
    let fwd = (target - eye).normalized();
    let mut right = fwd.cross(Vec3::Z);
    if right.len_sq() < 1e-9 {
        right = Vec3::X;
    }
    let right = right.normalized();
    let up = right.cross(fwd).normalized();
    let cam = Camera {
        eye,
        right,
        up,
        fwd,
        f_px: (sh as f64 * 0.5) / (fov * 0.5).tan(),
        cx: sw as f64 * 0.5,
        cy: sh as f64 * 0.5,
        near: radius * 1e-3,
    };

    // --- sun, sky, shadows
    let sun_dir = dir_from_az_el(o.sun_az, o.sun_el.clamp(1.0, 89.0));
    let sky = Sky::new(sun_dir);
    let shadow = if o.shadows {
        Some(ShadowMap::build(
            &tris,
            sun_dir,
            center,
            radius,
            2048 + 1024 * (ss.min(2) - 1),
        ))
    } else {
        None
    };

    // --- visibility buffer
    let mut vb = VisBuf {
        w: sw,
        h: sh,
        inv_z: vec![0.0; sw * sh],
        tri: vec![0; sw * sh],
        bary: vec![[0.0; 2]; sw * sh],
    };
    for (ti, t) in tris.iter().enumerate() {
        raster_vis(&mut vb, &cam, ti as u32, t);
    }

    // --- shading (rows in parallel on native targets)
    let ctx = ShadeCtx {
        tris: &tris,
        cam: &cam,
        sky: &sky,
        shadow: shadow.as_ref(),
        fog_density: o.fog.max(0.0) * 0.22 / radius,
        fog_start: ((eye - center).len() - radius * 0.6).max(0.0),
        exposure: o.exposure as f32,
    };
    let mut hdr = vec![[0.0f32; 3]; sw * sh];
    shade_all(&ctx, &vb, &mut hdr);

    // --- downsample + tonemap
    let mut rgb = vec![0u8; w * h * 3];
    let inv = 1.0 / (ss * ss) as f32;
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for sy in 0..ss {
                for sx in 0..ss {
                    let c = ctx.tonemap(hdr[(y * ss + sy) * sw + x * ss + sx]);
                    for k in 0..3 {
                        acc[k] += c[k];
                    }
                }
            }
            let i = (y * w + x) * 3;
            for k in 0..3 {
                rgb[i + k] = (acc[k] * inv * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(crate::render::encode_png_rgb(w as u32, h as u32, &rgb))
}

#[cfg(not(target_arch = "wasm32"))]
fn shade_all(ctx: &ShadeCtx, vb: &VisBuf, hdr: &mut [[f32; 3]]) {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 32);
    let rows_per = vb.h.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (chunk_i, chunk) in hdr.chunks_mut(rows_per * vb.w).enumerate() {
            s.spawn(move || {
                let y0 = chunk_i * rows_per;
                for (k, px) in chunk.iter_mut().enumerate() {
                    *px = ctx.shade(vb, k % vb.w, y0 + k / vb.w);
                }
            });
        }
    });
}

#[cfg(target_arch = "wasm32")]
fn shade_all(ctx: &ShadeCtx, vb: &VisBuf, hdr: &mut [[f32; 3]]) {
    for (i, px) in hdr.iter_mut().enumerate() {
        *px = ctx.shade(vb, i % vb.w, i / vb.w);
    }
}

pub fn render_hero_png(
    mesh: &PolyMesh,
    path: &std::path::Path,
    o: &HeroOptions,
) -> Result<(), String> {
    let bytes = render_hero_png_bytes(mesh, o)?;
    std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hero_renders_png() {
        let m = crate::primitives::make_box(1.0, 1.0, 1.0, 1);
        let o = HeroOptions {
            width: 160,
            height: 90,
            ssaa: 1,
            ..Default::default()
        };
        let png = render_hero_png_bytes(&m, &o).unwrap();
        assert_eq!(&png[1..4], b"PNG");
    }
}
