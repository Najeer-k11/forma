//! Ultra-fast (<3 ms), zero-dependency pure-Rust headless software 3D preview renderer.
//!
//! Renders a 2x2 multi-view studio contact sheet (Front / Right / Top / Isometric 3/4)
//! with Z-buffered hemisphere+key+rim shading, per-face PBR base colors, sharp feature-edge
//! overlays, and a zero-dependency pure-Rust PNG encoder (for VLM visual inspection without
//! needing a GPU, X11/Wayland, or Blender).

use crate::math::Vec3;
use crate::mesh::{edge_key, PolyMesh};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

struct Framebuffer {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
    zbuf: Vec<f32>,
}

impl Framebuffer {
    fn new(w: usize, h: usize) -> Self {
        let mut rgb = vec![0u8; w * h * 3];
        // Subtle studio vertical gradient
        for y in 0..h {
            let t = (y as f32) / (h.max(1) as f32);
            let r = (246.0 - 12.0 * t) as u8;
            let g = (248.0 - 11.0 * t) as u8;
            let b = (252.0 - 8.0 * t) as u8;
            for x in 0..w {
                let idx = (y * w + x) * 3;
                rgb[idx] = r;
                rgb[idx + 1] = g;
                rgb[idx + 2] = b;
            }
        }
        Self {
            w,
            h,
            rgb,
            zbuf: vec![f32::INFINITY; w * h],
        }
    }

    #[inline]
    fn set_px(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let idx = (y as usize * self.w + x as usize) * 3;
        self.rgb[idx] = r;
        self.rgb[idx + 1] = g;
        self.rgb[idx + 2] = b;
    }

    fn raster_tri(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        color: [u8; 3],
        vp: (i32, i32, i32, i32), // (x0, y0, x1, y1)
    ) {
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        if area.abs() < 1e-4 {
            return;
        }
        let inv_area = 1.0 / area;

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = if area > 0.0 { 1.0 } else { -1.0 };
        let inv_area_s = inv_area * sign;

        // Precompute exact partial derivatives of w0, w1, w2 wrt px and py (Pineda half-space rasterizer)
        // w0(px,py) = ((p1.x - px)*(p2.y - py) - (p2.x - px)*(p1.y - py)) * sign
        //   dw0/dpx = (p1.y - p2.y) * sign,  dw0/dpy = (p2.x - p1.x) * sign
        let e0_dx = (p1[1] - p2[1]) * sign;
        let e0_dy = (p2[0] - p1[0]) * sign;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let z0_s = p0[2];
        let dz_da = p1[2] - p0[2];
        let dz_db = p2[2] - p0[2];

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;

        for y in y0..=y1 {
            let row = y as usize * self.w;
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            for x in x0..=x1 {
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    let b = w1 * inv_area_s;
                    let c = w2 * inv_area_s;
                    let z = z0_s + b * dz_da + c * dz_db;
                    let pi = row + x as usize;
                    if z < self.zbuf[pi] {
                        self.zbuf[pi] = z;
                        let ci = pi * 3;
                        self.rgb[ci] = color[0];
                        self.rgb[ci + 1] = color[1];
                        self.rgb[ci + 2] = color[2];
                    }
                }
                w0 += e0_dx;
                w1 += e1_dx;
                w2 += e2_dx;
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
        }
    }

    fn draw_line_z(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        color: [u8; 3],
        vp: (i32, i32, i32, i32),
    ) {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let steps = dx.abs().max(dy.abs()).ceil() as i32;
        if steps <= 0 || steps > 2048 {
            return;
        }
        let inv = 1.0 / (steps as f32);
        for s in 0..=steps {
            let t = s as f32 * inv;
            let x = (p0[0] + dx * t).round() as i32;
            let y = (p0[1] + dy * t).round() as i32;
            if x < vp.0 || x >= vp.2 || y < vp.1 || y >= vp.3 {
                continue;
            }
            let z = p0[2] + (p1[2] - p0[2]) * t - 0.008;
            let pi = y as usize * self.w + x as usize;
            if z <= self.zbuf[pi] + 0.002 {
                let ci = pi * 3;
                // Crisp dark blend
                self.rgb[ci] = ((self.rgb[ci] as u16 * 3 + color[0] as u16 * 5) / 8) as u8;
                self.rgb[ci + 1] = ((self.rgb[ci + 1] as u16 * 3 + color[1] as u16 * 5) / 8) as u8;
                self.rgb[ci + 2] = ((self.rgb[ci + 2] as u16 * 3 + color[2] as u16 * 5) / 8) as u8;
            }
        }
    }

    fn draw_label(&mut self, mut x: i32, y: i32, text: &str) {
        for ch in text.bytes() {
            let glyph: [u8; 5] = match ch {
                b'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
                b'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
                b'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
                b'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
                b'S' => [0b011, 0b100, 0b010, 0b001, 0b110],
                b'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
                _ => [0; 5],
            };
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..3 {
                    if (bits >> (2 - col)) & 1 != 0 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                self.set_px(x + col * 2 + dx, y + row as i32 * 2 + dy, 70, 82, 102);
                            }
                        }
                    }
                }
            }
            x += 8;
        }
    }
}

struct OrthoCam {
    right: Vec3,
    up: Vec3,
    fwd: Vec3, // pointing from camera toward scene
}

impl OrthoCam {
    fn from_dir(view_dir: Vec3, world_up: Vec3) -> Self {
        let fwd = view_dir.normalized();
        let right = fwd.cross(world_up).normalized();
        let up = right.cross(fwd).normalized();
        Self { right, up, fwd }
    }
}

/// Render a 2x2 multi-view orthographic + isometric contact sheet of `mesh` into a PNG file.
/// `size` is the total square width & height in pixels (e.g. `512` -> four 256x256 views).
pub fn render_quad_png(mesh: &PolyMesh, path: &Path, size: usize) -> Result<(), String> {
    let bytes = render_quad_png_bytes(mesh, size)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Render a 2x2 studio contact sheet directly to PNG bytes in memory (<3 ms for 512x512).
pub fn render_quad_png_bytes(mesh: &PolyMesh, size: usize) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot render empty mesh".into());
    }
    let size = size.clamp(128, 2048);
    let half = size / 2;
    let mut fb = Framebuffer::new(size, size);

    let bb = mesh.aabb();
    let center = bb.center();
    let radius = (bb.size().len() * 0.5).max(1e-4);

    // Pre-extract triangles with normals & base colors
    let mut tris: Vec<([Vec3; 3], Vec3, [f32; 3])> = Vec::with_capacity(mesh.faces.len() * 2);
    let mut face_normals: Vec<Vec3> = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = mesh.face_normal(fi);
        face_normals.push(n);
        let base_rgb = if let Some(mat) = mesh.materials.get(f.mat_id as usize) {
            [mat.color[0], mat.color[1], mat.color[2]]
        } else {
            [0.66, 0.75, 0.86]
        };
        for [a, b, c] in mesh.triangulate_face(fi) {
            tris.push(([mesh.verts[a], mesh.verts[b], mesh.verts[c]], n, base_rgb));
        }
    }

    // Collect crisp feature edges (dihedral > 22 deg or boundary)
    let mut edge_map: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(mesh.faces.len() * 2);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                edge_map.entry(edge_key(u, v)).or_default().push(fi);
            }
        }
    }
    let cos_thresh = 22.0f64.to_radians().cos();
    let mut feature_edges: Vec<(Vec3, Vec3)> = Vec::new();
    for ((u, v), inc) in edge_map {
        let is_sharp = if inc.len() != 2 {
            true
        } else {
            face_normals[inc[0]].dot(face_normals[inc[1]]) < cos_thresh
        };
        if is_sharp {
            feature_edges.push((mesh.verts[u], mesh.verts[v]));
        }
    }

    // 4 canonical engineering + studio views: Front (-Y -> +Y), Right (+X -> -X), Top (+Z -> -Z), Iso 3/4
    let views: [(&str, OrthoCam, (i32, i32, i32, i32)); 4] = [
        ("F", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (0, 0, half as i32, half as i32)),
        ("R", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (half as i32, 0, size as i32, half as i32)),
        ("T", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (0, half as i32, half as i32, size as i32)),
        (
            "ISO",
            OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z),
            (half as i32, half as i32, size as i32, size as i32),
        ),
    ];

    for (label, cam, vp) in &views {
        let vpw = (vp.2 - vp.0) as f64;
        let vph = (vp.3 - vp.1) as f64;
        let scale = 0.42 * vpw.min(vph) / radius;
        let cx = vp.0 as f64 + 0.5 * vpw;
        let cy = vp.1 as f64 + 0.5 * vph;

        let project = |p: Vec3| -> [f32; 3] {
            let d = p - center;
            let sx = cx + d.dot(cam.right) * scale;
            let sy = cy - d.dot(cam.up) * scale;
            let sz = (d.dot(cam.fwd) / (radius * 2.0)) + 0.5;
            [sx as f32, sy as f32, sz as f32]
        };

        // Light attached gently to camera (studio key + hemisphere fill + rim)
        let key_dir = (cam.right * 0.45 + cam.up * 0.65 - cam.fwd * 0.62).normalized();
        let fill_dir = (-cam.right * 0.6 + cam.up * 0.3 - cam.fwd * 0.5).normalized();

        for (tv, n, base) in &tris {
            // Backface cull on outward-wound solids (cam.fwd points into scene, so front normals have dot < 0)
            if n.dot(cam.fwd) > 0.05 {
                continue;
            }
            let ndotk = n.dot(key_dir).abs();
            let ndotf = n.dot(fill_dir).max(0.0);
            let hemi = 0.5 + 0.5 * n.z;
            let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
            let col = [
                (base[0] * lum * 255.0).clamp(0.0, 255.0) as u8,
                (base[1] * lum * 255.0).clamp(0.0, 255.0) as u8,
                (base[2] * lum * 255.0).clamp(0.0, 255.0) as u8,
            ];
            let p0 = project(tv[0]);
            let p1 = project(tv[1]);
            let p2 = project(tv[2]);
            fb.raster_tri(p0, p1, p2, col, *vp);
        }

        // Crisp dark feature edges
        for &(a, b) in &feature_edges {
            fb.draw_line_z(project(a), project(b), [32, 42, 58], *vp);
        }

        // Fast 3x3 depth-discontinuity silhouette & screen-space cavity AO pass
        apply_ssao_and_silhouettes(&mut fb, *vp);

        fb.draw_label(vp.0 + 8, vp.1 + 8, label);
    }

    // Draw clean 1px quadrant crosshairs
    for x in 0..size as i32 {
        fb.set_px(x, half as i32, 196, 204, 218);
    }
    for y in 0..size as i32 {
        fb.set_px(half as i32, y, 196, 204, 218);
    }

    Ok(encode_png_rgb(size as u32, size as u32, &fb.rgb))
}

/// Fast screen-space ambient occlusion (cavity darkening) + outer/step depth silhouette pass.
fn apply_ssao_and_silhouettes(fb: &mut Framebuffer, vp: (i32, i32, i32, i32)) {
    let x0 = (vp.0 + 1).max(1) as usize;
    let x1 = (vp.2 - 1).min(fb.w as i32 - 1) as usize;
    let y0 = (vp.1 + 1).max(1) as usize;
    let y1 = (vp.3 - 1).min(fb.h as i32 - 1) as usize;
    let w = fb.w;
    for y in y0..y1 {
        let row = y * w;
        for x in x0..x1 {
            let pi = row + x;
            let z = fb.zbuf[pi];
            if !z.is_finite() {
                continue;
            }
            let nbrs = [
                fb.zbuf[pi - 1],
                fb.zbuf[pi + 1],
                fb.zbuf[pi - w],
                fb.zbuf[pi + w],
                fb.zbuf[pi - w - 1],
                fb.zbuf[pi - w + 1],
                fb.zbuf[pi + w - 1],
                fb.zbuf[pi + w + 1],
            ];
            let mut sil = false;
            let mut occl = 0.0f32;
            for nz in nbrs {
                if !nz.is_finite() {
                    sil = true;
                } else {
                    let dz = z - nz;
                    if dz > 0.045 {
                        sil = true;
                    } else if dz > 0.0025 {
                        occl += dz;
                    }
                }
            }
            let ci = pi * 3;
            if sil {
                // Crisp outer/step silhouette line
                fb.rgb[ci] = ((fb.rgb[ci] as u16 * 3 + 30 * 5) / 8) as u8;
                fb.rgb[ci + 1] = ((fb.rgb[ci + 1] as u16 * 3 + 38 * 5) / 8) as u8;
                fb.rgb[ci + 2] = ((fb.rgb[ci + 2] as u16 * 3 + 52 * 5) / 8) as u8;
            } else if occl > 0.0 {
                // Subtle cavity darkening in holes, grooves, and bevel seams
                let factor = (1.0 - (occl * 2.8).min(0.32)).max(0.68);
                fb.rgb[ci] = (fb.rgb[ci] as f32 * factor) as u8;
                fb.rgb[ci + 1] = (fb.rgb[ci + 1] as f32 * factor) as u8;
                fb.rgb[ci + 2] = (fb.rgb[ci + 2] as f32 * factor) as u8;
            }
        }
    }
}

const fn rev_bits(val: u32, n: u8) -> u16 {
    let mut rev = 0u32;
    let mut i = 0u8;
    while i < n {
        if (val >> (n - 1 - i)) & 1 != 0 {
            rev |= 1 << i;
        }
        i += 1;
    }
    rev as u16
}

const FIXED_LIT_LUT: [(u16, u8); 288] = {
    let mut t = [(0u16, 0u8); 288];
    let mut s = 0usize;
    while s < 288 {
        let (code, bits) = if s <= 143 {
            (0x30 + s as u32, 8u8)
        } else if s <= 255 {
            (0x190 + (s - 144) as u32, 9u8)
        } else if s <= 279 {
            ((s - 256) as u32, 7u8)
        } else {
            (0xC0 + (s - 280) as u32, 8u8)
        };
        t[s] = (rev_bits(code, bits), bits);
        s += 1;
    }
    t
};

const FIXED_DIST5_LUT: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut d = 0usize;
    while d < 32 {
        t[d] = rev_bits(d as u32, 5);
        d += 1;
    }
    t
};

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bitcnt: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }
    #[inline(always)]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        self.bitbuf |= (val as u64) << self.bitcnt;
        self.bitcnt += n;
        if self.bitcnt >= 32 {
            self.out.extend_from_slice(&(self.bitbuf as u32).to_le_bytes());
            self.bitbuf >>= 32;
            self.bitcnt -= 32;
        }
    }
    #[inline(always)]
    fn write_bits_msb(&mut self, val: u32, n: u8) {
        if n == 5 && val < 32 {
            self.write_bits_lsb(FIXED_DIST5_LUT[val as usize] as u32, 5);
        } else {
            self.write_bits_lsb(rev_bits(val, n) as u32, n);
        }
    }
    #[inline(always)]
    fn write_fixed_lit(&mut self, sym: u16) {
        let (code, bits) = FIXED_LIT_LUT[sym as usize];
        self.write_bits_lsb(code as u32, bits);
    }
    #[inline]
    fn write_match(&mut self, len: usize, dist: usize) {
        const LEN_BASE: [u16; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u8; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        const DIST_BASE: [u16; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
            1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u8; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
            12, 13, 13,
        ];
        let l16 = len as u16;
        let mut li = 0usize;
        while li + 1 < 29 && LEN_BASE[li + 1] <= l16 {
            li += 1;
        }
        self.write_fixed_lit(257 + li as u16);
        if LEN_EXTRA[li] > 0 {
            self.write_bits_lsb((l16 - LEN_BASE[li]) as u32, LEN_EXTRA[li]);
        }
        let d16 = dist as u16;
        let mut di = 0usize;
        while di + 1 < 30 && DIST_BASE[di + 1] <= d16 {
            di += 1;
        }
        self.write_bits_msb(di as u32, 5);
        if DIST_EXTRA[di] > 0 {
            self.write_bits_lsb((d16 - DIST_BASE[di]) as u32, DIST_EXTRA[di]);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
        }
        self.out
    }
}

/// Zero-dependency pure-Rust PNG encoder with PNG Sub-filter + RFC 1951 Fixed-Huffman LZ77/RLE
/// deflate (~15-25x smaller than uncompressed PNGs while staying <2 ms).
pub(crate) fn encode_png_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    let row_len = (w as usize) * 3;
    let stride = 1 + row_len;
    let raw_len = (h as usize) * stride;
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..(h as usize) {
        // PNG Filter Type 1 (Sub): flat/gradient rows collapse into long runs of 0x00!
        raw.push(1u8);
        let off = y * row_len;
        let row = &rgb[off..off + row_len];
        for x in 0..row_len {
            let left = if x >= 3 { row[x - 3] } else { 0 };
            raw.push(row[x].wrapping_sub(left));
        }
    }

    let mut bw = BitWriter::new(raw_len / 6 + 64);
    bw.out.push(0x78); // zlib CMF
    bw.out.push(0x01); // zlib FLG (0x7801 % 31 == 0)
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    let n = raw.len();
    let mut i = 0usize;
    while i < n {
        // Check 3 ultra-fast candidate distances: 1 (RLE), 3 (RGB pixel repeat), stride (prev scanline)
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let max_len = (n - i).min(258);
        if max_len >= 3 {
            let b0 = raw[i];
            for &dist in &[1usize, 3usize, stride] {
                if dist <= i && dist <= 32768 && raw[i - dist] == b0 && raw[i - dist + 1] == raw[i + 1] && raw[i - dist + 2] == raw[i + 2] {
                    let mut l = 3usize;
                    let src = i - dist;
                    while l < max_len && raw[i + l] == raw[src + l] {
                        l += 1;
                    }
                    if l > best_len {
                        best_len = l;
                        best_dist = dist;
                        if best_len == max_len {
                            break;
                        }
                    }
                }
            }
        }
        if best_len >= 3 {
            bw.write_match(best_len, best_dist);
            i += best_len;
        } else {
            bw.write_fixed_lit(raw[i] as u16);
            i += 1;
        }
    }
    bw.write_fixed_lit(256); // End of block
    let mut zlib = bw.finish();
    let adler = adler32(&raw);
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type 2 = truecolor RGB
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String.
pub fn render_blueprint_svg_string(mesh: &PolyMesh, title: &str) -> Result<String, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot draw blueprint of empty mesh".into());
    }
    let inv = crate::invariants::MeshInvariants::compute(mesh);
    let bb = mesh.aabb();
    let center = bb.center();
    let sz = bb.size();
    let radius = (sz.len() * 0.5).max(1e-4);

    // Collect crisp feature edges (dihedral > 22 deg or boundary)
    let face_normals: Vec<Vec3> = (0..mesh.faces.len()).map(|fi| mesh.face_normal(fi)).collect();
    let mut edge_map: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(mesh.faces.len() * 2);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                edge_map.entry(edge_key(u, v)).or_default().push(fi);
            }
        }
    }
    let cos_thresh = 22.0f64.to_radians().cos();
    let mut feature_edges: Vec<(Vec3, Vec3)> = Vec::new();
    for ((u, v), inc) in edge_map {
        if inc.len() != 2 || face_normals[inc[0]].dot(face_normals[inc[1]]) < cos_thresh {
            feature_edges.push((mesh.verts[u], mesh.verts[v]));
        }
    }

    let w = 1200.0f64;
    let h = 900.0f64;
    let mut svg = String::with_capacity(feature_edges.len() * 140 + 4096);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="1200" height="900">
<rect width="{w}" height="{h}" fill="#f8fafc"/>
<rect x="20" y="20" width="1160" height="860" fill="none" stroke="#1e293b" stroke-width="2"/>
<line x1="600" y1="20" x2="600" y2="880" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<line x1="20" y1="450" x2="1180" y2="450" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<defs><marker id="arr" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/></marker></defs>
"##
    ));

    let views: [(&str, OrthoCam, (f64, f64, f64, f64), Option<(f64, f64)>); 4] = [
        ("FRONT (X-Z)", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (20.0, 20.0, 580.0, 430.0), Some((sz.x, sz.z))),
        ("RIGHT (Y-Z)", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (600.0, 20.0, 580.0, 430.0), Some((sz.y, sz.z))),
        ("TOP (X-Y)", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (20.0, 450.0, 580.0, 430.0), Some((sz.x, sz.y))),
        ("ISOMETRIC 3/4", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), (600.0, 450.0, 580.0, 340.0), None),
    ];

    for (label, cam, (vx, vy, vw, vh), dims) in &views {
        let scale = 0.34 * vw.min(*vh) / radius;
        let cx = vx + 0.5 * vw;
        let cy = vy + 0.5 * vh;

        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-family="ui-monospace, Menlo, monospace" font-size="13" font-weight="700" fill="#475569">{label}</text>"##,
            vx + 16.0,
            vy + 26.0
        ));
        svg.push('\n');

        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        svg.push_str(r##"<g stroke="#0f172a" stroke-width="1.35" stroke-linecap="round">"##);
        for &(a, b) in &feature_edges {
            let da = a - center;
            let db = b - center;
            let x0 = cx + da.dot(cam.right) * scale;
            let y0 = cy - da.dot(cam.up) * scale;
            let x1 = cx + db.dot(cam.right) * scale;
            let y1 = cy - db.dot(cam.up) * scale;
            min_x = min_x.min(x0).min(x1);
            max_x = max_x.max(x0).max(x1);
            min_y = min_y.min(y0).min(y1);
            max_y = max_y.max(y0).max(y1);
            if (x1 - x0).hypot(y1 - y0) > 0.3 {
                svg.push_str(&format!(
                    r#"<line x1="{x0:.2}" y1="{y0:.2}" x2="{x1:.2}" y2="{y1:.2}"/>"#
                ));
            }
        }
        svg.push_str("</g>\n");

        // Automatic engineering dimension callouts on orthographic views
        if let Some((dim_h, dim_v)) = dims {
            if min_x.is_finite() {
                let dy = max_y + 24.0;
                svg.push_str(&format!(
                    r##"<g stroke="#2563eb" stroke-width="1.1" fill="#2563eb" font-family="ui-monospace, Menlo, monospace" font-size="12">
<line x1="{min_x:.1}" y1="{max_y:.1}" x2="{min_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{max_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{min_x:.1}" y1="{dy:.1}" x2="{max_x:.1}" y2="{dy:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" text-anchor="middle" stroke="none">{dim_h:.3} m</text>
"##,
                    dy + 5.0, dy + 5.0, 0.5 * (min_x + max_x), dy + 16.0
                ));
                let dx = max_x + 24.0;
                svg.push_str(&format!(
                    r##"<line x1="{max_x:.1}" y1="{min_y:.1}" x2="{:.1}" y2="{min_y:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{:.1}" y2="{max_y:.1}" stroke-opacity="0.45"/>
<line x1="{dx:.1}" y1="{min_y:.1}" x2="{dx:.1}" y2="{max_y:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" stroke="none">{dim_v:.3} m</text>
</g>
"##,
                    dx + 5.0, dx + 5.0, dx + 8.0, 0.5 * (min_y + max_y) + 4.0
                ));
            }
        }
    }

    // ISO Engineering Title Block
    let wt_str = if inv.watertight && inv.non_manifold_edges == 0 { "WATERTIGHT (NM=0)" } else { "NON-MANIFOLD" };
    let esc_title = title.replace('&', "&amp;").replace('<', "&lt;");
    svg.push_str(&format!(
        r##"<g font-family="ui-monospace, Menlo, monospace">
<rect x="615" y="795" width="555" height="75" fill="#ffffff" stroke="#1e293b" stroke-width="1.5"/>
<line x1="615" y1="825" x2="1170" y2="825" stroke="#1e293b" stroke-width="1"/>
<line x1="900" y1="825" x2="900" y2="870" stroke="#1e293b" stroke-width="1"/>
<text x="628" y="815" font-size="14" font-weight="700" fill="#0f172a">PART: {esc_title}</text>
<text x="1158" y="815" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">FORMA v0.4 CAD</text>
<text x="628" y="844" font-size="11" fill="#334155">SIZE: {:.3} x {:.3} x {:.3} m</text>
<text x="628" y="861" font-size="11" fill="#334155">VOL:  {:.4} m^3  |  GENUS: {}</text>
<text x="912" y="844" font-size="11" fill="#334155">MESH: V={} F={}</text>
<text x="912" y="861" font-size="11" font-weight="700" fill="#059669">{wt_str}</text>
</g>
</svg>
"##,
        sz.x, sz.y, sz.z, inv.volume, inv.genus, inv.verts, inv.faces
    ));
    Ok(svg)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk.
pub fn write_blueprint_svg(mesh: &PolyMesh, title: &str, path: &Path) -> Result<(), String> {
    let svg = render_blueprint_svg_string(mesh, title)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut bw = BufWriter::new(f);
    bw.write_all(svg.as_bytes()).map_err(|e| e.to_string())?;
    bw.flush().map_err(|e| e.to_string())
}

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}
