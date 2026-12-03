//! forma-lang: Dual notation parsers/evaluators for empirical LLM ablation.
//!
//! - Candidate A (`pipeline` / Forma-Pipe): In-distribution declarative/pipeline dialect
//!   (`name = prim(...) | op(...)`) with named keyword arguments and semantic selectors.
//! - Candidate B (`compact` / Forma-DSL): Compact EBNF-specified positional line-oriented DSL
//!   (`box f 4 2 .4` / `sub f cyl .5 1 @ ...`).

pub mod compact;
pub mod pipeline;

use forma_core::{Observation, Scene};
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    Pipe,
    Compact,
}

impl Dialect {
    pub fn parse_name(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "pipe" | "forma-pipe" | "a" | "default" => Ok(Self::Pipe),
            "compact" | "dsl" | "forma-dsl" | "b" => Ok(Self::Compact),
            _ => Err(format!("unknown dialect '{s}' (use 'pipe' or 'compact')")),
        }
    }
}

/// Evaluate a script in the chosen dialect against a Scene, returning a compact Observation.
/// On any error, the Scene is automatically rolled back to its pre-eval state (transactional!).
pub fn eval_script(scene: &mut Scene, dialect: Dialect, src: &str) -> Result<Observation, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();
    let prev = {
        let mut map = BTreeMap::new();
        for name in scene.part_names() {
            if let Ok(m) = scene.get_part(&name) {
                map.insert(name, forma_core::MeshInvariants::compute(m));
            }
        }
        map
    };
    scene.take_notes();
    scene.take_warnings();
    scene.push_undo();
    let res = match dialect {
        Dialect::Pipe => pipeline::eval_pipe(scene, src),
        Dialect::Compact => compact::eval_compact(scene, src),
    };
    match res {
        Ok(()) => {
            #[cfg(not(target_arch = "wasm32"))]
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            #[cfg(target_arch = "wasm32")]
            let ms = 0.0;
            Ok(scene.observe(ms, Some(&prev)))
        }
        Err(err) => {
            let _ = scene.undo();
            Err(err)
        }
    }
}

/// Formal GBNF grammar for zero-syntax-error constrained decoding (llama.cpp / XGrammar / vLLM).
pub const SPEC_PIPE_GBNF: &str = include_str!("../../../grammar/forma_pipe.gbnf");

/// Concise system prompt spec for Candidate A (Forma-Pipe), ~355 o200k tokens.
/// Keeps core MCP schema strictly <800 tokens; advanced Tier-1 domains load on-demand via `spec_topic`.
pub const SPEC_PIPE: &str = r#"Forma-Pipe (Z-up meters, watertight 3D):
`name = expr | op | op` (multi-line `|`, math `+ - * / sqrt sin cos pi`, last assigned part exports).
Primitives (`at=(x,y,z)` or `[(x,y,z),...]`; `z0=Z` sets bottom):
- `box(sx,sy,sz, at=, z0=)` | `cyl(r,h, segs=32, axis=z, at=, z0=)` (`segs=6`: verts k*60deg)
- `cone(r0,r1,h)` | `sphere(r)` | `torus(R,r)` | `revolve([(r,z),...], segs=32)` (auto-closes r=0)
- `arc_tube(center=(x,y,z), rx=, rz=, start=-90, end=90, r=0.08)` | `tube([(x,y,z),...], r=0.08)`
- `extrude2d([(x,y),...], z0, z1, holes=)` | `pipe(ro,ri,h)` | `loft([(z,[(x,y),...]),...], smooth=false)` (smooth=true: cubic NURBS through sections) | `thread(r0,r1,pitch,turns)`
Ops (`|` or `op(m,...)`; `add`/`cut` take `at=(x,y,z)` or `[...]`):
- `add(b, at=)` | `cut(b, at=)` | `intersect(b)` | `mirror(x|y|z)` | `array(n,step)` | `radial(n,r=,axis=z)` | `shell(t, open_top=true)` | `subsurf(levels=1, crease=false)`
- `bevel(edges, w, segs=1)` (vertical|top_rim|bottom_rim|outer_rim|sharp|all) | `extrude(faces, d)` | `inset(faces, amt, depth=0)`
- `move(x,y,z)` | `rot(rx,ry,rz)` | `scale(sx,sy,sz)` | `align(x|y|z, min|center|max, val)` | `on(base)` | `align_z0(z)`
- `mat(name, color=(r,g,b), metallic=0.1, roughness=0.5)` | `color(r,g,b)` | `clearance(a,b)` | `section(p,z)`
`group(a, b, ...)` intentional multi-part assembly (no boolean). `add` must touch: disjoint operands error in strict.
More: `inspect(topic="deform|curves|uv|remesh|scene|landscape")`"#;

/// Progressive on-demand Tier-1 domain specs (paid 0 tokens unless requested!).
pub fn spec_topic(topic: &str) -> Result<&'static str, String> {
    match topic.trim().to_lowercase().as_str() {
        "deform" => Ok(
            "Forma-Pipe // Deform & Solidify:\n\
             - `solidify(t, offset=-1.0, open_top=false)` — true vertex-normal offset shell (safe on concave/curved shapes)\n\
             - `deform(\"bend\"|\"twist\"|\"taper\", axis=x|y|z, angle=45, factor=0.5, subdivs=0)` — auto-subdivides & deforms\n\
             - `deform(\"curve\", path=[(x,y,z),...], axis=x|y|z)` — parallel-transport curve warp (accepts `bezier()`/`nurbs()`)\n\
             - `deform(\"lattice\", corners=[8 Vec3 points])` — trilinear 3D FFD cage"
        ),
        "curves" => Ok(
            "Forma-Pipe // Curves & Sketch Holes:\n\
             - `bezier([(x,y,z),...], segs=24)` -> returns 3D path list for `tube()`, `sweep()`, `deform(\"curve\")`\n\
             - `nurbs([(x,y,z),...], degree=3, segs=32, weights=)` -> clamped Cox-de Boor NURBS 3D path\n\
             - `extrude2d(outer, z0, z1, holes=[[(x,y),...], ...])` -> watertight extrusion with inner holes (no booleans)\n\
             - `sweep(profile2d, path3d, scale_end=1.0, twist=0.0, closed=false)` -> tapered/twisted 3D rail sweep"
        ),
        "uv" | "normals" => Ok(
            "Forma-Pipe // Smooth Normals & LSCM UVs:\n\
             - `smooth(angle=35, weighted=true)` / `flat()` — auto-smooth & area/angle-weighted normals in GLB\n\
             - `unwrap(angle=45, margin=0.01)` — pure-Rust LSCM conformal UV unwrap + MaxRects atlas pack into [0,1]^2\n\
             - `decimate(ratio=0.5, faces=)` — Link-Condition QEM LOD reduction keeping WT=ok NM=0"
        ),
        "remesh" => Ok(
            "Forma-Pipe // Remesh, Bisect & Import:\n\
             - `remesh(voxel_size=0.08)` — pure-Rust Surface Nets voxel remesh (heals dirty/multi-shell meshes to watertight)\n\
             - `bisect(normal=(0,0,1), offset=0.0, clear_inner=false)` — exact watertight half-space plane cut + planar cap\n\
             - `load(\"path.glb|obj|stl\")` — import external 3D asset (or uploaded key in forma-server)"
        ),
        "scene" => Ok(
            "Forma-Pipe // Multi-Object glTF Scene Graph:\n\
             - Pass `scene: true` to MCP `export` or `--scene` to `forma eval --out scene.glb` to export all named parts as separate glTF 2.0 nodes with shared Arc<PolyMesh> instancing."
        ),
        "landscape" | "terrain" => Ok(
            "Forma-Pipe // Landscapes & Scattering:\n\
             - `terrain(w, d, h, res=160, seed=1, octaves=6, gain=0.5, ridged=0.6, feature=, sharp=1.6, edge=0.12, ramp=0, base=0.5, snow=0.62, rock_slope=38, shore=0, biomes=true)` — watertight fractal heightfield; faces tagged grass|rock|snow|shore|skirt|bottom (`ramp>0` raises far +Y side)\n\
             - `scatter(part, on=surface, n=50, seed=1, min_dist=0, max_slope=90, zmin=, zmax=, scale=(lo,hi), sink=0, tilt=0, yaw=true, region=(x0,y0,x1,y1), avoid=part|[parts])` — instances (origin = contact point) onto upward faces, no booleans\n\
             - `group(land, water, forest, ...)` — assembly for rendering/export\n\
             - CLI: `forma eval --hero --size 1600x900 --cam AZ,EL[,DIST] --target X,Y,Z --sun AZ,EL --fog 1 --render shot.png` — perspective beauty render (sun shadows, sky, fog); `--max-faces N` raises the per-part budget"
        ),
        other => Err(format!("unknown spec topic '{other}' (valid: deform, curves, uv, remesh, scene, landscape)")),
    }
}

/// Concise system prompt spec + EBNF for Candidate B (Forma-DSL), ~330 o200k tokens.
pub const SPEC_COMPACT: &str = r#"Forma-DSL (Z-up meters, watertight 3D line DSL; last modified part exports):
EBNF:
  stmt := 'new' ID prim | ('add'|'sub'|'int') ID (ID|prim) ['@' x y z (',' x y z)*] | mod | tx
  prim := 'box' sx sy sz [opts] | 'cyl' r h [segs] [ax] [opts] | 'cone' r0 r1 h [segs] [ax] [opts]
        | 'sph' r [opts] | 'tor' R r [opts] | 'rev' segs r0,z0 r1,z1 ...
        | 'arc' cx cy cz rx rz a0 a1 r [segs] | 'tube' r x0,y0,z0 ... | 'ext2' z0 z1 x0,y0 ...
  opts := ('@' x y z | 'z0' z | 'ax' x|y|z | 'rot' rx ry rz)*
  mod  := 'bev' ID vertical|top_rim|bottom_rim|outer_rim|sharp|all w [segs]
        | 'shl' ID t [open|closed] | 'ext' ID top|bottom|sides d | 'ins' ID top|bottom a [d]
        | 'subdiv' ID n | 'mov'|'rot'|'scl' ID a b c | 'z0' ID z | 'mir' ID x|y|z
  tx   := 'ckpt' ID | 'rb' ID | 'undo'
Notes: centered unless `@ x y z` or `z0 z`. `cyl` 6 segs vertices at k*60deg. `rev` auto-closes to r=0. `arc` is XZ ellipse (deg)."#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_issue_2_unknown_kwargs_and_clamp_warnings() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        // Unknown kwarg rejected
        let err = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1, foo=3)").unwrap_err();
        assert!(err.contains("unknown keyword argument 'foo'"), "err={err}");

        // Typo triggers "did you mean" suggestion
        let err2 = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1, widht=2)").unwrap_err();
        assert!(err2.contains("did you mean 'width'"), "err2={err2}");

        let err3 = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1) | bevel(vertical, 0.1, wdth=0.2)").unwrap_err();
        assert!(err3.contains("did you mean 'width'"), "err3={err3}");

        // Clamped segs emits WARN without failing valid geometry
        let obs = eval_script(
            &mut s,
            Dialect::Pipe,
            "p = loft([(0, [(-1,-1),(1,-1),(1,1),(-1,1)]), (2, [(-0.5,-0.5),(0.5,-0.5),(0.5,0.5),(-0.5,0.5)])], segs=200)",
        )
        .unwrap();
        assert!(obs.ok);
        assert!(
            obs.warnings.iter().any(|w| w.contains("loft: segs=200 clamped to 128")),
            "expected clamp warning, got {:?}",
            obs.warnings
        );
        assert!(obs.text.contains("WARN:"));
    }

    #[test]
    fn floating_union_is_rejected_in_strict_and_group_is_allowed() {
        // handle ends 1.4 cm outside the mug wall: union silently produced 2 shells before
        let src = "body = cyl(0.45, 1.0, segs=48, z0=0) | shell(0.05, open_top=true)\n\
                   handle = arc_tube(center=(0.47,0,0.5), rx=0.28, rz=0.3, start=-90, end=90, r=0.06)\n\
                   mug = body | add(handle)";
        let mut s = Scene::new();
        s.strict_manifold = true;
        let err = eval_script(&mut s, Dialect::Pipe, src).unwrap_err();
        assert!(err.contains("does not touch the base"), "err={err}");

        let mut s2 = Scene::new();
        let obs = eval_script(&mut s2, Dialect::Pipe, src).unwrap();
        assert!(obs.warnings.iter().any(|w| w.contains("does not touch the base")));

        // embedded handle merges fine
        let ok = src.replace("0.47,0,0.5", "0.42,0,0.5");
        let mut s3 = Scene::new();
        s3.strict_manifold = true;
        let obs = eval_script(&mut s3, Dialect::Pipe, &ok).unwrap();
        assert!(obs.ok && obs.parts["mug"].genus == 1);

        // intentional overlapping assembly is accepted by strict mode via group()
        let mut s4 = Scene::new();
        s4.strict_manifold = true;
        let obs = eval_script(&mut s4, Dialect::Pipe,
            "land = terrain(20, 20, 4, res=32)\ntree = cone(0.5, 0, 2, z0=-0.2)\nf = scatter(tree, on=land, n=20, min_dist=1.5)\nw = group(land, f)").unwrap();
        assert!(obs.ok, "{}", obs.text);
        assert!(obs.text.contains("assembly:"));
    }
}
