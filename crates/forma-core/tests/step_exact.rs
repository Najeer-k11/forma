//! Exact-geometry STEP export: surfaces survive primitives, transforms and booleans, and the
//! writer emits analytic / B-spline faces (validated externally against OpenCascade; these tests
//! pin the structure so regressions are caught without a CAD kernel).

use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cylinder, make_loft_ex, make_sphere, make_torus};
use forma_core::step_brep::write_step_brep;
use forma_core::surface::Surface;

fn step_text(m: &forma_core::PolyMesh) -> (String, forma_core::step_brep::StepReport) {
    let (bytes, rep) = write_step_brep(m, "t").expect("exact STEP export should succeed");
    (String::from_utf8(bytes).unwrap(), rep)
}

fn count(s: &str, needle: &str) -> usize {
    s.matches(needle).count()
}

#[test]
fn cylinder_exports_two_half_cylinders_two_planes_and_circles() {
    let (s, rep) = step_text(&make_cylinder(1.0, 2.0, 32, 1));
    assert_eq!(count(&s, "ADVANCED_FACE"), 4);
    assert_eq!(
        count(&s, "CYLINDRICAL_SURFACE"),
        1,
        "both halves share one surface entity"
    );
    assert_eq!(rep.faces.get("cylinder"), Some(&2));
    assert_eq!(rep.faces.get("plane"), Some(&2));
    assert_eq!(rep.edges.get("circle"), Some(&4));
    assert_eq!(rep.edges.get("line"), Some(&2), "seams are exact rulings");
    assert_eq!(rep.solids, 1);
}

#[test]
fn hex_prism_stays_faceted() {
    let (s, rep) = step_text(&make_cylinder(1.0, 1.0, 6, 1));
    assert_eq!(count(&s, "CYLINDRICAL_SURFACE"), 0);
    assert_eq!(rep.faces.get("plane"), Some(&8));
}

#[test]
fn surfaces_survive_rotation_translation_and_booleans() {
    let mut tool = make_cylinder(0.4, 3.0, 32, 2);
    tool.rotate_deg(0.0, 90.0, 0.0);
    tool.translate(Vec3::new(0.0, 0.2, 0.0));
    let plate = make_box(4.0, 3.0, 1.0, 1);
    let m = boolean_op(&plate, &tool, BoolOp::Difference, None, 3).unwrap();
    assert!(m
        .faces
        .iter()
        .any(|f| matches!(f.surf.as_deref(), Some(Surface::Cylinder { .. }))));
    let (_, rep) = step_text(&m);
    assert!(rep.faces.get("cylinder").copied().unwrap_or(0) >= 2);
    assert_eq!(rep.demoted_facets, 0);
}

#[test]
fn non_uniform_scale_drops_cylinder_but_axis_scale_keeps_it() {
    let mut a = make_cylinder(1.0, 1.0, 32, 1);
    a.scale(Vec3::new(2.0, 1.0, 1.0));
    assert!(
        a.faces.iter().all(|f| f.surf.is_none()),
        "elliptic section is no longer a cylinder"
    );
    let mut b = make_cylinder(1.0, 1.0, 32, 1);
    b.scale(Vec3::new(1.5, 1.5, 3.0));
    let (_, rep) = step_text(&b);
    assert_eq!(rep.faces.get("cylinder"), Some(&2));
}

#[test]
fn moved_vertices_are_demoted_not_trusted() {
    let mut m = make_cylinder(1.0, 1.0, 32, 1);
    // push one side vertex well off the cylinder without updating the surface
    let vi = m.faces.iter().find(|f| f.surf.is_some()).unwrap().verts[0];
    m.verts[vi].x *= 1.3;
    let (_, rep) = step_text(&m);
    assert!(rep.demoted_facets > 0);
}

#[test]
fn sphere_and_torus_are_exact() {
    let (s, _) = step_text(&make_sphere(1.0, 32, 16, 1));
    assert_eq!(count(&s, "SPHERICAL_SURFACE"), 1);
    let (s, rep) = step_text(&make_torus(2.0, 0.5, 32, 16, 1));
    assert_eq!(count(&s, "TOROIDAL_SURFACE"), 1);
    assert_eq!(
        rep.faces.get("torus"),
        Some(&4),
        "torus split into 2x2 non-wrapping patches"
    );
}

#[test]
fn smooth_loft_is_a_bspline_surface_containing_its_mesh() {
    let circle = |r: f64| -> Vec<(f64, f64)> {
        (0..24)
            .map(|i| {
                let a = std::f64::consts::TAU * i as f64 / 24.0;
                (r * a.cos(), r * a.sin())
            })
            .collect()
    };
    let secs = vec![
        (0.0, circle(0.6)),
        (0.7, circle(1.0)),
        (1.5, circle(0.5)),
        (2.2, circle(0.7)),
    ];
    let m = make_loft_ex(&secs, 32, true, 1).unwrap();
    let surf = m
        .faces
        .iter()
        .find_map(|f| f.surf.clone())
        .expect("loft wall carries a surface");
    let Surface::BSpline(b) = &*surf else {
        panic!("expected B-spline")
    };
    assert_eq!((b.deg_u, b.deg_v), (3, 3));
    for f in m.faces.iter().filter(|f| f.surf.is_some()) {
        for &v in &f.verts {
            assert!(
                surf.distance(m.verts[v]) < 1e-7,
                "mesh vertex off the NURBS surface"
            );
        }
    }
    let (s, rep) = step_text(&m);
    assert!(count(&s, "B_SPLINE_SURFACE_WITH_KNOTS") == 1);
    assert_eq!(
        rep.faces.get("bspline"),
        Some(&2),
        "closed surface split at a seam"
    );
}
