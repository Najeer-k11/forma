//! forma: Unix-composable headless 3D modeling CLI for LLM agents.
//!
//! Usage:
//!   forma eval [--dialect pipe|compact] [--strict] [--json] [--out FILE] [SCRIPT_FILE | -]
//!   forma spec [--dialect pipe|compact]
//!   forma version

use forma_core::Scene;
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{self, Command};

fn print_help() {
    println!(
        "forma 0.4.2 — ultra-fast, headless, watertight, LLM-native 3D modeling engine\n\
         \n\
         USAGE:\n\
           forma eval [--dialect pipe|compact] [--strict|--no-strict] [--json] [--out path.(glb|obj|stl|3mf|step|blend)] [--render preview.png] [--draw blueprint.svg] [file|-]\n\
           forma render [--size 512] --out preview.png [file|-]\n\
           forma render --hero [--size 1280x720] [--cam AZ,EL[,DIST]] [--target X,Y,Z] [--sun AZ,EL] [--fov DEG] [--fog F] [--ssaa N] [--no-shadows] [--max-faces N] --out shot.png [file|-]\n\
           forma draw --out blueprint.svg [file|-]\n\
           forma spec [--dialect pipe|compact] [--gbnf]\n\
           forma --help\n\
         \n\
         Reads modeling commands from file or stdin, runs automatic topological invariant checks,\n\
         emits compact spatial/topological diagnostics to stdout, and exports deterministically."
    );
}

fn export_with_blend_bridge(scene: &Scene, out: &PathBuf) -> Result<(), String> {
    let ext = out
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    if ext == "blend" {
        let tmp_glb = out.with_extension("tmp_forma.glb");
        scene.export(&tmp_glb, None).map_err(|e| e.to_string())?;
        let blender = std::env::var("BLENDER_BIN")
            .unwrap_or_else(|_| "/Applications/Blender.app/Contents/MacOS/Blender".into());
        let py = format!(
            "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); \
             bpy.ops.import_scene.gltf(filepath={:?}); \
             bpy.ops.wm.save_as_mainfile(filepath={:?})",
            tmp_glb.to_string_lossy(),
            out.to_string_lossy()
        );
        let status = Command::new(&blender)
            .args(["--background", "--factory-startup", "--python-expr", &py])
            .output()
            .map_err(|e| format!("failed to invoke blender bridge ({blender}): {e}"))?;
        let _ = std::fs::remove_file(&tmp_glb);
        if !status.status.success() {
            return Err(format!(
                "blender .blend bridge failed: {}",
                String::from_utf8_lossy(&status.stderr)
            ));
        }
        Ok(())
    } else if ext == "step" || ext == "stp" {
        let mesh = scene.merged_mesh(None).map_err(|e| e.to_string())?;
        let (bytes, report) = forma_core::export::write_step_bytes_report(&mesh)?;
        std::fs::write(out, bytes).map_err(|e| format!("write {}: {e}", out.display()))?;
        eprintln!("{report}");
        Ok(())
    } else {
        scene.export(out, None).map(|_| ()).map_err(|e| e.to_string())
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "version" | "--version" | "-V" => {
            println!("forma 0.4.2");
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                if (args[i] == "--dialect" || args[i] == "-d") && i + 1 < args.len() {
                    dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    });
                    i += 2;
                } else if (args[i] == "--topic" || args[i] == "-t") && i + 1 < args.len() {
                    topic = Some(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--gbnf" {
                    gbnf = true;
                    i += 1;
                } else if !args[i].starts_with('-') && topic.is_none() {
                    topic = Some(args[i].clone());
                    i += 1;
                } else {
                    i += 1;
                }
            }
            if let Some(t) = topic {
                match spec_topic(&t) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    }
                }
            } else if gbnf {
                println!("{SPEC_PIPE_GBNF}");
            } else {
                println!(
                    "{}",
                    match dialect {
                        Dialect::Pipe => SPEC_PIPE,
                        Dialect::Compact => SPEC_COMPACT,
                    }
                );
            }
            return;
        }
        "eval" | "render" | "draw" => {}
        other => {
            eprintln!("ERR: unknown subcommand '{other}'. Run `forma --help`.");
            process::exit(2);
        }
    }

    let is_render_cmd = args[0] == "render";
    let is_draw_cmd = args[0] == "draw";
    let mut dialect = Dialect::Pipe;
    let mut strict = true;
    let mut as_json = false;
    let mut export_scene = false;
    let mut out_path: Option<PathBuf> = None;
    let mut render_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut render_size: usize = 512;
    let mut hero = false;
    let mut max_faces: Option<usize> = None;
    let mut hero_opts = forma_core::render_hero::HeroOptions::default();
    let mut size_wh: Option<(usize, usize)> = None;
    let parse_nums = |flag: &str, v: &str, min: usize, max: usize| -> Vec<f64> {
        let nums: Vec<f64> = v.split(',').map(|t| t.trim().parse::<f64>()).collect::<Result<_, _>>().unwrap_or_else(|_| {
            eprintln!("ERR: {flag} expects comma-separated numbers, got '{v}'");
            process::exit(2);
        });
        if nums.len() < min || nums.len() > max {
            eprintln!("ERR: {flag} expects {min}..{max} numbers, got '{v}'");
            process::exit(2);
        }
        nums
    };
    let mut in_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dialect" | "-d" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                }
                dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--out" | "-o" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                }
                if is_render_cmd {
                    render_path = Some(PathBuf::from(&args[i + 1]));
                } else if is_draw_cmd {
                    draw_path = Some(PathBuf::from(&args[i + 1]));
                } else {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                }
                i += 2;
            }
            "--render" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --render requires PNG path");
                    process::exit(2);
                }
                render_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--draw" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --draw requires SVG path");
                    process::exit(2);
                }
                draw_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--size" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                }
                let v = &args[i + 1];
                if let Some((a, b)) = v.split_once('x') {
                    match (a.parse::<usize>(), b.parse::<usize>()) {
                        (Ok(w), Ok(h)) => size_wh = Some((w, h)),
                        _ => {
                            eprintln!("ERR: --size expects N or WxH, got '{v}'");
                            process::exit(2);
                        }
                    }
                } else {
                    render_size = v.parse().unwrap_or(512);
                }
                i += 2;
            }
            "--max-faces" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --max-faces requires an integer");
                    process::exit(2);
                }
                max_faces = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: --max-faces expects an integer");
                    process::exit(2);
                }));
                i += 2;
            }
            "--hero" => {
                hero = true;
                i += 1;
            }
            "--no-shadows" => {
                hero_opts.shadows = false;
                i += 1;
            }
            flag @ ("--cam" | "--sun" | "--target" | "--fov" | "--fog" | "--ssaa" | "--exposure") => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: {flag} requires a value");
                    process::exit(2);
                }
                let v = &args[i + 1];
                match flag {
                    "--cam" => {
                        let n = parse_nums(flag, v, 2, 3);
                        hero_opts.cam_az = n[0];
                        hero_opts.cam_el = n[1];
                        if n.len() == 3 {
                            hero_opts.dist = n[2];
                        }
                    }
                    "--sun" => {
                        let n = parse_nums(flag, v, 2, 2);
                        hero_opts.sun_az = n[0];
                        hero_opts.sun_el = n[1];
                    }
                    "--target" => {
                        let n = parse_nums(flag, v, 3, 3);
                        hero_opts.target = Some(forma_core::math::Vec3::new(n[0], n[1], n[2]));
                    }
                    "--fov" => hero_opts.fov = parse_nums(flag, v, 1, 1)[0],
                    "--fog" => hero_opts.fog = parse_nums(flag, v, 1, 1)[0],
                    "--exposure" => hero_opts.exposure = parse_nums(flag, v, 1, 1)[0],
                    _ => hero_opts.ssaa = parse_nums(flag, v, 1, 1)[0] as usize,
                }
                hero = true;
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            arg => {
                in_file = Some(arg.to_string());
                i += 1;
            }
        }
    }

    let src = match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                eprintln!("ERR: stdin read failed: {e}");
                process::exit(1);
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERR: cannot read '{path}': {e}");
                process::exit(1);
            }
        },
    };

    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    if let Some(mf) = max_faces {
        scene.max_faces_per_part = mf.min(5_000_000);
    }

    match eval_script(&mut scene, dialect, &src) {
        Ok(obs) => {
            if let Some(ref out) = out_path {
                if export_scene {
                    match scene.export_scene_glb_bytes(true) {
                        Ok(bytes) => {
                            if let Err(e) = std::fs::write(out, bytes) {
                                eprintln!("ERR: scene export failed: {e}");
                                process::exit(1);
                            }
                        }
                        Err(e) => {
                            eprintln!("ERR: scene export failed: {e}");
                            process::exit(1);
                        }
                    }
                } else if let Err(e) = export_with_blend_bridge(&scene, out) {
                    eprintln!("ERR: export failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(png) = render_path.as_ref().filter(|_| hero) {
                if let Some((w, h)) = size_wh {
                    hero_opts.width = w;
                    hero_opts.height = h;
                } else if render_size != 512 {
                    hero_opts.width = render_size;
                    hero_opts.height = render_size * 9 / 16;
                }
                if let Err(e) = scene.render_hero(png, None, &hero_opts) {
                    eprintln!("ERR: hero render failed: {e}");
                    process::exit(1);
                }
            } else if let Some(ref png) = render_path {
                let render_size = size_wh.map(|(w, h)| w.max(h)).unwrap_or(render_size);
                if let Err(e) = scene.render_preview(png, None, render_size) {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref svg) = draw_path {
                if let Err(e) = scene.export_blueprint_svg(svg, None) {
                    eprintln!("ERR: draw failed: {e}");
                    process::exit(1);
                }
            }
            if as_json {
                println!("{}", serde_json::to_string(&obs).unwrap());
            } else {
                println!("{}", obs.text);
            }
            if strict && !obs.ok {
                process::exit(3);
            }
        }
        Err(e) => {
            if as_json {
                println!("{}", serde_json::json!({ "ok": false, "error": e }));
            } else {
                eprintln!("ERR: {e}");
            }
            process::exit(1);
        }
    }
}
