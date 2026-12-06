//! Native 60 FPS plugin viewport overlay renderer, floating playback bar, 2D projected labels,
//! and lockstep `motion.study` GPU occurrence synchronization (`viewport@0.1`, RFC 0015 §3).

use crate::SolveApp;
use crate::gpu::{GpuScene, MotionRows, Motions, Palette, SceneSlot, UNMOVED_SLOT};
use crate::ui_kit::{BackingTooltipExt as _, Container, Slider, Surface};
use crate::viewport::Proj;
use egui::{Align2, Color32, FontId, Rect, Sense, Stroke, pos2, vec2};
use serde_json::json;
use solidcraft_engine::doc::{IDENTITY, Mat, mat_inverse, mat_mul, world_body_paths};
use solidcraft_engine::plugin::viewport::{ColorRole, Layer, LineStyle, MotionStudySync, Paint, Primitive, Timeline};
use solidcraft_kernel::api::record::Vec3;
use solidcraft_theme::Tokens;
use solidcraft_viewport_gpu::plugin_tube::{
    DEFAULT_TUBE_SIDES, FINE_TUBE_SIDES, StrokeStyle, TubeOptions, blend_rigid_mat, emit_mesh_overlay, emit_point_set, emit_polyline,
    emit_tube_and_centerline, interpolate_polyline_sequence,
};
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Speed presets offered on the floating timeline bar.
const SPEEDS: &[(f32, &str)] = &[(0.1, "0.1×"), (0.25, "0.25×"), (0.5, "0.5×"), (1.0, "1×"), (2.0, "2×"), (4.0, "4×")];
/// Visual thread-radius boost presets for fine primitives (`radius_mm < 1.0 mm`).
const BOOSTS: &[(f32, &str)] = &[(1.0, "1×"), (2.0, "2×"), (4.0, "4×"), (8.0, "8×")];
/// Maximum cached integer steps per synced motion study to bound memory.
const MAX_CACHED_STEPS: usize = 256;
/// Maximum wall-clock step per frame so tab switches never jump wildly.
const MAX_DT_SECONDS: f64 = 0.05;

/// Cached `motion.study` poses evaluated lazily on scratch copies (zero document dirtying / undo).
#[derive(Default)]
struct MotionSyncCache {
    doc_ptr: usize,
    world_ptr: usize,
    study_id: u64,
    study_name: String,
    base_transforms: HashMap<u64, Mat>,
    body_paths: Vec<Vec<u64>>,
    step_poses: BTreeMap<u32, BTreeMap<u64, Mat>>,
    last_step_bits: Option<u32>,
    last_motions: Motions,
}

impl MotionSyncCache {
    fn clear(&mut self) {
        self.doc_ptr = 0;
        self.world_ptr = 0;
        self.study_id = 0;
        self.study_name.clear();
        self.base_transforms.clear();
        self.body_paths.clear();
        self.step_poses.clear();
        self.last_step_bits = None;
        self.last_motions = Motions::default();
    }
}

/// Per-window playback and GPU cache state for `viewport@0.1` plugin overlays.
pub(crate) struct State {
    pub playing: bool,
    pub time: f32,
    pub speed: f32,
    pub looping: bool,
    pub thread_boost: f32,
    last_tick_now: Option<f64>,
    last_timeline_revision: u64,
    last_build_key: u64,
    scratch_points: Vec<[f32; 3]>,
    scratch_scalars: Vec<f32>,
    motion_cache: MotionSyncCache,
}

impl Default for State {
    fn default() -> Self {
        Self {
            playing: false,
            time: 0.0,
            speed: 1.0,
            looping: true,
            thread_boost: 1.0,
            last_tick_now: None,
            last_timeline_revision: 0,
            last_build_key: 0,
            scratch_points: Vec::new(),
            scratch_scalars: Vec::new(),
            motion_cache: MotionSyncCache::default(),
        }
    }
}

/// Resolve a semantic [`ColorRole`] against the active theme tokens.
pub(crate) fn role_color(role: ColorRole, t: Tokens) -> Color32 {
    match role {
        ColorRole::Accent => t.accent,
        ColorRole::AccentMuted => t.accent_soft,
        ColorRole::Ok => t.agent_ok,
        ColorRole::Warn => t.warning,
        ColorRole::Danger => t.error,
        ColorRole::Neutral => t.text,
        ColorRole::ScalarRamp => t.accent,
    }
}

/// Resolve a [`Paint`] to sRGB RGBA bytes and whether scalar-ramp shading is requested.
fn resolve_paint(paint: Paint, t: Tokens) -> ([u8; 4], bool) {
    match paint {
        Paint::Rgba(packed) => {
            ([((packed >> 24) & 0xFF) as u8, ((packed >> 16) & 0xFF) as u8, ((packed >> 8) & 0xFF) as u8, (packed & 0xFF) as u8], false)
        }
        Paint::Role(ColorRole::ScalarRamp) => {
            let c = t.accent;
            ([c.r(), c.g(), c.b(), 255], true)
        }
        Paint::Role(role) => {
            let c = role_color(role, t);
            ([c.r(), c.g(), c.b(), c.a()], false)
        }
    }
}

/// Advance playback wall-clock time and synchronize timeline defaults when a plugin updates its timeline.
pub(crate) fn tick(app: &mut SolveApp, ctx: &egui::Context) {
    let rev = app.session.plugin_state.viewport_revision;
    let tl_meta = app.session.plugin_viewport_timeline().map(|(_, tl)| (tl.duration, tl.looping, tl.default_speed));

    let Some((duration, default_looping, default_speed)) = tl_meta else {
        app.plugin_viewport.playing = false;
        app.plugin_viewport.last_tick_now = None;
        app.plugin_viewport.motion_cache.clear();
        return;
    };

    if app.plugin_viewport.last_timeline_revision != rev {
        app.plugin_viewport.last_timeline_revision = rev;
        app.plugin_viewport.looping = default_looping;
        if default_speed.is_finite() && default_speed > 0.0 {
            app.plugin_viewport.speed = default_speed;
        }
        app.plugin_viewport.time = app.plugin_viewport.time.clamp(0.0, duration.max(0.0));
    }

    if app.plugin_viewport.playing && duration > 0.0 {
        let now = app.now;
        if let Some(prev) = app.plugin_viewport.last_tick_now {
            let dt = (now - prev).clamp(0.0, MAX_DT_SECONDS) as f32;
            let mut next_t = app.plugin_viewport.time + dt * app.plugin_viewport.speed;
            if next_t > duration {
                if app.plugin_viewport.looping {
                    next_t %= duration;
                } else {
                    next_t = duration;
                    app.plugin_viewport.playing = false;
                }
            }
            app.plugin_viewport.time = next_t.clamp(0.0, duration);
        }
        app.plugin_viewport.last_tick_now = Some(now);
        ctx.request_repaint();
    } else {
        app.plugin_viewport.last_tick_now = None;
    }
}

fn scene_cache_key(app: &SolveApp, t: Tokens) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    app.session.plugin_state.viewport_revision.hash(&mut h);
    // Quantize playback time at 1/10000th unit so identical paused frames hit the cache.
    let q_time = (app.plugin_viewport.time * 10_000.0).round() as i64;
    q_time.hash(&mut h);
    app.plugin_viewport.thread_boost.to_bits().hash(&mut h);
    // Re-tint semantic roles if the user switches themes.
    t.accent.to_array().hash(&mut h);
    t.text.to_array().hash(&mut h);
    t.warning.to_array().hash(&mut h);
    t.error.to_array().hash(&mut h);
    h.finish() | 1
}

/// Build or reuse the `viewport@0.1` plugin overlay [`GpuScene`] in `plugin_slot`, returning
/// `Some((key, slot))` when any visible plugin geometry exists. Never touches the static CAD scene.
pub(crate) fn prepare_scene(app: &mut SolveApp, plugin_slot: &SceneSlot, plugin_key: &mut u64) -> Option<(u64, SceneSlot)> {
    let has_visible_layers = app.session.plugin_viewport_layers().iter().any(|(_, l)| l.visible && !l.primitives.is_empty());
    if !has_visible_layers {
        *plugin_key = 0;
        app.plugin_viewport.last_build_key = 0;
        if let Ok(mut guard) = plugin_slot.lock() {
            *guard = None;
        }
        return None;
    }

    let tokens = Tokens::get();
    let key = scene_cache_key(app, tokens);
    if key == *plugin_key && key == app.plugin_viewport.last_build_key {
        return Some((key, plugin_slot.clone()));
    }

    let t_now = app.plugin_viewport.time;
    let boost = app.plugin_viewport.thread_boost.clamp(1.0, 8.0);
    // Scale point-set cross radius gently with camera half-height so markers stay visible at any zoom.
    let marker_world_r = (app.cam.half_height() as f32 * 0.012).clamp(0.25, 25.0);

    let mut scene = GpuScene::default();
    let mut palette = Palette::default();

    // Clone layer references out via indices to keep borrow checker happy with scratch buffers.
    let layers: Vec<Layer> = app.session.plugin_viewport_layers().into_iter().filter(|(_, l)| l.visible).map(|(_, l)| l.clone()).collect();
    for layer in &layers {
        for prim in &layer.primitives {
            match prim {
                Primitive::PolylineSequence(seq) => {
                    interpolate_polyline_sequence(
                        &seq.frame_times,
                        seq.point_count as usize,
                        &seq.positions,
                        seq.scalars.as_deref(),
                        t_now,
                        &mut app.plugin_viewport.scratch_points,
                        &mut app.plugin_viewport.scratch_scalars,
                    );
                    if app.plugin_viewport.scratch_points.len() < 2 {
                        continue;
                    }
                    let (rgba, scalar_ramp) = resolve_paint(seq.paint, tokens);
                    let effective_radius = if seq.radius_mm > 0.0 && seq.radius_mm < 1.0 { seq.radius_mm * boost } else { seq.radius_mm };
                    let effective_width = if seq.radius_mm > 0.0 && seq.radius_mm < 1.0 && boost > 1.0 {
                        (seq.min_width_px * boost.sqrt()).clamp(seq.min_width_px, 8.0)
                    } else {
                        seq.min_width_px
                    };
                    let sides = if seq.radius_mm > 0.0 && seq.radius_mm < 0.5 { FINE_TUBE_SIDES } else { DEFAULT_TUBE_SIDES };
                    let sc = (!app.plugin_viewport.scratch_scalars.is_empty()).then_some(app.plugin_viewport.scratch_scalars.as_slice());
                    emit_tube_and_centerline(
                        &mut scene,
                        &mut palette,
                        &app.plugin_viewport.scratch_points,
                        sc,
                        rgba,
                        TubeOptions {
                            radius_mm: effective_radius,
                            min_width_px: effective_width,
                            closed: seq.closed,
                            depth_test: seq.depth_test,
                            sides,
                            scalar_ramp,
                        },
                    );
                }
                Primitive::Polyline(pl) => {
                    let (rgba, _) = resolve_paint(pl.paint, tokens);
                    let style = match pl.style {
                        LineStyle::Solid => StrokeStyle::Solid,
                        LineStyle::Dashed => StrokeStyle::Dashed,
                        LineStyle::Dotted => StrokeStyle::Dotted,
                    };
                    let effective_radius = if pl.radius_mm > 0.0 && pl.radius_mm < 1.0 { pl.radius_mm * boost } else { pl.radius_mm };
                    emit_polyline(
                        &mut scene,
                        &mut palette,
                        &pl.points,
                        pl.times.as_deref(),
                        t_now,
                        rgba,
                        style,
                        pl.width_px,
                        effective_radius,
                        pl.depth_test,
                    );
                }
                Primitive::Points(ps) => {
                    let (rgba, _) = resolve_paint(ps.paint, tokens);
                    emit_point_set(&mut scene, &mut palette, &ps.points, rgba, ps.size_px, marker_world_r, ps.depth_test);
                }
                Primitive::Mesh(mesh) => {
                    let (rgba, _) = resolve_paint(mesh.paint, tokens);
                    emit_mesh_overlay(
                        &mut scene,
                        &mut palette,
                        &mesh.positions,
                        mesh.normals.as_deref(),
                        &mesh.indices,
                        mesh.frame_times.as_deref(),
                        mesh.transforms.as_deref(),
                        t_now,
                        rgba,
                        mesh.depth_test,
                    );
                }
                Primitive::Label(_) => {
                    // Rendered as crisp 2D projected pills on the viewport painter in `paint_labels`.
                }
            }
        }
    }

    scene.palette = Arc::new(palette);
    if let Ok(mut guard) = plugin_slot.lock() {
        *guard = Some(scene);
    }
    *plugin_key = key;
    app.plugin_viewport.last_build_key = key;
    Some((key, plugin_slot.clone()))
}

/// Paint 2D screen-projected `Primitive::Label` callout pills for visible plugin layers.
pub(crate) fn paint_labels(app: &SolveApp, painter: &egui::Painter, proj: &Proj) {
    let t = Tokens::get();
    let font = FontId::proportional(11.5);
    for (_, layer) in app.session.plugin_viewport_layers() {
        if !layer.visible {
            continue;
        }
        for prim in &layer.primitives {
            let Primitive::Label(lbl) = prim else { continue };
            let Some(screen) = proj.to_screen(Vec3::new(f64::from(lbl.at.x), f64::from(lbl.at.y), f64::from(lbl.at.z))) else {
                continue;
            };
            if !proj.rect.contains(screen) {
                continue;
            }
            let (rgba, _) = resolve_paint(lbl.paint, t);
            let accent = Color32::from_rgba_unmultiplied(rgba[0], rgba[1], rgba[2], rgba[3]);
            let galley = painter.layout_no_wrap(lbl.text.clone(), font.clone(), t.text);
            let pad = vec2(6.0, 3.0);
            let size = galley.size() + pad * 2.0;
            let anchor = pos2(screen.x, screen.y - size.y * 0.5 - 6.0);
            let pill = Rect::from_center_size(anchor, size);
            painter.circle_filled(screen, 3.0, accent);
            painter.rect(pill, 4.0, t.panel.gamma_multiply(0.92), Stroke::new(1.0, accent), egui::StrokeKind::Inside);
            painter.galley(pill.min + pad, galley, t.text);
        }
    }
}

/// Floating bottom playback timeline bar using `ui_kit::Container`, `ui_kit::slider`, and `theme::Tokens`.
pub(crate) fn show_timeline_bar(app: &mut SolveApp, ctx: &egui::Context, rect: Rect) {
    if crate::render_workspace::active(app) || app.session.open_drawing.is_some() {
        return;
    }
    let Some((_, timeline)) = app.session.plugin_viewport_timeline().map(|(o, tl)| (o.to_string(), tl.clone())) else {
        return;
    };

    let t = Tokens::get();
    let bottom_clearance = if app.ui.show_navigation_bar && app.preferences.navigation_bar.edge == crate::ui_kit::NavigationEdge::Bottom {
        crate::ui_kit::NavigationMetrics::for_size(app.preferences.navigation_bar.size).height() + crate::ui_kit::NAV_BOTTOM + 12.0
    } else {
        16.0
    };
    let anchor = pos2(rect.center().x, (rect.bottom() - bottom_clearance).max(rect.top() + 48.0));

    let layers: Vec<(String, String, String, bool)> = app
        .session
        .plugin_viewport_layers()
        .into_iter()
        .map(|(plugin, layer)| (plugin.to_string(), layer.id.clone(), layer.title.clone(), layer.visible))
        .collect();
    let has_fine_primitive = app.session.plugin_viewport_layers().iter().any(|(_, layer)| {
        layer.primitives.iter().any(|p| match p {
            Primitive::PolylineSequence(s) => s.radius_mm > 0.0 && s.radius_mm < 1.0,
            Primitive::Polyline(p) => p.radius_mm > 0.0 && p.radius_mm < 1.0,
            _ => false,
        })
    });

    let duration = timeline.duration.max(0.0);
    let step_delta = if duration > 0.0 { (duration / 100.0).max(1e-4) } else { 0.0 };

    Container::new(ctx, Surface::Panel)
        .area(egui::Id::unique("sc_plugin_timeline_bar"))
        .fixed_pos(anchor)
        .pivot(Align2::CENTER_BOTTOM)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            let frame = Container::popup_frame(ui.style()).fill(t.panel).inner_margin(egui::Margin::symmetric(10, 6));
            Container::show_backing(ui, frame, |ui| {
                ui.set_max_width((rect.width() - 32.0).clamp(280.0, 680.0));
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        // Transport: Start, Step Back, Play/Pause, Step Forward, End.
                        if ui.small_button("⏮").backing_on_hover_text(tr!(app, "motion.to_start")).clicked() {
                            app.plugin_viewport.time = 0.0;
                            app.plugin_viewport.playing = false;
                        }
                        if ui.small_button("◀").backing_on_hover_text(tr!(app, "motion.step_back")).clicked() {
                            app.plugin_viewport.time = (app.plugin_viewport.time - step_delta).max(0.0);
                            app.plugin_viewport.playing = false;
                        }
                        let play_label = if app.plugin_viewport.playing { "⏸" } else { "▶" };
                        let play_tip = if app.plugin_viewport.playing { tr!(app, "plugin_viewport.pause") } else { tr!(app, "Play") };
                        if ui.small_button(play_label).backing_on_hover_text(play_tip).clicked() {
                            if !app.plugin_viewport.playing && duration > 0.0 && app.plugin_viewport.time >= duration {
                                app.plugin_viewport.time = 0.0;
                            }
                            app.plugin_viewport.playing = !app.plugin_viewport.playing;
                            app.plugin_viewport.last_tick_now = None;
                        }
                        if ui.small_button("▶|").backing_on_hover_text(tr!(app, "motion.step_forward")).clicked() {
                            app.plugin_viewport.time = (app.plugin_viewport.time + step_delta).min(duration);
                            app.plugin_viewport.playing = false;
                        }
                        if ui.small_button("⏭").backing_on_hover_text(tr!(app, "motion.to_end")).clicked() {
                            app.plugin_viewport.time = duration;
                            app.plugin_viewport.playing = false;
                        }

                        ui.separator();

                        // Loop toggle.
                        let loop_btn = ui.selectable_label(app.plugin_viewport.looping, tr!(app, "Loop")).backing_on_hover_text(tr!(app, "Loop"));
                        if loop_btn.clicked() {
                            app.plugin_viewport.looping = !app.plugin_viewport.looping;
                        }

                        // Speed selector (`0.1×..4×`).
                        let speed_idx = SPEEDS
                            .iter()
                            .enumerate()
                            .min_by(|(_, (a, _)), (_, (b, _))| {
                                (*a - app.plugin_viewport.speed).abs().total_cmp(&(*b - app.plugin_viewport.speed).abs())
                            })
                            .map_or(3, |(i, _)| i);
                        let speed_text = SPEEDS.get(speed_idx).map_or("1×", |(_, label)| *label);
                        if ui.small_button(speed_text).backing_on_hover_text(tr!(app, "Speed")).clicked() {
                            let next = (speed_idx + 1) % SPEEDS.len();
                            if let Some(&(s, _)) = SPEEDS.get(next) {
                                app.plugin_viewport.speed = s;
                            }
                        }

                        // Thread visual boost (`1×..8×`) for sub-millimetre threads/wires.
                        if has_fine_primitive || app.plugin_viewport.thread_boost > 1.0 {
                            let boost_idx = BOOSTS
                                .iter()
                                .enumerate()
                                .min_by(|(_, (a, _)), (_, (b, _))| {
                                    (*a - app.plugin_viewport.thread_boost).abs().total_cmp(&(*b - app.plugin_viewport.thread_boost).abs())
                                })
                                .map_or(0, |(i, _)| i);
                            let boost_text =
                                format!("{} {}", tr!(app, "plugin_viewport.thread_boost"), BOOSTS.get(boost_idx).map_or("1×", |(_, l)| *l));
                            if ui
                                .selectable_label(app.plugin_viewport.thread_boost > 1.0, boost_text)
                                .backing_on_hover_text(tr!(app, "plugin_viewport.thread_boost_tip"))
                                .clicked()
                            {
                                let next = (boost_idx + 1) % BOOSTS.len();
                                if let Some(&(b, _)) = BOOSTS.get(next) {
                                    app.plugin_viewport.thread_boost = b;
                                }
                            }
                        }

                        ui.separator();

                        // Monospace time readout.
                        let unit = if timeline.unit.is_empty() { "s" } else { timeline.unit.as_str() };
                        ui.monospace(format!("{:.2} / {:.2} {unit}", app.plugin_viewport.time, duration));

                        // Layer visibility chips (when there are overlay layers).
                        if !layers.is_empty() {
                            ui.separator();
                            for (plugin_id, layer_id, title, visible) in &layers {
                                let label = if title.is_empty() { layer_id.as_str() } else { title.as_str() };
                                if ui.selectable_label(*visible, label).backing_on_hover_text(tr!(app, "plugin_viewport.layers_tip")).clicked() {
                                    app.session.set_plugin_viewport_layer_visible(plugin_id, layer_id, !*visible);
                                }
                            }
                        }
                    });

                    // Scrubber slider + clickable timeline markers.
                    if duration > 0.0 {
                        ui.add_space(2.0);
                        let mut scrub_t = app.plugin_viewport.time;
                        let resp = crate::ui_kit::slider(
                            ui,
                            &mut scrub_t,
                            0.0..=duration,
                            Slider { show_value: false, workspace_accent: true, ..Default::default() },
                        );
                        if resp.changed() {
                            app.plugin_viewport.time = scrub_t.clamp(0.0, duration);
                            app.plugin_viewport.playing = false;
                        }

                        if !timeline.markers.is_empty() {
                            let track = resp.rect;
                            let painter = ui.painter();
                            for (idx, marker) in timeline.markers.iter().enumerate() {
                                let frac = (marker.time / duration).clamp(0.0, 1.0);
                                let mx = track.left() + frac * track.width();
                                let my = track.bottom() + 2.0;
                                let hit = Rect::from_center_size(pos2(mx, my), vec2(10.0, 10.0));
                                let color = role_color(marker.role, t);
                                painter.circle_filled(pos2(mx, my), 3.0, color);
                                let tip = tr!(
                                    app,
                                    "plugin_viewport.jump_marker",
                                    label = marker.label.as_str(),
                                    time = format!("{:.2}", marker.time).as_str()
                                );
                                let m_resp = ui.interact(hit, ui.scope_id().with(("pv_marker", idx)), Sense::click()).backing_on_hover_text(tip);
                                if m_resp.clicked() {
                                    app.plugin_viewport.time = marker.time.clamp(0.0, duration);
                                    app.plugin_viewport.playing = false;
                                }
                            }
                        }
                    }
                });
            });
        });
}

// ---- PR 3: Lockstep `motion.study` GPU occurrence synchronization ----

/// Compute interpolated occurrence world transforms for `sync` at `time / duration` and upload
/// them into `crate::gpu::Motions` (zero static CAD scene rebuild, zero document dirtying/undo).
pub(crate) fn update_motion_sync(app: &mut SolveApp) {
    let Some((_, timeline)) = app.session.plugin_viewport_timeline().map(|(o, tl)| (o.to_string(), tl.clone())) else {
        app.plugin_viewport.motion_cache.clear();
        return;
    };
    let Some(sync) = timeline.motion_sync.as_ref() else {
        app.plugin_viewport.motion_cache.clear();
        return;
    };

    let step = sync_step_at(&timeline, sync, app.plugin_viewport.time);
    let world = app.session.model.state();
    let doc_ptr = Arc::as_ptr(&app.session.doc) as usize;
    let world_ptr = Arc::as_ptr(&world) as usize;

    // Look up the named motion study in the active design.
    let Some(study) = app.session.doc.assembly.studies.iter().find(|s| s.name == sync.study_name) else {
        app.plugin_viewport.motion_cache.clear();
        return;
    };
    let study_id = study.id;
    let max_step = study.steps;

    let cache = &mut app.plugin_viewport.motion_cache;
    if cache.doc_ptr != doc_ptr || cache.world_ptr != world_ptr || cache.study_id != study_id {
        cache.clear();
        let paths = world_body_paths(&app.session.doc, &world);
        if paths.len() != world.bodies.len() {
            return;
        }
        cache.doc_ptr = doc_ptr;
        cache.world_ptr = world_ptr;
        cache.study_id = study_id;
        cache.study_name = sync.study_name.clone();
        cache.body_paths = paths;
        cache.base_transforms =
            app.session.doc.occurrences.iter().map(|o| (o.id, app.session.pending_moves.get(&o.id).copied().unwrap_or(o.transform))).collect();
    }

    let clamped = step.clamp(0.0, max_step as f32);
    let step_bits = (clamped * 1000.0).round() as u32;
    if app.plugin_viewport.motion_cache.last_step_bits == Some(step_bits) {
        return;
    }

    let step_lo = clamped.floor().max(0.0) as u32;
    let step_hi = (clamped.ceil().max(0.0) as u32).min(max_step);
    let frac = (clamped - step_lo as f32).clamp(0.0, 1.0) as f64;

    let pose_lo = cached_study_pose(app, study_id, step_lo);
    let pose_hi = if step_hi == step_lo { pose_lo.clone() } else { cached_study_pose(app, study_id, step_hi) };
    let (Some(lo_moves), Some(hi_moves)) = (pose_lo, pose_hi) else {
        app.plugin_viewport.motion_cache.last_motions = Motions::default();
        app.plugin_viewport.motion_cache.last_step_bits = Some(step_bits);
        return;
    };

    // Interpolate per-occurrence transforms between `step_lo` and `step_hi`.
    let mut blended: BTreeMap<u64, Mat> = BTreeMap::new();
    for (&occ_id, &m0) in &lo_moves {
        let m1 = hi_moves.get(&occ_id).copied().unwrap_or(m0);
        blended.insert(occ_id, blend_rigid_mat(&m0, &m1, frac));
    }
    for (&occ_id, &m1) in &hi_moves {
        blended.entry(occ_id).or_insert_with(|| {
            let m0 = app.plugin_viewport.motion_cache.base_transforms.get(&occ_id).copied().unwrap_or(IDENTITY);
            blend_rigid_mat(&m0, &m1, frac)
        });
    }

    let arena = app.viewport.palette.lock().unwrap_or_else(|e| e.into_inner());
    let mut entries: Vec<(u32, MotionRows)> = Vec::new();
    let cache = &app.plugin_viewport.motion_cache;
    for (i, body) in world.bodies.iter().enumerate() {
        let Some(path) = cache.body_paths.get(i) else { continue };
        if path.is_empty() || !path.iter().any(|o| blended.contains_key(o)) {
            continue;
        }
        let slot = arena.motion(&body.name);
        if slot == UNMOVED_SLOT {
            continue;
        }
        let Some(start) = path_world_mat(path, &cache.base_transforms, &BTreeMap::new()) else { continue };
        let Some(now) = path_world_mat(path, &cache.base_transforms, &blended) else { continue };
        let Some(inv) = mat_inverse(&start) else { continue };
        let delta = mat_mul(&now, &inv);
        entries.push((slot, mat_to_rows(&delta)));
    }
    drop(arena);

    app.plugin_viewport.motion_cache.last_motions = Motions::new(entries);
    app.plugin_viewport.motion_cache.last_step_bits = Some(step_bits);
}

/// Active GPU occurrence [`Motions`] driven by `timeline.motion_sync` (empty when inactive).
pub(crate) fn motions(app: &SolveApp) -> Motions {
    app.plugin_viewport.motion_cache.last_motions.clone()
}

/// Map plugin playback `time` onto the synced motion study's `[start_step, end_step]` range.
pub(crate) fn sync_step_at(timeline: &Timeline, sync: &MotionStudySync, time: f32) -> f32 {
    let frac = if timeline.duration > 0.0 && time.is_finite() { (time / timeline.duration).clamp(0.0, 1.0) } else { 0.0 };
    sync.start_step + frac * (sync.end_step - sync.start_step)
}

fn cached_study_pose(app: &mut SolveApp, study_id: u64, step: u32) -> Option<BTreeMap<u64, Mat>> {
    if let Some(hit) = app.plugin_viewport.motion_cache.step_poses.get(&step) {
        return Some(hit.clone());
    }
    // Evaluate on an isolated scratch copy: zero document mutation, zero undo entries.
    let mut sc = app.session.scratch();
    sc.execute("motion.play", &json!({"study": study_id, "step": step})).ok()?;
    let mut moves = BTreeMap::new();
    for occ in &sc.doc.occurrences {
        let base = app.session.doc.occurrences.iter().find(|b| b.id == occ.id).map(|b| b.transform);
        if base != Some(occ.transform) {
            moves.insert(occ.id, occ.transform);
        }
    }
    let cache = &mut app.plugin_viewport.motion_cache.step_poses;
    if cache.len() >= MAX_CACHED_STEPS
        && let Some(&first_key) = cache.keys().next()
    {
        cache.remove(&first_key);
    }
    cache.insert(step, moves.clone());
    Some(moves)
}

fn path_world_mat(path: &[u64], base: &HashMap<u64, Mat>, overrides: &BTreeMap<u64, Mat>) -> Option<Mat> {
    let mut w = IDENTITY;
    for o in path {
        let m = overrides.get(o).or_else(|| base.get(o))?;
        w = mat_mul(&w, m);
    }
    Some(w)
}

fn mat_to_rows(m: &Mat) -> MotionRows {
    std::array::from_fn(|r| std::array::from_fn(|c| m[c][r] as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use solidcraft_engine::plugin::viewport::{ColorRole, Label, Paint, PolylineSequence, Primitive, TimelineMarker, Vec3 as VpVec3};

    fn sample_overlay_layer() -> Layer {
        Layer {
            id: "rope-sim".into(),
            title: "Rope Simulation".into(),
            visible: true,
            pickable: false,
            primitives: vec![
                Primitive::PolylineSequence(PolylineSequence {
                    id: "seq:thread-1".into(),
                    frame_times: vec![0.0, 1.0],
                    point_count: 3,
                    positions: vec![
                        0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 10.0, 0.0, 0.0, // t=0
                        0.0, 0.0, 0.0, 5.0, 2.0, 0.0, 10.0, 0.0, 0.0, // t=1
                    ],
                    scalars: Some(vec![0.0, 0.5, 1.0, 0.2, 0.8, 1.0]),
                    closed: false,
                    paint: Paint::Role(ColorRole::ScalarRamp),
                    radius_mm: 0.15,
                    min_width_px: 2.0,
                    depth_test: true,
                }),
                Primitive::Label(Label {
                    id: "lbl:peak".into(),
                    at: VpVec3::new(5.0, 2.0, 0.0),
                    text: "Peak 8.2 N".into(),
                    paint: Paint::Role(ColorRole::Warn),
                }),
            ],
        }
    }

    fn sample_timeline(motion_sync: Option<MotionStudySync>) -> Timeline {
        Timeline {
            duration: 2.0,
            unit: "s".into(),
            looping: true,
            default_speed: 1.0,
            markers: vec![TimelineMarker { time: 1.0, label: "Peak".into(), role: ColorRole::Warn }],
            motion_sync,
        }
    }

    fn test_app() -> SolveApp {
        SolveApp::new(solidcraft_engine::Session::default(), crate::Services::default())
    }

    #[test]
    fn prepare_scene_emits_tubes_and_centerlines_and_caches_by_time() {
        let mut app = test_app();
        app.session.plugin_state.viewport_layers.entry("rope".into()).or_default().insert("rope-sim".into(), sample_overlay_layer());
        app.session.plugin_state.viewport_timeline = Some(("rope".into(), sample_timeline(None)));
        app.session.plugin_state.viewport_revision = 1;

        let slot = SceneSlot::default();
        let mut key = 0u64;
        let first = prepare_scene(&mut app, &slot, &mut key).expect("plugin scene built");
        assert_ne!(first.0, 0);
        let guard = slot.lock().unwrap();
        let scene = guard.as_ref().expect("populated scene");
        assert!(!scene.tris.is_empty(), "shaded tube triangles emitted");
        assert!(!scene.lines.is_empty(), "min_width_px thread centerline emitted");
        drop(guard);

        // Same time hits cache cleanly.
        let second = prepare_scene(&mut app, &slot, &mut key).expect("cached");
        assert_eq!(first.0, second.0);

        // Advancing time produces a new key without dirtying document or undo.
        let undo_before = app.session.undo.len();
        let dirty_before = app.session.is_dirty();
        app.plugin_viewport.time = 0.5;
        let third = prepare_scene(&mut app, &slot, &mut key).expect("rebuilt for t=0.5");
        assert_ne!(first.0, third.0);
        assert_eq!(app.session.undo.len(), undo_before);
        assert_eq!(app.session.is_dirty(), dirty_before);
    }

    #[test]
    fn sync_step_interpolates_linearly_and_clamps() {
        let sync = MotionStudySync { study_name: "Winch".into(), start_step: 2.0, end_step: 12.0 };
        let tl = sample_timeline(Some(sync.clone()));
        assert!((sync_step_at(&tl, &sync, 0.0) - 2.0).abs() < 1e-6);
        assert!((sync_step_at(&tl, &sync, 1.0) - 7.0).abs() < 1e-6);
        assert!((sync_step_at(&tl, &sync, 2.0) - 12.0).abs() < 1e-6);
        assert!((sync_step_at(&tl, &sync, 5.0) - 12.0).abs() < 1e-6);
    }

    #[test]
    fn timeline_bar_renders_inside_egui_context_without_dirtying_session() {
        let mut app = test_app();
        app.session.plugin_state.viewport_layers.entry("rope".into()).or_default().insert("rope-sim".into(), sample_overlay_layer());
        app.session.plugin_state.viewport_timeline = Some(("rope".into(), sample_timeline(None)));
        app.session.plugin_state.viewport_revision = 1;
        let undo_before = app.session.undo.len();
        let dirty_before = app.session.is_dirty();

        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(1280.0, 720.0));
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            let ctx = ui.ctx().clone();
            tick(&mut app, &ctx);
            show_timeline_bar(&mut app, &ctx, rect);
        });
        output.textures_delta.clear();
        assert_eq!(app.session.undo.len(), undo_before);
        assert_eq!(app.session.is_dirty(), dirty_before);
    }

    #[test]
    fn motion_sync_evaluates_study_poses_without_dirtying_doc_or_undo() {
        let mut app = test_app();
        // Create two components with a revolute joint and a saved motion study.
        for (name, x) in [("A", 0), ("B", 30)] {
            app.session.execute("component.activate", &json!({"component": "root"})).unwrap();
            app.session.execute("component.create", &json!({"name": name})).unwrap();
            app.session.execute("solid.box", &json!({"length": 20, "width": 20, "height": 10, "corner": [x, 0, 0]})).unwrap();
        }
        app.session
            .execute(
                "joint.create",
                &json!({"type": "revolute", "a": {"occurrence": "A:1", "face": [10, 10, 10]}, "b": {"occurrence": "B:1", "face": [40, 10, 0]}}),
            )
            .unwrap();
        let joint_id = app.session.doc.assembly.joints.first().map(|j| j.id).unwrap();
        app.session
            .execute("motion.study", &json!({"name": "Winch", "steps": 10, "keys": [{"joint": joint_id, "points": [[0, 0.0], [10, 90.0]]}]}))
            .unwrap();

        let undo_before = app.session.undo.len();
        let dirty_before = app.session.is_dirty();
        let doc_before = Arc::clone(&app.session.doc);

        app.session.plugin_state.viewport_timeline =
            Some(("rope".into(), sample_timeline(Some(MotionStudySync { study_name: "Winch".into(), start_step: 0.0, end_step: 10.0 }))));
        app.session.plugin_state.viewport_revision = 1;
        app.plugin_viewport.time = 1.0; // midpoint -> step 5.0
        update_motion_sync(&mut app);

        assert!(Arc::ptr_eq(&app.session.doc, &doc_before), "motion sync never mutates live doc");
        assert_eq!(app.session.undo.len(), undo_before, "motion sync never pushes undo");
        assert_eq!(app.session.is_dirty(), dirty_before, "motion sync never dirties doc");
        assert!(app.plugin_viewport.motion_cache.step_poses.contains_key(&5), "step 5 pose was evaluated and cached on scratch copy");
    }
}
