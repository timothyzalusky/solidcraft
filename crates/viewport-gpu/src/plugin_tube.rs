//! GPU geometry builders for native 60 FPS plugin viewport overlays (`viewport@0.1`, RFC 0015 §3).
//!
//! Generates smooth shaded 3D cylinder tubes along arbitrary 3D polylines using a parallel-transport
//! (Bishop) frame — avoiding Frenet-Serret twist flips at inflection points — plus minimum
//! screen-space pixel-width centerlines so fine threads (e.g. 0.15 mm sutures) stay legible when
//! zoomed out, point markers, and rigid-body keyframed mesh overlays.

use crate::view::{GpuScene, Palette, PaletteIndex};

/// Default cross-section sides for thick ropes/cables and fine threads.
pub const DEFAULT_TUBE_SIDES: usize = 8;
pub const FINE_TUBE_SIDES: usize = 6;
/// Number of quantized steps for the scalar colour ramp so the scene palette stays compact.
const RAMP_STEPS: usize = 64;

/// Rendering parameters for a 3D polyline or keyframed polyline tube.
#[derive(Clone, Copy, Debug)]
pub struct TubeOptions {
    /// Physical tube radius in mm (`0.0` disables the 3D cylinder strip).
    pub radius_mm: f32,
    /// Minimum screen-space pixel width (`> 0.0` also emits a depth-tested or overlay centerline).
    pub min_width_px: f32,
    /// Whether the polyline closes back from the last point to the first.
    pub closed: bool,
    /// Depth-test against the CAD model (`false` draws on top / x-ray).
    pub depth_test: bool,
    /// Number of circumferential facets around the tube (`4..=16`).
    pub sides: usize,
    /// When `true` and per-vertex scalars are supplied, shade using [`sample_scalar_ramp`].
    pub scalar_ramp: bool,
}

impl Default for TubeOptions {
    fn default() -> Self {
        Self { radius_mm: 0.0, min_width_px: 1.5, closed: false, depth_test: true, sides: DEFAULT_TUBE_SIDES, scalar_ramp: false }
    }
}

/// Line dash pattern for screen-space polyline strokes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrokeStyle {
    Solid,
    Dashed,
    Dotted,
}

/// Perceptually smooth 5-stop Viridis/plasma-inspired scalar ramp for normalised values in `0..=1`.
pub fn sample_scalar_ramp(value: f32) -> [u8; 4] {
    let t = if value.is_finite() { value.clamp(0.0, 1.0) } else { 0.0 };
    const STOPS: [[f32; 3]; 5] = [
        [48.0, 74.0, 158.0],  // 0.00: deep cool blue
        [33.0, 145.0, 140.0], // 0.25: teal
        [94.0, 201.0, 98.0],  // 0.50: green
        [244.0, 180.0, 42.0], // 0.75: amber
        [224.0, 62.0, 45.0],  // 1.00: high-load crimson-orange
    ];
    let scaled = t * (STOPS.len() - 1) as f32;
    let idx = (scaled.floor() as usize).min(STOPS.len() - 2);
    let frac = scaled - idx as f32;
    let a = STOPS.get(idx).copied().unwrap_or(STOPS[0]);
    let b = STOPS.get(idx + 1).copied().unwrap_or(STOPS[STOPS.len() - 1]);
    let lerp = |u: f32, v: f32| -> u8 { (u + (v - u) * frac).round().clamp(0.0, 255.0) as u8 };
    [lerp(a[0], b[0]), lerp(a[1], b[1]), lerp(a[2], b[2]), 255]
}

fn quantized_ramp_index(palette: &mut Palette, scalar: f32) -> PaletteIndex {
    let t = if scalar.is_finite() { scalar.clamp(0.0, 1.0) } else { 0.0 };
    let bucket = (t * RAMP_STEPS as f32).round().clamp(0.0, RAMP_STEPS as f32);
    let q = bucket / RAMP_STEPS as f32;
    palette.intern(sample_scalar_ramp(q))
}

/// Binary-search monotonic non-decreasing `frame_times` at `t`, returning `(frame0, frame1, alpha)`.
pub fn interpolate_frame_times(frame_times: &[f32], t: f32) -> (usize, usize, f32) {
    let n = frame_times.len();
    if n <= 1 || !t.is_finite() {
        return (0, 0, 0.0);
    }
    let first = frame_times.first().copied().unwrap_or(0.0);
    if t <= first {
        return (0, 0, 0.0);
    }
    let last = frame_times.last().copied().unwrap_or(first);
    if t >= last {
        return (n - 1, n - 1, 0.0);
    }
    let hi = frame_times.partition_point(|&ft| ft < t).clamp(1, n - 1);
    let lo = hi - 1;
    let t0 = frame_times.get(lo).copied().unwrap_or(first);
    let t1 = frame_times.get(hi).copied().unwrap_or(last);
    let span = t1 - t0;
    if span <= 1e-12 || !span.is_finite() {
        return (hi, hi, 0.0);
    }
    let alpha = ((t - t0) / span).clamp(0.0, 1.0);
    (lo, hi, alpha)
}

/// Interpolate one frame of a packed `PolylineSequence` into reusable scratch vectors.
pub fn interpolate_polyline_sequence(
    frame_times: &[f32],
    point_count: usize,
    positions: &[f32],
    scalars: Option<&[f32]>,
    t: f32,
    out_points: &mut Vec<[f32; 3]>,
    out_scalars: &mut Vec<f32>,
) {
    out_points.clear();
    out_scalars.clear();
    if frame_times.is_empty() || point_count < 2 {
        return;
    }
    let (f0, f1, alpha) = interpolate_frame_times(frame_times, t);
    let Some(stride) = point_count.checked_mul(3) else { return };
    let Some(base0) = f0.checked_mul(stride) else { return };
    let Some(base1) = f1.checked_mul(stride) else { return };
    let Some(slice0) = positions.get(base0..base0.saturating_add(stride)) else { return };
    let Some(slice1) = positions.get(base1..base1.saturating_add(stride)) else { return };

    out_points.reserve(point_count);
    for i in 0..point_count {
        let o = i * 3;
        let (Some(&x0), Some(&y0), Some(&z0)) = (slice0.get(o), slice0.get(o + 1), slice0.get(o + 2)) else { break };
        let (Some(&x1), Some(&y1), Some(&z1)) = (slice1.get(o), slice1.get(o + 1), slice1.get(o + 2)) else { break };
        out_points.push([x0 + (x1 - x0) * alpha, y0 + (y1 - y0) * alpha, z0 + (z1 - z0) * alpha]);
    }

    if let Some(scalars) = scalars
        && let (Some(sb0), Some(sb1)) = (f0.checked_mul(point_count), f1.checked_mul(point_count))
        && let (Some(s0), Some(s1)) = (scalars.get(sb0..sb0.saturating_add(point_count)), scalars.get(sb1..sb1.saturating_add(point_count)))
    {
        out_scalars.reserve(point_count);
        for (&a, &b) in s0.iter().zip(s1.iter()) {
            out_scalars.push(a + (b - a) * alpha);
        }
    }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(v: [f32; 3]) -> Option<[f32; 3]> {
    let len_sq = dot(v, v);
    if !len_sq.is_finite() || len_sq <= 1e-20 {
        return None;
    }
    let inv = len_sq.sqrt().recip();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

fn arbitrary_perpendicular(t: [f32; 3]) -> [f32; 3] {
    let axis = if t[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    normalize(cross(t, axis)).unwrap_or([1.0, 0.0, 0.0])
}

/// Emit a triangle into the appropriate `GpuScene` bucket (`tris`, `trans`, or `xray`).
fn push_scene_tri(scene: &mut GpuScene, depth_test: bool, alpha: u8, p: [[f32; 3]; 3], n: [[f32; 3]; 3], c: [PaletteIndex; 3]) {
    if !depth_test {
        for i in 0..3 {
            scene.xray_tri(p[i], n[i], c[i]);
        }
    } else if alpha < 255 {
        for i in 0..3 {
            scene.trans_tri(p[i], n[i], c[i]);
        }
    } else {
        for i in 0..3 {
            scene.tri(p[i], n[i], c[i]);
        }
    }
}

/// Emit a parallel-transport Bishop-frame 3D tube and/or screen-space centerline for `points`.
pub fn emit_tube_and_centerline(
    scene: &mut GpuScene,
    palette: &mut Palette,
    points: &[[f32; 3]],
    scalars: Option<&[f32]>,
    base_rgba: [u8; 4],
    opts: TubeOptions,
) {
    let n = points.len();
    if n < 2 {
        return;
    }
    let seg_count = if opts.closed { n } else { n - 1 };
    let base_color = palette.intern(base_rgba);

    // 1. Optional screen-space centerline (`min_width_px > 0`) for guaranteed legibility of fine threads.
    if opts.min_width_px.is_finite() && opts.min_width_px > 0.0 {
        for seg in 0..seg_count {
            let i0 = seg;
            let i1 = (seg + 1) % n;
            let (Some(&a), Some(&b)) = (points.get(i0), points.get(i1)) else { continue };
            let c = if opts.scalar_ramp
                && let Some(sc) = scalars
                && let (Some(&s0), Some(&s1)) = (sc.get(i0), sc.get(i1))
            {
                quantized_ramp_index(palette, 0.5 * (s0 + s1))
            } else {
                base_color
            };
            scene.line(a, b, c, opts.min_width_px, !opts.depth_test);
        }
    }

    // 2. Optional shaded 3D tube (`radius_mm > 0`) using a parallel-transport Bishop frame.
    if !opts.radius_mm.is_finite() || opts.radius_mm <= 0.0 {
        return;
    }
    let sides = opts.sides.clamp(4, 16);
    let r = opts.radius_mm;

    // Precompute unit segment directions; fall back cleanly on degenerate zero-length segments.
    let mut seg_dirs: Vec<Option<[f32; 3]>> = Vec::with_capacity(seg_count);
    let mut first_valid_dir = None;
    for seg in 0..seg_count {
        let a = points.get(seg).copied().unwrap_or([0.0; 3]);
        let b = points.get((seg + 1) % n).copied().unwrap_or(a);
        let dir = normalize(sub(b, a));
        if first_valid_dir.is_none() {
            first_valid_dir = dir;
        }
        seg_dirs.push(dir);
    }
    let Some(fallback_t) = first_valid_dir else {
        return;
    };

    // Per-vertex smoothed tangent.
    let mut tangents: Vec<[f32; 3]> = Vec::with_capacity(n);
    for i in 0..n {
        let prev = if i > 0 {
            seg_dirs.get(i - 1).copied().flatten()
        } else if opts.closed {
            seg_dirs.last().copied().flatten()
        } else {
            None
        };
        let next = if i < seg_count { seg_dirs.get(i).copied().flatten() } else { None };
        let t = match (prev, next) {
            (Some(a), Some(b)) => normalize(add(a, b)).unwrap_or(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => tangents.last().copied().unwrap_or(fallback_t),
        };
        tangents.push(t);
    }

    // Parallel-transport (Bishop) normal/binormal frames along the polyline.
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(n);
    let mut binormals: Vec<[f32; 3]> = Vec::with_capacity(n);
    let t0 = tangents.first().copied().unwrap_or(fallback_t);
    let mut cur_n = arbitrary_perpendicular(t0);
    let mut cur_b = normalize(cross(t0, cur_n)).unwrap_or([0.0, 1.0, 0.0]);
    normals.push(cur_n);
    binormals.push(cur_b);
    for i in 1..n {
        let t_prev = tangents.get(i - 1).copied().unwrap_or(t0);
        let t_cur = tangents.get(i).copied().unwrap_or(t_prev);
        // Minimal rotation of `cur_n` from `t_prev` to `t_cur` via parallel transport.
        let axis = cross(t_prev, t_cur);
        let sin_a = dot(axis, axis).sqrt();
        let cos_a = dot(t_prev, t_cur).clamp(-1.0, 1.0);
        if sin_a > 1e-6 {
            let k = scale(axis, sin_a.recip());
            let k_cross_n = cross(k, cur_n);
            let k_dot_n = dot(k, cur_n);
            let rotated = add(add(scale(cur_n, cos_a), scale(k_cross_n, sin_a)), scale(k, k_dot_n * (1.0 - cos_a)));
            // Re-orthogonalize against `t_cur` to eliminate floating-point drift.
            let proj = sub(rotated, scale(t_cur, dot(rotated, t_cur)));
            cur_n = normalize(proj).unwrap_or_else(|| arbitrary_perpendicular(t_cur));
        } else {
            let proj = sub(cur_n, scale(t_cur, dot(cur_n, t_cur)));
            cur_n = normalize(proj).unwrap_or_else(|| arbitrary_perpendicular(t_cur));
        }
        cur_b = normalize(cross(t_cur, cur_n)).unwrap_or_else(|| arbitrary_perpendicular(t_cur));
        normals.push(cur_n);
        binormals.push(cur_b);
    }

    // Precompute unit circle table for `sides`.
    let mut ring_cs = Vec::with_capacity(sides);
    let step = std::f32::consts::TAU / sides as f32;
    for s in 0..sides {
        let angle = step * s as f32;
        ring_cs.push((angle.cos(), angle.sin()));
    }

    // Per-vertex palette indices.
    let mut colors: Vec<PaletteIndex> = Vec::with_capacity(n);
    if opts.scalar_ramp
        && let Some(sc) = scalars
        && sc.len() >= n
    {
        for &val in sc.iter().take(n) {
            colors.push(quantized_ramp_index(palette, val));
        }
    } else {
        colors.resize(n, base_color);
    }

    // Precompute ring vertices and normals (`n * sides`).
    let mut ring_pos: Vec<[f32; 3]> = Vec::with_capacity(n.saturating_mul(sides));
    let mut ring_nrm: Vec<[f32; 3]> = Vec::with_capacity(n.saturating_mul(sides));
    for i in 0..n {
        let p = points.get(i).copied().unwrap_or([0.0; 3]);
        let nv = normals.get(i).copied().unwrap_or([1.0, 0.0, 0.0]);
        let bv = binormals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
        for &(c_a, s_a) in &ring_cs {
            let radial = add(scale(nv, c_a), scale(bv, s_a));
            ring_nrm.push(radial);
            ring_pos.push(add(p, scale(radial, r)));
        }
    }

    let alpha = base_rgba[3];
    for seg in 0..seg_count {
        let i0 = seg;
        let i1 = (seg + 1) % n;
        let base0 = i0 * sides;
        let base1 = i1 * sides;
        let c0 = colors.get(i0).copied().unwrap_or(base_color);
        let c1 = colors.get(i1).copied().unwrap_or(base_color);
        for s in 0..sides {
            let s_next = (s + 1) % sides;
            let (Some(&p00), Some(&p01), Some(&p10), Some(&p11)) =
                (ring_pos.get(base0 + s), ring_pos.get(base0 + s_next), ring_pos.get(base1 + s), ring_pos.get(base1 + s_next))
            else {
                continue;
            };
            let (Some(&n00), Some(&n01), Some(&n10), Some(&n11)) =
                (ring_nrm.get(base0 + s), ring_nrm.get(base0 + s_next), ring_nrm.get(base1 + s), ring_nrm.get(base1 + s_next))
            else {
                continue;
            };
            push_scene_tri(scene, opts.depth_test, alpha, [p00, p10, p11], [n00, n10, n11], [c0, c1, c1]);
            push_scene_tri(scene, opts.depth_test, alpha, [p00, p11, p01], [n00, n11, n01], [c0, c1, c0]);
        }
    }

    // Flat end caps for open tubes so cut rope ends read as solid.
    if !opts.closed {
        if let (Some(&center), Some(&t_start), Some(&c_start)) = (points.first(), tangents.first(), colors.first()) {
            let cap_n = scale(t_start, -1.0);
            for s in 0..sides {
                let s_next = (s + 1) % sides;
                if let (Some(&p0), Some(&p1)) = (ring_pos.get(s), ring_pos.get(s_next)) {
                    push_scene_tri(scene, opts.depth_test, alpha, [center, p1, p0], [cap_n, cap_n, cap_n], [c_start; 3]);
                }
            }
        }
        if let (Some(&center), Some(&t_end), Some(&c_end)) = (points.last(), tangents.last(), colors.last()) {
            let base = (n - 1) * sides;
            for s in 0..sides {
                let s_next = (s + 1) % sides;
                if let (Some(&p0), Some(&p1)) = (ring_pos.get(base + s), ring_pos.get(base + s_next)) {
                    push_scene_tri(scene, opts.depth_test, alpha, [center, p0, p1], [t_end, t_end, t_end], [c_end; 3]);
                }
            }
        }
    }
}

/// Emit a static or time-sliced polyline (screen-space stroke and/or 3D tube).
#[allow(clippy::too_many_arguments)]
pub fn emit_polyline(
    scene: &mut GpuScene,
    palette: &mut Palette,
    points_xyz: &[f32],
    times: Option<&[f32]>,
    t_now: f32,
    rgba: [u8; 4],
    style: StrokeStyle,
    width_px: f32,
    radius_mm: f32,
    depth_test: bool,
) {
    let vert_count = points_xyz.len() / 3;
    if vert_count < 2 {
        return;
    }
    let mut pts: Vec<[f32; 3]> = Vec::with_capacity(vert_count);
    for i in 0..vert_count {
        let o = i * 3;
        let (Some(&x), Some(&y), Some(&z)) = (points_xyz.get(o), points_xyz.get(o + 1), points_xyz.get(o + 2)) else { break };
        if let Some(times) = times
            && let Some(&tv) = times.get(i)
            && tv > t_now
        {
            // Interpolate exact cutoff point along the last straddling segment.
            if i > 0
                && let Some(&prev_t) = times.get(i - 1)
                && let Some(&prev_p) = pts.last()
                && (tv - prev_t) > 1e-9
            {
                let frac = ((t_now - prev_t) / (tv - prev_t)).clamp(0.0, 1.0);
                pts.push([prev_p[0] + (x - prev_p[0]) * frac, prev_p[1] + (y - prev_p[1]) * frac, prev_p[2] + (z - prev_p[2]) * frac]);
            }
            break;
        }
        pts.push([x, y, z]);
    }
    if pts.len() < 2 {
        return;
    }

    if radius_mm.is_finite() && radius_mm > 0.0 {
        let sides = if radius_mm < 0.5 { FINE_TUBE_SIDES } else { DEFAULT_TUBE_SIDES };
        emit_tube_and_centerline(
            scene,
            palette,
            &pts,
            None,
            rgba,
            TubeOptions {
                radius_mm,
                min_width_px: if style == StrokeStyle::Solid { width_px } else { 0.0 },
                closed: false,
                depth_test,
                sides,
                scalar_ramp: false,
            },
        );
        if style == StrokeStyle::Solid {
            return;
        }
    }

    if !width_px.is_finite() || width_px <= 0.0 {
        return;
    }
    let color = palette.intern(rgba);
    match style {
        StrokeStyle::Solid => {
            for pair in pts.windows(2) {
                if let [a, b] = *pair {
                    scene.line(a, b, color, width_px, !depth_test);
                }
            }
        }
        StrokeStyle::Dashed | StrokeStyle::Dotted => {
            let duty = if style == StrokeStyle::Dashed { 0.55 } else { 0.25 };
            let sub_count: usize = if style == StrokeStyle::Dashed { 4 } else { 6 };
            for pair in pts.windows(2) {
                if let [a, b] = *pair {
                    let d = sub(b, a);
                    for k in 0..sub_count {
                        let u0 = k as f32 / sub_count as f32;
                        let u1 = (u0 + duty / sub_count as f32).min(1.0);
                        scene.line(add(a, scale(d, u0)), add(a, scale(d, u1)), color, width_px, !depth_test);
                    }
                }
            }
        }
    }
}

/// Emit a set of 3D point markers as crisp small 3D crosses/octahedra scaled by `marker_world_radius`.
pub fn emit_point_set(
    scene: &mut GpuScene,
    palette: &mut Palette,
    points_xyz: &[f32],
    rgba: [u8; 4],
    size_px: f32,
    marker_world_radius: f32,
    depth_test: bool,
) {
    let count = points_xyz.len() / 3;
    if count == 0 || !size_px.is_finite() || size_px <= 0.0 {
        return;
    }
    let color = palette.intern(rgba);
    let r = if marker_world_radius.is_finite() && marker_world_radius > 0.0 { marker_world_radius } else { 1.0 };
    let w = size_px.clamp(1.5, 16.0);
    for i in 0..count {
        let o = i * 3;
        let (Some(&x), Some(&y), Some(&z)) = (points_xyz.get(o), points_xyz.get(o + 1), points_xyz.get(o + 2)) else { break };
        scene.line([x - r, y, z], [x + r, y, z], color, w * 0.5, !depth_test);
        scene.line([x, y - r, z], [x, y + r, z], color, w * 0.5, !depth_test);
        scene.line([x, y, z - r], [x, y, z + r], color, w * 0.5, !depth_test);
    }
}

fn transform_point(m: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    [m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3], m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7], m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]]
}

fn transform_normal(m: &[f32; 12], n: [f32; 3]) -> [f32; 3] {
    normalize([m[0] * n[0] + m[1] * n[1] + m[2] * n[2], m[4] * n[0] + m[5] * n[1] + m[6] * n[2], m[8] * n[0] + m[9] * n[1] + m[10] * n[2]])
        .unwrap_or([0.0, 0.0, 1.0])
}

fn interpolate_affine(frame_times: &[f32], transforms: &[f32], t: f32) -> [f32; 12] {
    const ID: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let (f0, f1, alpha) = interpolate_frame_times(frame_times, t);
    let Some(b0) = f0.checked_mul(12) else { return ID };
    let Some(b1) = f1.checked_mul(12) else { return ID };
    let (Some(s0), Some(s1)) = (transforms.get(b0..b0.saturating_add(12)), transforms.get(b1..b1.saturating_add(12))) else {
        return ID;
    };
    let mut out = ID;
    for i in 0..12 {
        if let (Some(&a), Some(&b), Some(dst)) = (s0.get(i), s1.get(i), out.get_mut(i)) {
            *dst = a + (b - a) * alpha;
        }
    }
    // Re-orthonormalize upper 3x3 rows when blending between distinct rigid keyframes.
    if f0 != f1 && alpha > 0.0 && alpha < 1.0 {
        let r0 = normalize([out[0], out[1], out[2]]).unwrap_or([1.0, 0.0, 0.0]);
        let r1_raw = [out[4], out[5], out[6]];
        let r1 = normalize(sub(r1_raw, scale(r0, dot(r1_raw, r0)))).unwrap_or_else(|| arbitrary_perpendicular(r0));
        let r2 = normalize(cross(r0, r1)).unwrap_or([0.0, 0.0, 1.0]);
        out[0] = r0[0];
        out[1] = r0[1];
        out[2] = r0[2];
        out[4] = r1[0];
        out[5] = r1[1];
        out[6] = r1[2];
        out[8] = r2[0];
        out[9] = r2[1];
        out[10] = r2[2];
    }
    out
}

/// Emit a static or rigid-body keyframed triangle mesh overlay.
#[allow(clippy::too_many_arguments)]
pub fn emit_mesh_overlay(
    scene: &mut GpuScene,
    palette: &mut Palette,
    positions: &[f32],
    normals: Option<&[f32]>,
    indices: &[u32],
    frame_times: Option<&[f32]>,
    transforms: Option<&[f32]>,
    t_now: f32,
    rgba: [u8; 4],
    depth_test: bool,
) {
    let vert_count = positions.len() / 3;
    if vert_count < 3 || indices.len() < 3 {
        return;
    }
    let xf = match (frame_times, transforms) {
        (Some(ft), Some(tf)) if !ft.is_empty() && tf.len() >= ft.len().saturating_mul(12) => Some(interpolate_affine(ft, tf, t_now)),
        _ => None,
    };
    let color = palette.intern(rgba);
    let alpha = rgba[3];
    let has_normals = normals.is_some_and(|n| n.len() == positions.len());

    let get_v = |idx: u32| -> Option<[f32; 3]> {
        let o = (idx as usize).checked_mul(3)?;
        let p = [*positions.get(o)?, *positions.get(o + 1)?, *positions.get(o + 2)?];
        Some(match &xf {
            Some(m) => transform_point(m, p),
            None => p,
        })
    };
    let get_n = |idx: u32| -> Option<[f32; 3]> {
        let n_buf = normals?;
        let o = (idx as usize).checked_mul(3)?;
        let n = [*n_buf.get(o)?, *n_buf.get(o + 1)?, *n_buf.get(o + 2)?];
        Some(match &xf {
            Some(m) => transform_normal(m, n),
            None => normalize(n).unwrap_or([0.0, 0.0, 1.0]),
        })
    };

    for &[i0, i1, i2] in indices.as_chunks::<3>().0 {
        let (Some(p0), Some(p1), Some(p2)) = (get_v(i0), get_v(i1), get_v(i2)) else { continue };
        let (n0, n1, n2) = if has_normals {
            (get_n(i0).unwrap_or([0.0, 0.0, 1.0]), get_n(i1).unwrap_or([0.0, 0.0, 1.0]), get_n(i2).unwrap_or([0.0, 0.0, 1.0]))
        } else {
            let flat = normalize(cross(sub(p1, p0), sub(p2, p0))).unwrap_or([0.0, 0.0, 1.0]);
            (flat, flat, flat)
        };
        push_scene_tri(scene, depth_test, alpha, [p0, p1, p2], [n0, n1, n2], [color; 3]);
    }
}

/// Blend two column-major 4x4 rigid matrices with Gram-Schmidt re-orthonormalization of the rotation.
pub fn blend_rigid_mat(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4], t: f64) -> [[f64; 4]; 4] {
    if t <= 0.0 {
        return *a;
    }
    if t >= 1.0 {
        return *b;
    }
    let mut out = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = a[c][r] + (b[c][r] - a[c][r]) * t;
        }
    }
    let dot3 = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let cross3 = |u: [f64; 3], v: [f64; 3]| [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let c0_raw = [out[0][0], out[0][1], out[0][2]];
    let c0_len = dot3(c0_raw, c0_raw).sqrt();
    if c0_len > 1e-12 {
        let c0 = [c0_raw[0] / c0_len, c0_raw[1] / c0_len, c0_raw[2] / c0_len];
        let c1_raw = [out[1][0], out[1][1], out[1][2]];
        let d = dot3(c1_raw, c0);
        let c1_orth = [c1_raw[0] - c0[0] * d, c1_raw[1] - c0[1] * d, c1_raw[2] - c0[2] * d];
        let c1_len = dot3(c1_orth, c1_orth).sqrt();
        if c1_len > 1e-12 {
            let c1 = [c1_orth[0] / c1_len, c1_orth[1] / c1_len, c1_orth[2] / c1_len];
            let c2 = cross3(c0, c1);
            out[0] = [c0[0], c0[1], c0[2], 0.0];
            out[1] = [c1[0], c1[1], c1[2], 0.0];
            out[2] = [c2[0], c2[1], c2[2], 0.0];
        }
    }
    out[3][3] = 1.0;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::{LINE_SIZE, TRI_SIZE};

    #[test]
    fn interpolate_frame_times_clamps_and_handles_duplicates() {
        let times = [0.0, 0.5, 0.5, 1.0];
        assert_eq!(interpolate_frame_times(&times, -1.0), (0, 0, 0.0));
        assert_eq!(interpolate_frame_times(&times, 2.0), (3, 3, 0.0));
        let (lo, hi, a) = interpolate_frame_times(&times, 0.25);
        assert_eq!((lo, hi), (0, 1));
        assert!((a - 0.5).abs() < 1e-6);
        let (lo, hi, a) = interpolate_frame_times(&times, 0.75);
        assert_eq!((lo, hi), (2, 3));
        assert!((a - 0.5).abs() < 1e-6);
    }

    #[test]
    fn bishop_tube_emits_finite_unit_normals_across_inflection_and_loop() {
        // S-curve with inflection point in XY + lift in Z.
        let pts: Vec<[f32; 3]> = (0..32)
            .map(|i| {
                let u = i as f32 * 0.25;
                [u * 10.0, (u * 1.5).sin() * 6.0, u * 2.0]
            })
            .collect();
        let scalars: Vec<f32> = (0..32).map(|i| i as f32 / 31.0).collect();

        let mut scene = GpuScene::default();
        let mut palette = Palette::default();
        emit_tube_and_centerline(
            &mut scene,
            &mut palette,
            &pts,
            Some(&scalars),
            [200, 160, 100, 255],
            TubeOptions { radius_mm: 2.0, min_width_px: 1.5, closed: false, depth_test: true, sides: 8, scalar_ramp: true },
        );
        // 31 segments * 8 sides * 2 tris + 2 end caps * 8 tris = 512 tris = 1536 vertices
        assert_eq!(scene.tris.len(), (31 * 8 * 2 + 2 * 8) * 3 * TRI_SIZE);
        assert_eq!(scene.lines.len(), 31 * LINE_SIZE);
        // Every emitted vertex has finite position and unit normal.
        for chunk in scene.tris.chunks_exact(TRI_SIZE) {
            let px = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let py = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let pz = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            let nx = f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
            let ny = f32::from_le_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]);
            let nz = f32::from_le_bytes([chunk[20], chunk[21], chunk[22], chunk[23]]);
            assert!(px.is_finite() && py.is_finite() && pz.is_finite());
            let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((nlen - 1.0).abs() < 1e-4, "expected unit normal, got {nlen}");
        }
        // Palette stayed compact thanks to ramp quantization.
        assert!(palette.len() <= RAMP_STEPS + 2);
    }

    #[test]
    fn closed_loop_tube_has_no_caps_and_wraps_seam() {
        let pts = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [-10.0, 0.0, 0.0], [0.0, -10.0, 0.0]];
        let mut scene = GpuScene::default();
        let mut palette = Palette::default();
        emit_tube_and_centerline(
            &mut scene,
            &mut palette,
            &pts,
            None,
            [56, 189, 248, 255],
            TubeOptions { radius_mm: 0.5, min_width_px: 2.0, closed: true, depth_test: true, sides: 6, scalar_ramp: false },
        );
        assert_eq!(scene.tris.len(), 4 * 6 * 2 * 3 * TRI_SIZE);
        assert_eq!(scene.lines.len(), 4 * LINE_SIZE);
    }

    #[test]
    fn mesh_overlay_interpolates_rigid_transform() {
        let positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let indices = [0, 1, 2];
        let ft = [0.0, 1.0];
        let tf = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, // t=0: translate 0
            1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, // t=1: translate +10 X
        ];
        let mut scene = GpuScene::default();
        let mut palette = Palette::default();
        emit_mesh_overlay(&mut scene, &mut palette, &positions, None, &indices, Some(&ft), Some(&tf), 0.5, [255, 128, 0, 255], true);
        assert_eq!(scene.tris.len(), 3 * TRI_SIZE);
        let x0 = f32::from_le_bytes([scene.tris[0], scene.tris[1], scene.tris[2], scene.tris[3]]);
        assert!((x0 - 5.0).abs() < 1e-5, "expected midpoint X=5.0, got {x0}");
    }
}
