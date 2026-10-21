//! Label Studio: a lightweight desktop labeller. Browse a folder, draw and edit boxes, auto-label from a phrase,
//! run the agent from one sentence, save YOLO + JSON.
use eframe::egui::{
    self, Align, Align2, Color32, CursorIcon, FontId, Key, Layout, PointerButton, Pos2, Rect, RichText, Rounding, Sense, Stroke, TextStyle, TextureHandle, Vec2,
};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{channel, Receiver};

// ---- theme ------------------------------------------------------------------------------------------------
const BG: Color32 = Color32::from_rgb(13, 13, 18);
const PANEL: Color32 = Color32::from_rgb(24, 24, 32);
const PANEL2: Color32 = Color32::from_rgb(33, 33, 44);
const HOVER: Color32 = Color32::from_rgb(45, 45, 60);
const BORDER: Color32 = Color32::from_rgb(46, 46, 60);
const ACCENT: Color32 = Color32::from_rgb(122, 66, 240);
const TEXT: Color32 = Color32::from_rgb(234, 234, 242);
const MUTED: Color32 = Color32::from_rgb(152, 152, 170);
const PALETTE: [(u8, u8, u8); 8] =
    [(255, 99, 110), (52, 211, 130), (84, 160, 255), (255, 178, 64), (176, 108, 240), (34, 204, 204), (255, 110, 200), (170, 210, 60)];

fn apply_theme(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.extreme_bg_color = BG;
    v.faint_bg_color = PANEL2;
    v.selection.bg_fill = ACCENT;
    v.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);
    v.window_rounding = Rounding::same(10.0);
    v.widgets.noninteractive.bg_fill = PANEL;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    for (w, fill, stroke) in
        [(&mut v.widgets.inactive, PANEL2, BORDER), (&mut v.widgets.hovered, HOVER, Color32::from_rgb(78, 78, 100)), (&mut v.widgets.active, ACCENT, ACCENT)]
    {
        w.bg_fill = fill;
        w.weak_bg_fill = fill;
        w.bg_stroke = Stroke::new(1.0_f32, stroke);
        w.fg_stroke = Stroke::new(1.0_f32, TEXT);
        w.rounding = Rounding::same(7.0);
    }
    ctx.set_visuals(v);
    ctx.style_mut(|s| {
        s.spacing.item_spacing = Vec2::new(8.0, 8.0);
        s.spacing.button_padding = Vec2::new(12.0, 7.0);
        s.spacing.interact_size.y = 32.0;
        s.text_styles.insert(TextStyle::Body, FontId::proportional(14.0));
        s.text_styles.insert(TextStyle::Button, FontId::proportional(14.0));
        s.text_styles.insert(TextStyle::Small, FontId::proportional(12.0));
        s.text_styles.insert(TextStyle::Heading, FontId::proportional(17.0));
        s.text_styles.insert(TextStyle::Monospace, FontId::monospace(12.0));
    });
}

fn class_color(classes: &[String], label: &str) -> Color32 {
    let i = classes.iter().position(|c| c == label).unwrap_or_else(|| label.bytes().fold(0usize, |a, b| a.wrapping_mul(31).wrapping_add(b as usize)));
    let (r, g, b) = PALETTE[i % PALETTE.len()];
    Color32::from_rgb(r, g, b)
}

fn section(ui: &mut egui::Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(text.to_uppercase()).size(11.0).color(MUTED).strong());
}

fn primary(ui: &mut egui::Ui, text: &str, enabled: bool) -> egui::Response {
    ui.add_enabled(enabled, egui::Button::new(RichText::new(text).color(Color32::WHITE).strong()).fill(ACCENT).stroke(Stroke::NONE).rounding(7.0))
}

#[derive(Clone, Copy, PartialEq)]
enum Icon {
    Select,
    Box,
    Obb,
    Polygon,
    Smart,
    Pose,
    Pan,
    Fit,
    ZoomIn,
    ZoomOut,
}

fn tool_button(ui: &mut egui::Ui, icon: Icon, selected: bool, tip: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(44.0), Sense::click());
    let fill = if selected {
        ACCENT
    } else if resp.hovered() {
        HOVER
    } else {
        Color32::TRANSPARENT
    };
    ui.painter().rect_filled(rect, 9.0, fill);
    let c = rect.center();
    let col = if selected { Color32::WHITE } else { TEXT };
    let st = Stroke::new(1.8_f32, col);
    let p = ui.painter();
    let at = |x: f32, y: f32| c + Vec2::new(x, y);
    match icon {
        Icon::Select => {
            p.add(egui::Shape::closed_line(vec![at(-5.0, -9.0), at(-5.0, 8.0), at(-1.0, 4.0), at(2.5, 11.0), at(5.5, 9.5), at(2.0, 3.0), at(7.5, 3.0)], st));
        }
        Icon::Box => {
            p.rect_stroke(Rect::from_center_size(c, Vec2::new(20.0, 15.0)), 2.0, st);
            for (x, y) in [(-10.0, -7.5), (10.0, -7.5), (10.0, 7.5), (-10.0, 7.5)] {
                p.circle_filled(at(x, y), 2.4, col);
            }
        }
        Icon::Polygon => {
            let pts = vec![at(-9.0, -3.0), at(-2.0, -10.0), at(9.0, -5.0), at(7.0, 8.0), at(-6.0, 9.0)];
            p.add(egui::Shape::closed_line(pts.clone(), st));
            for q in pts {
                p.circle_filled(q, 2.4, col);
            }
        }
        Icon::Pose => {
            p.circle_stroke(at(0.0, -9.0), 3.2, st);
            for (a, b) in [((0.0, -5.5), (0.0, 3.0)), ((-8.0, -2.0), (8.0, -2.0)), ((0.0, 3.0), (-6.0, 11.0)), ((0.0, 3.0), (6.0, 11.0))] {
                p.line_segment([at(a.0, a.1), at(b.0, b.1)], st);
            }
        }
        Icon::Obb => {
            let corners: Vec<Pos2> = [(-11.0, -2.0), (-2.0, -9.0), (11.0, 3.0), (2.0, 10.0)].iter().map(|(x, y)| at(*x, *y)).collect();
            p.add(egui::Shape::closed_line(corners.clone(), st));
            for q in corners {
                p.circle_filled(q, 2.4, col);
            }
        }
        Icon::Smart => {
            p.line_segment([at(-9.0, 9.0), at(3.0, -3.0)], Stroke::new(2.6_f32, col));
            for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                p.line_segment([at(7.0, -7.0), at(7.0 + dx * 5.0, -7.0 + dy * 5.0)], st);
            }
            p.circle_filled(at(-2.0, -9.0), 1.7, col);
            p.circle_filled(at(10.0, 3.0), 1.7, col);
        }
        Icon::Pan => {
            for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                let tip = at(dx * 10.0, dy * 10.0);
                p.line_segment([c, tip], st);
                let (px, py) = (-dy, dx);
                p.line_segment([tip, tip - Vec2::new(dx * 4.0, dy * 4.0) + Vec2::new(px * 3.5, py * 3.5)], st);
                p.line_segment([tip, tip - Vec2::new(dx * 4.0, dy * 4.0) - Vec2::new(px * 3.5, py * 3.5)], st);
            }
        }
        Icon::Fit => {
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let k = at(sx * 9.0, sy * 9.0);
                p.line_segment([k, k - Vec2::new(sx * 6.0, 0.0)], st);
                p.line_segment([k, k - Vec2::new(0.0, sy * 6.0)], st);
            }
        }
        Icon::ZoomIn | Icon::ZoomOut => {
            p.line_segment([at(-7.0, 0.0), at(7.0, 0.0)], st);
            if icon == Icon::ZoomIn {
                p.line_segment([at(0.0, -7.0), at(0.0, 7.0)], st);
            }
        }
    }
    resp.on_hover_text(tip)
}

// ---- model ------------------------------------------------------------------------------------------------
enum AgentMsg {
    Line(String),
    Done(Result<PathBuf, String>),
}

enum SamMsg {
    Ready,
    Encoded,
    Mask(Vec<Pos2>),
    Error(String),
}

/// The segmentation model runs in a `labelcli sam-serve` child process, talked to over pipes.
struct Sam {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    rx: Receiver<SamMsg>,
    size: usize,
    ready: bool,
    encoded_for: Option<usize>,
}

impl Drop for Sam {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Clone)]
struct Shape {
    label: String,
    pts: Vec<Pos2>,
    /// true for polygons and rotated boxes (shapes with more than a plain axis-aligned box)
    poly: bool,
    /// a rotated box: four corners in order top-left, top-right, bottom-right, bottom-left of its own frame
    obb: bool,
    /// keypoints of a pose instance (empty for other shapes); `pts` then holds the instance's padded box
    kps: Vec<Kp>,
    score: Option<f32>,
}

/// One keypoint: v = 0 not labelled, 1 labelled but hidden, 2 visible (the COCO convention).
#[derive(Clone, Copy)]
struct Kp {
    p: Pos2,
    v: u8,
}

/// The COCO person skeleton used by the pose tool.
const POSE_NAMES: [&str; 17] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
];
const POSE_EDGES: [(usize, usize); 19] = [
    (15, 13),
    (13, 11),
    (16, 14),
    (14, 12),
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (5, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
];

impl Shape {
    fn bbox(&self) -> Rect {
        let mut r = Rect::NOTHING;
        for p in &self.pts {
            r.extend_with(*p);
        }
        r
    }

    /// Recompute the padded box of a pose instance from its labelled keypoints.
    fn sync_pose_box(&mut self) {
        let mut r = Rect::NOTHING;
        for k in &self.kps {
            if k.v > 0 {
                r.extend_with(k.p);
            }
        }
        if r.is_positive() {
            let pad = 0.08 * r.width().max(r.height()).max(10.0);
            self.pts = rect_pts(r.expand(pad));
        } else if self.pts.len() != 4 {
            self.pts = rect_pts(Rect::from_min_size(Pos2::ZERO, Vec2::splat(1.0)));
        }
    }

    fn contains(&self, p: Pos2) -> bool {
        if self.poly {
            point_in_polygon(p, &self.pts)
        } else {
            self.bbox().contains(p)
        }
    }
}

fn point_in_polygon(p: Pos2, poly: &[Pos2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n.wrapping_sub(1);
    for i in 0..n {
        let (a, b) = (poly[i], poly[j]);
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Ear-clipping triangulation of a simple polygon, so concave shapes can be filled.
fn triangulate(p: &[Pos2]) -> Vec<[usize; 3]> {
    let n = p.len();
    if n < 3 {
        return vec![];
    }
    let area: f32 = (0..n).map(|i| p[i].x * p[(i + 1) % n].y - p[(i + 1) % n].x * p[i].y).sum();
    let mut idx: Vec<usize> = if area > 0.0 { (0..n).collect() } else { (0..n).rev().collect() };
    let cross = |a: Pos2, b: Pos2, c: Pos2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let mut tris = vec![];
    let mut guard = 0;
    while idx.len() > 3 && guard < 20_000 {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let (ia, ib, ic) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
            let (a, b, c) = (p[ia], p[ib], p[ic]);
            if cross(a, b, c) <= 0.0 {
                continue;
            }
            let blocked =
                idx.iter().any(|&j| j != ia && j != ib && j != ic && cross(a, b, p[j]) >= 0.0 && cross(b, c, p[j]) >= 0.0 && cross(c, a, p[j]) >= 0.0);
            if blocked {
                continue;
            }
            tris.push([ia, ib, ic]);
            idx.remove(i);
            clipped = true;
            break;
        }
        if !clipped {
            break;
        }
    }
    if idx.len() == 3 {
        tris.push([idx[0], idx[1], idx[2]]);
    }
    tris
}

fn fill_polygon(painter: &egui::Painter, screen_pts: &[Pos2], color: Color32) {
    let mut mesh = egui::Mesh::default();
    for q in screen_pts {
        mesh.colored_vertex(*q, color);
    }
    for t in triangulate(screen_pts) {
        mesh.add_triangle(t[0] as u32, t[1] as u32, t[2] as u32);
    }
    painter.add(egui::Shape::mesh(mesh));
}

fn convex_hull(points: &[Pos2]) -> Vec<Pos2> {
    let mut p: Vec<Pos2> = points.to_vec();
    p.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap().then(a.y.partial_cmp(&b.y).unwrap()));
    p.dedup_by(|a, b| a.x == b.x && a.y == b.y);
    if p.len() < 3 {
        return p;
    }
    let cross = |o: Pos2, a: Pos2, b: Pos2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut h: Vec<Pos2> = Vec::new();
    for &q in &p {
        while h.len() >= 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    let t = h.len() + 1;
    for &q in p.iter().rev().skip(1) {
        while h.len() >= t && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    h.pop();
    h
}

/// Smallest rotated rectangle around a set of points, corners as top-left, top-right, bottom-right, bottom-left of its frame
/// (the frame's x axis points right, its y axis down).
fn min_area_rect(points: &[Pos2]) -> Vec<Pos2> {
    let hull = convex_hull(points);
    let mut bb = Rect::NOTHING;
    for q in points {
        bb.extend_with(*q);
    }
    if hull.len() < 3 {
        return rect_pts(bb);
    }
    let mut best: Option<(f32, Vec<Pos2>)> = None;
    for i in 0..hull.len() {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let e = b - a;
        let len = e.length();
        if len < 1e-6 {
            continue;
        }
        let mut u = e / len;
        if u.x < 0.0 || (u.x == 0.0 && u.y < 0.0) {
            u = -u;
        }
        let v = Vec2::new(-u.y, u.x);
        let (mut umin, mut umax, mut vmin, mut vmax) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for q in &hull {
            let d = *q - a;
            let (pu, pv) = (d.x * u.x + d.y * u.y, d.x * v.x + d.y * v.y);
            umin = umin.min(pu);
            umax = umax.max(pu);
            vmin = vmin.min(pv);
            vmax = vmax.max(pv);
        }
        let area = (umax - umin) * (vmax - vmin);
        if best.as_ref().map(|b| area < b.0).unwrap_or(true) {
            let corner = |pu: f32, pv: f32| a + u * pu + v * pv;
            best = Some((area, vec![corner(umin, vmin), corner(umax, vmin), corner(umax, vmax), corner(umin, vmax)]));
        }
    }
    best.map(|b| b.1).unwrap_or_else(|| rect_pts(bb))
}

fn rotate_about(p: Pos2, c: Pos2, ang: f32) -> Pos2 {
    let (s, co) = ang.sin_cos();
    let d = p - c;
    c + Vec2::new(d.x * co - d.y * s, d.x * s + d.y * co)
}

fn centroid(pts: &[Pos2]) -> Pos2 {
    let n = pts.len().max(1) as f32;
    Pos2::new(pts.iter().map(|p| p.x).sum::<f32>() / n, pts.iter().map(|p| p.y).sum::<f32>() / n)
}

/// Midpoint of a rotated box's top edge and the unit vector pointing out of it (where the rotation handle sits).
fn obb_top(pts: &[Pos2]) -> (Pos2, Vec2) {
    let m = Pos2::new((pts[0].x + pts[1].x) / 2.0, (pts[0].y + pts[1].y) / 2.0);
    let v = pts[3] - pts[0];
    let out = if v.length() > 1e-6 { -v / v.length() } else { Vec2::new(0.0, -1.0) };
    (m, out)
}

fn rect_pts(r: Rect) -> Vec<Pos2> {
    vec![r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom()]
}

#[derive(PartialEq, Clone, Copy)]
enum Tool {
    Select,
    Box,
    Obb,
    Polygon,
    Smart,
    Pose,
    Pan,
}

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Annotate,
    Auto,
    Agent,
}

#[derive(Clone, Copy)]
enum Drag {
    None,
    Pan,
    Move(Pos2),
    Resize(Pos2),
    Draw(Pos2),
    Vertex(usize),
    Rotate(Pos2, f32),
    ResizeObb(usize),
    Kp(usize),
}

const SAM_SIZES: [&str; 5] = ["Off (boxes only)", "tiny", "small", "base_plus", "large"];

struct App {
    folder_text: String,
    images: Vec<PathBuf>,
    cur: usize,
    tex: Option<TextureHandle>,
    img_size: Vec2,
    thumbs: HashMap<usize, TextureHandle>,
    scroll_strip: bool,
    shapes: HashMap<usize, Vec<Shape>>,
    undo: Vec<(usize, Vec<Shape>)>,
    classes: Vec<String>,
    active: usize,
    new_class: String,
    tool: Tool,
    tab: Tab,
    selected: Option<usize>,
    hover_shape: Option<usize>,
    poly_pts: Vec<Pos2>,
    pose_pts: Vec<Kp>,
    samc: Option<Sam>,
    sam_encoding: Option<usize>,
    sam_box: Option<[f32; 4]>,
    sam_points: Vec<([f32; 2], bool)>,
    sam_preview: Option<Vec<Pos2>>,
    drag: Drag,
    zoom: f32,
    pan: Vec2,
    prompt: String,
    threshold: f32,
    sam: usize,
    cuda: bool,
    home_text: String,
    status: String,
    job: Option<Receiver<Result<PathBuf, String>>>,
    first_frame: bool,
    sentence: String,
    agent_rx: Option<Receiver<AgentMsg>>,
    agent_log: Vec<String>,
}

impl App {
    fn new() -> Self {
        let home = std::env::var("LABEL_HOME").unwrap_or_else(|_| format!("{}/r3a", std::env::var("HOME").unwrap_or_default()));
        Self {
            folder_text: std::env::args().nth(1).unwrap_or_default(),
            images: vec![],
            cur: 0,
            tex: None,
            img_size: Vec2::ZERO,
            thumbs: HashMap::new(),
            scroll_strip: true,
            shapes: HashMap::new(),
            undo: vec![],
            classes: vec![],
            active: 0,
            new_class: String::new(),
            tool: Tool::Select,
            tab: Tab::Annotate,
            selected: None,
            hover_shape: None,
            poly_pts: vec![],
            pose_pts: vec![],
            samc: None,
            sam_encoding: None,
            sam_box: None,
            sam_points: vec![],
            sam_preview: None,
            drag: Drag::None,
            zoom: 1.0,
            pan: Vec2::ZERO,
            prompt: String::new(),
            threshold: 0.30,
            sam: 0,
            cuda: true,
            home_text: home,
            status: String::new(),
            job: None,
            first_frame: true,
            sentence: String::new(),
            agent_rx: None,
            agent_log: vec![],
        }
    }

    fn open_folder(&mut self, ctx: &egui::Context) {
        let dir = PathBuf::from(self.folder_text.trim());
        let mut files: Vec<PathBuf> = match std::fs::read_dir(&dir) {
            Ok(rd) => rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| matches!(p.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase()).as_deref(), Some("png" | "jpg" | "jpeg")))
                .collect(),
            Err(e) => {
                self.status = format!("Cannot open folder: {e}");
                return;
            }
        };
        files.sort();
        self.images = files;
        self.shapes.clear();
        self.thumbs.clear();
        self.undo.clear();
        self.classes.clear();
        self.cur = 0;
        self.status = format!("Opened {} images", self.images.len());
        self.load_current(ctx);
    }

    fn load_current(&mut self, ctx: &egui::Context) {
        self.selected = None;
        self.drag = Drag::None;
        self.scroll_strip = true;
        self.clear_smart();
        self.fit();
        self.sam_encode();
        let Some(path) = self.images.get(self.cur) else { return };
        match image::open(path) {
            Ok(img) => {
                let rgba = img.to_rgba8();
                let size = [rgba.width() as usize, rgba.height() as usize];
                self.img_size = Vec2::new(size[0] as f32, size[1] as f32);
                let ci = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
                self.tex = Some(ctx.load_texture("img", ci, egui::TextureOptions::LINEAR));
            }
            Err(e) => self.status = format!("Cannot read image: {e}"),
        }
    }

    fn load_thumb(&mut self, ctx: &egui::Context, i: usize) {
        if let Some(path) = self.images.get(i) {
            if let Ok(img) = image::open(path) {
                let t = img.thumbnail(168, 168).to_rgba8();
                let ci = egui::ColorImage::from_rgba_unmultiplied([t.width() as usize, t.height() as usize], t.as_raw());
                self.thumbs.insert(i, ctx.load_texture(format!("t{i}"), ci, egui::TextureOptions::LINEAR));
            }
        }
    }

    fn goto(&mut self, ctx: &egui::Context, i: usize) {
        if !self.images.is_empty() && i < self.images.len() && i != self.cur {
            self.cur = i;
            self.load_current(ctx);
        }
    }

    fn fit(&mut self) {
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
    }

    fn class_index(&mut self, label: &str) -> usize {
        if let Some(i) = self.classes.iter().position(|c| c == label) {
            return i;
        }
        self.classes.push(label.to_string());
        self.classes.len() - 1
    }

    fn push_undo(&mut self) {
        let cur = self.shapes.get(&self.cur).cloned().unwrap_or_default();
        self.undo.push((self.cur, cur));
        if self.undo.len() > 200 {
            self.undo.remove(0);
        }
    }

    fn hit_test(&self, p: Pos2) -> Option<usize> {
        let list = self.shapes.get(&self.cur)?;
        if let Some(s) = self.selected {
            if list.get(s).map(|sh| sh.contains(p)).unwrap_or(false) {
                return Some(s);
            }
        }
        list.iter().enumerate().filter(|(_, s)| s.contains(p)).min_by(|a, b| a.1.bbox().area().partial_cmp(&b.1.bbox().area()).unwrap()).map(|(i, _)| i)
    }

    /// Read the annotation JSON files the CLI wrote (`<out>/annotations/<stem>.json`).
    fn load_annotations(&mut self, out: &Path, ctx: &egui::Context) {
        let mut loaded = 0;
        for (i, img) in self.images.clone().iter().enumerate() {
            let stem = img.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let Ok(text) = std::fs::read_to_string(out.join("annotations").join(format!("{stem}.json"))) else { continue };
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { continue };
            let mut list = vec![];
            for s in v["shapes"].as_array().cloned().unwrap_or_default() {
                let pts: Vec<Pos2> = s["points"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|p| Some(Pos2::new(p[0].as_f64()? as f32, p[1].as_f64()? as f32))).collect())
                    .unwrap_or_default();
                if pts.len() < 2 {
                    continue;
                }
                let label = s["label"].as_str().unwrap_or("object").to_string();
                self.class_index(&label);
                let rot = s["shape_type"] == "rotation";
                let kps: Vec<Kp> = if s["shape_type"] == "keypoints" {
                    let vis = s["visibility"].as_array().cloned().unwrap_or_default();
                    pts.iter().enumerate().map(|(i, p)| Kp { p: *p, v: vis.get(i).and_then(|v| v.as_u64()).unwrap_or(2) as u8 }).collect()
                } else {
                    Vec::new()
                };
                let mut shape = Shape { label, pts, poly: s["shape_type"] == "polygon" || rot, obb: rot, kps, score: s["score"].as_f64().map(|x| x as f32) };
                if !shape.kps.is_empty() {
                    shape.poly = false;
                    shape.sync_pose_box();
                }
                list.push(shape);
            }
            loaded += list.len();
            self.shapes.insert(i, list);
        }
        self.status = format!("Auto-label done: {loaded} shapes");
        self.load_current(ctx);
        self.tab = Tab::Annotate;
    }

    fn run_autolabel(&mut self, ctx: &egui::Context) {
        let home = PathBuf::from(self.home_text.trim());
        let work = home.join("work");
        let folder = PathBuf::from(self.folder_text.trim());
        let out = folder.join("_labelgui_out");
        let mut phrases: Vec<String> = self.prompt.split(['.', ',']).map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect();
        phrases.dedup();
        if phrases.is_empty() || self.images.is_empty() {
            self.status = "Open a folder and type what to label.".into();
            return;
        }
        let classes_file = std::env::temp_dir().join("labelgui_classes.txt");
        let _ = std::fs::write(&classes_file, phrases.join("\n") + "\n");
        let (enc, dec) = if self.sam == 0 {
            ("-".to_string(), "-".to_string())
        } else {
            let dir = work.join("sam2models");
            (
                dir.join(format!("sam2.1_hiera_{}.encoder.onnx", SAM_SIZES[self.sam])).display().to_string(),
                dir.join(format!("sam2.1_hiera_{}.decoder.onnx", SAM_SIZES[self.sam])).display().to_string(),
            )
        };
        let capi = home.join("ortgpu13/onnxruntime/capi");
        let ld = format!("{}:{}:{}", home.join("ortgpu13/nvidia/cu13/lib").display(), home.join("ortgpu13/nvidia/cudnn/lib").display(), capi.display());
        let cli = home.join("rust/target/release/labelcli");
        let (det, tok) = (work.join("groundingdino_fp32.onnx"), work.join("tokenizer.json"));
        let (prompt, thr, cuda) = (phrases.join("."), self.threshold, self.cuda);
        let (tx, rx) = channel();
        self.job = Some(rx);
        self.status = "Auto-labelling...".into();
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            let mut cmd = Command::new(&cli);
            cmd.args(["label-folder"]).arg(det).arg(tok).arg(enc).arg(dec).arg(&folder).arg(&prompt).arg(&classes_file).arg(&out).arg(format!("{thr}"));
            if cuda {
                cmd.env("ORT_DYLIB_PATH", capi.join("libonnxruntime.so.1.31.0")).env("LD_LIBRARY_PATH", ld).env("LABEL_EP", "cuda");
            }
            let res = match cmd.output() {
                Ok(o) if o.status.success() => Ok(out),
                Ok(o) => Err(String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("failed").to_string()),
                Err(e) => Err(e.to_string()),
            };
            let _ = tx.send(res);
            ctx2.request_repaint();
        });
    }

    fn run_agent(&mut self, ctx: &egui::Context) {
        let home = PathBuf::from(self.home_text.trim());
        let folder = PathBuf::from(self.folder_text.trim());
        if self.sentence.trim().is_empty() || self.images.is_empty() {
            self.status = "Open a folder and describe the job for the agent.".into();
            return;
        }
        let out = folder.parent().unwrap_or(Path::new(".")).join("agent_run");
        let py = std::env::var("LABEL_PYTHON").unwrap_or_else(|_| home.join("train-venv/bin/python").display().to_string());
        let script = std::env::var("LABEL_AGENT").unwrap_or_else(|_| home.join("demo/labelagent.py").display().to_string());
        let sentence = self.sentence.clone();
        let (tx, rx) = channel();
        self.agent_rx = Some(rx);
        self.agent_log.clear();
        self.status = "Agent running...".into();
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            let child = Command::new(&py)
                .arg(&script)
                .arg(&sentence)
                .arg(&folder)
                .arg(&out)
                .env_remove("LD_LIBRARY_PATH")
                .env_remove("ORT_DYLIB_PATH")
                .env_remove("LABEL_EP")
                .env("LABEL_HOME", &home)
                .env("PYTHONUNBUFFERED", "1")
                .env("TQDM_DISABLE", "1")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn();
            let mut child = match child {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(AgentMsg::Done(Err(e.to_string())));
                    return;
                }
            };
            if let Some(o) = child.stdout.take() {
                for line in BufReader::new(o).lines().map_while(Result::ok) {
                    let _ = tx.send(AgentMsg::Line(line));
                    ctx2.request_repaint();
                }
            }
            let res = match child.wait() {
                Ok(st) if st.success() => Ok(out),
                Ok(_) => Err("agent exited with an error".to_string()),
                Err(e) => Err(e.to_string()),
            };
            let _ = tx.send(AgentMsg::Done(res));
            ctx2.request_repaint();
        });
    }

    /// Load YOLO label files (`<dir>/<stem>.txt`, ids index `classes`) as boxes.
    fn load_yolo(&mut self, dir: &Path, classes: &[String], ctx: &egui::Context) {
        let mut n = 0;
        self.shapes.clear();
        self.undo.clear();
        self.classes = classes.to_vec();
        self.active = 0;
        for (i, img) in self.images.clone().iter().enumerate() {
            let stem = img.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let Ok(text) = std::fs::read_to_string(dir.join(format!("{stem}.txt"))) else { continue };
            let Ok((w, h)) = image::image_dimensions(img) else { continue };
            let (w, h) = (w as f32, h as f32);
            let mut list = vec![];
            for line in text.lines() {
                let v: Vec<f32> = line.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                if v.len() < 5 {
                    continue;
                }
                let label = classes.get(v[0] as usize).cloned().unwrap_or_else(|| format!("class{}", v[0]));
                self.class_index(&label);
                let (cx, cy, bw, bh) = (v[1] * w, v[2] * h, v[3] * w, v[4] * h);
                list.push(Shape {
                    label,
                    pts: rect_pts(Rect::from_min_max(Pos2::new(cx - bw / 2.0, cy - bh / 2.0), Pos2::new(cx + bw / 2.0, cy + bh / 2.0))),
                    poly: false,
                    obb: false,
                    kps: Vec::new(),
                    score: None,
                });
            }
            n += list.len();
            self.shapes.insert(i, list);
        }
        self.status = format!("Agent done: {n} reviewed boxes loaded");
        self.load_current(ctx);
        self.tab = Tab::Annotate;
    }

    fn save(&mut self) {
        let out = PathBuf::from(self.folder_text.trim()).join("labels_saved");
        let (ydir, jdir, sdir) = (out.join("yolo"), out.join("annotations"), out.join("yolo_seg"));
        let (odir, tdir, pdir) = (out.join("yolo_obb"), out.join("dota"), out.join("yolo_pose"));
        if [&ydir, &jdir, &sdir, &odir, &tdir, &pdir].iter().any(|d| std::fs::create_dir_all(d).is_err()) {
            self.status = "Cannot create output folder".into();
            return;
        }
        let mut n = 0;
        let mut coco_images = vec![];
        let mut coco_anns = vec![];
        let mut pose_classes: Vec<usize> = vec![];
        for (i, img) in self.images.iter().enumerate() {
            let stem = img.file_stem().and_then(|s| s.to_str()).unwrap_or("x");
            let Some(list) = self.shapes.get(&i) else { continue };
            let (w, h) = image::image_dimensions(img).map(|(w, h)| (w as f32, h as f32)).unwrap_or((1.0, 1.0));
            let mut y = String::new();
            let mut ys = String::new();
            let mut yo = String::new();
            let mut dota = String::new();
            let mut yp = String::new();
            let mut shapes = vec![];
            coco_images.push(serde_json::json!({"id": i + 1, "file_name": img.file_name().and_then(|n| n.to_str()), "width": w, "height": h}));
            for s in list {
                let b = s.bbox();
                let ci = self.classes.iter().position(|c| *c == s.label).unwrap_or(0);
                y += &format!("{} {:.6} {:.6} {:.6} {:.6}\n", ci, (b.center().x / w), (b.center().y / h), b.width() / w, b.height() / h);
                // segmentation: the polygon, or the four corners of a box
                let ring: Vec<Pos2> = if s.poly { s.pts.clone() } else { rect_pts(b) };
                ys += &format!("{ci}");
                for p in &ring {
                    ys += &format!(" {:.6} {:.6}", (p.x / w).clamp(0.0, 1.0), (p.y / h).clamp(0.0, 1.0));
                }
                ys += "\n";
                let area = if s.poly {
                    (0..ring.len()).map(|k| ring[k].x * ring[(k + 1) % ring.len()].y - ring[(k + 1) % ring.len()].x * ring[k].y).sum::<f32>().abs() / 2.0
                } else {
                    b.width() * b.height()
                };
                let mut ann = serde_json::json!({
                    "id": coco_anns.len() + 1, "image_id": i + 1, "category_id": ci + 1, "iscrowd": 0,
                    "bbox": [b.min.x, b.min.y, b.width(), b.height()], "area": area,
                    "segmentation": [ring.iter().flat_map(|p| [p.x, p.y]).collect::<Vec<f32>>()]
                });
                if !s.kps.is_empty() {
                    ann["keypoints"] =
                        serde_json::json!(s.kps.iter().flat_map(|k| if k.v > 0 { [k.p.x, k.p.y, k.v as f32] } else { [0.0, 0.0, 0.0] }).collect::<Vec<f32>>());
                    ann["num_keypoints"] = serde_json::json!(s.kps.iter().filter(|k| k.v > 0).count());
                    // YOLO-pose: class, box, then x y visibility for every keypoint
                    yp += &format!("{} {:.6} {:.6} {:.6} {:.6}", ci, b.center().x / w, b.center().y / h, b.width() / w, b.height() / h);
                    for k in &s.kps {
                        if k.v > 0 {
                            yp += &format!(" {:.6} {:.6} {}", (k.p.x / w).clamp(0.0, 1.0), (k.p.y / h).clamp(0.0, 1.0), k.v);
                        } else {
                            yp += " 0 0 0";
                        }
                    }
                    yp.push(char::from(10));
                    if !pose_classes.contains(&ci) {
                        pose_classes.push(ci);
                    }
                }
                coco_anns.push(ann);
                let pts_json: Vec<[f32; 2]> =
                    if s.kps.is_empty() { s.pts.iter().map(|p| [p.x, p.y]).collect() } else { s.kps.iter().map(|k| [k.p.x, k.p.y]).collect() };
                let kind = if !s.kps.is_empty() {
                    "keypoints"
                } else if s.obb {
                    "rotation"
                } else if s.poly {
                    "polygon"
                } else {
                    "rectangle"
                };
                shapes.push(serde_json::json!({"label": s.label, "score": s.score, "points": pts_json, "shape_type": kind, "visibility": s.kps.iter().map(|k| k.v).collect::<Vec<u8>>()}));
                // oriented boxes: four corners of the rotated box, the polygon's smallest rotated rectangle, or the plain box
                let corners: Vec<Pos2> = if s.obb {
                    s.pts.clone()
                } else if s.poly {
                    min_area_rect(&s.pts)
                } else {
                    rect_pts(b)
                };
                yo += &format!("{ci}");
                for p in &corners {
                    yo += &format!(" {:.6} {:.6}", (p.x / w).clamp(0.0, 1.0), (p.y / h).clamp(0.0, 1.0));
                }
                yo += "\n";
                for p in &corners {
                    dota += &format!("{:.1} {:.1} ", p.x, p.y);
                }
                dota += &format!("{} 0\n", s.label.replace(' ', "_"));
                n += 1;
            }
            let _ = std::fs::write(ydir.join(format!("{stem}.txt")), y);
            let _ = std::fs::write(sdir.join(format!("{stem}.txt")), ys);
            let _ = std::fs::write(odir.join(format!("{stem}.txt")), yo);
            let _ = std::fs::write(tdir.join(format!("{stem}.txt")), dota);
            let _ = std::fs::write(pdir.join(format!("{stem}.txt")), yp);
            let _ = std::fs::write(
                jdir.join(format!("{stem}.json")),
                serde_json::to_string_pretty(
                    &serde_json::json!({"imagePath": img.file_name().and_then(|n| n.to_str()), "imageWidth": w, "imageHeight": h, "shapes": shapes}),
                )
                .unwrap_or_default(),
            );
        }
        let categories: Vec<_> = self
            .classes
            .iter()
            .enumerate()
            .map(|(i, c)| {
                if pose_classes.contains(&i) {
                    serde_json::json!({"id": i + 1, "name": c, "keypoints": POSE_NAMES, "skeleton": POSE_EDGES.iter().map(|(a, b)| [a + 1, b + 1]).collect::<Vec<_>>()})
                } else {
                    serde_json::json!({"id": i + 1, "name": c})
                }
            })
            .collect();
        let coco = serde_json::json!({"images": coco_images, "annotations": coco_anns, "categories": categories});
        let _ = std::fs::write(out.join("coco.json"), serde_json::to_string_pretty(&coco).unwrap_or_default());
        let _ = std::fs::write(out.join("classes.txt"), self.classes.join("\n") + "\n");
        self.status = format!("Saved {n} labels to {}", out.display());
    }

    fn set_active_class(&mut self, i: usize) {
        if i >= self.classes.len() {
            return;
        }
        self.active = i;
        if let Some(s) = self.selected {
            self.push_undo();
            let label = self.classes[i].clone();
            if let Some(sh) = self.shapes.get_mut(&self.cur).and_then(|v| v.get_mut(s)) {
                sh.label = label;
            }
        }
    }

    /// Start (or restart for another model size) the segmentation process.
    fn ensure_sam(&mut self, ctx: &egui::Context) {
        let want = if self.sam == 0 { 1 } else { self.sam };
        if self.samc.as_ref().map(|s| s.size == want).unwrap_or(false) {
            return;
        }
        self.samc = None;
        self.sam_encoding = None;
        let home = PathBuf::from(self.home_text.trim());
        let dir = home.join("work/sam2models");
        let enc = dir.join(format!("sam2.1_hiera_{}.encoder.onnx", SAM_SIZES[want]));
        let dec = dir.join(format!("sam2.1_hiera_{}.decoder.onnx", SAM_SIZES[want]));
        let mut cmd = Command::new(home.join("rust/target/release/labelcli"));
        cmd.arg("sam-serve").arg(enc).arg(dec).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        if self.cuda {
            let capi = home.join("ortgpu13/onnxruntime/capi");
            let ld = format!("{}:{}:{}", home.join("ortgpu13/nvidia/cu13/lib").display(), home.join("ortgpu13/nvidia/cudnn/lib").display(), capi.display());
            cmd.env("ORT_DYLIB_PATH", capi.join("libonnxruntime.so.1.31.0")).env("LD_LIBRARY_PATH", ld).env("LABEL_EP", "cuda");
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                self.status = format!("Cannot start the segmentation model: {e}");
                return;
            }
        };
        let (Some(stdin), Some(out)) = (child.stdin.take(), child.stdout.take()) else { return };
        let (tx, rx) = channel();
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                let v: serde_json::Value = serde_json::from_str(&line).unwrap_or(serde_json::Value::Null);
                let msg = if v["ready"].as_bool() == Some(true) {
                    SamMsg::Ready
                } else if v["encoded"].as_bool() == Some(true) {
                    SamMsg::Encoded
                } else if let Some(p) = v["polygon"].as_array() {
                    SamMsg::Mask(p.iter().filter_map(|q| Some(Pos2::new(q[0].as_f64()? as f32, q[1].as_f64()? as f32))).collect())
                } else {
                    SamMsg::Error(v["error"].as_str().unwrap_or("error").to_string())
                };
                let _ = tx.send(msg);
                ctx2.request_repaint();
            }
        });
        self.samc = Some(Sam { child, stdin, rx, size: want, ready: false, encoded_for: None });
        self.status = "Loading the segmentation model...".into();
    }

    fn sam_send(&mut self, v: serde_json::Value) {
        if let Some(s) = &mut self.samc {
            let _ = writeln!(s.stdin, "{v}");
            let _ = s.stdin.flush();
        }
    }

    fn sam_encode(&mut self) {
        if !self.samc.as_ref().map(|s| s.ready).unwrap_or(false) {
            return;
        }
        let Some(path) = self.images.get(self.cur).cloned() else { return };
        self.sam_encoding = Some(self.cur);
        if let Some(s) = &mut self.samc {
            s.encoded_for = None;
        }
        self.sam_send(serde_json::json!({"cmd": "encode", "image": path.display().to_string()}));
        self.status = "Preparing this image...".into();
    }

    fn sam_decode(&mut self) {
        let encoded = self.samc.as_ref().map(|s| s.encoded_for == Some(self.cur)).unwrap_or(false);
        if !encoded || (self.sam_box.is_none() && self.sam_points.is_empty()) {
            return;
        }
        let pts: Vec<serde_json::Value> = self.sam_points.iter().map(|(p, pos)| serde_json::json!([p[0], p[1], if *pos { 1 } else { 0 }])).collect();
        self.sam_send(serde_json::json!({"cmd": "decode", "box": self.sam_box, "points": pts}));
    }

    fn clear_smart(&mut self) {
        self.sam_box = None;
        self.sam_points.clear();
        self.sam_preview = None;
    }

    /// Keep the current segmentation preview as a polygon of the active class.
    fn accept_smart(&mut self) {
        let Some(pts) = self.sam_preview.take() else { return };
        if self.classes.is_empty() {
            self.classes.push("object".to_string());
            self.active = 0;
        }
        self.push_undo();
        let label = self.classes[self.active.min(self.classes.len() - 1)].clone();
        let list = self.shapes.entry(self.cur).or_default();
        list.push(Shape { label, pts, poly: true, obb: false, kps: Vec::new(), score: None });
        self.selected = Some(list.len() - 1);
        self.clear_smart();
    }

    /// Keep the current segmentation preview as the smallest rotated rectangle around it.
    fn accept_smart_obb(&mut self) {
        let Some(pts) = self.sam_preview.take() else { return };
        if self.classes.is_empty() {
            self.classes.push("object".to_string());
            self.active = 0;
        }
        self.push_undo();
        let label = self.classes[self.active.min(self.classes.len() - 1)].clone();
        let list = self.shapes.entry(self.cur).or_default();
        list.push(Shape { label, pts: min_area_rect(&pts), poly: true, obb: true, kps: Vec::new(), score: None });
        self.selected = Some(list.len() - 1);
        self.clear_smart();
    }

    /// Keep the placed keypoints as one pose instance of the active class.
    fn finish_pose(&mut self) {
        if !self.pose_pts.iter().any(|k| k.v > 0) {
            self.pose_pts.clear();
            return;
        }
        let mut kps = std::mem::take(&mut self.pose_pts);
        while kps.len() < POSE_NAMES.len() {
            kps.push(Kp { p: Pos2::ZERO, v: 0 });
        }
        if self.classes.is_empty() {
            self.classes.push("person".to_string());
            self.active = 0;
        }
        self.push_undo();
        let label = self.classes[self.active.min(self.classes.len() - 1)].clone();
        let mut shape = Shape { label, pts: Vec::new(), poly: false, obb: false, kps, score: None };
        shape.sync_pose_box();
        let list = self.shapes.entry(self.cur).or_default();
        list.push(shape);
        self.selected = Some(list.len() - 1);
    }

    /// Box -> rotated box, polygon -> its smallest rotated rectangle, rotated box -> plain box.
    fn convert_selected(&mut self) {
        let Some(s) = self.selected else { return };
        if self.shapes.get(&self.cur).and_then(|l| l.get(s)).map(|sh| !sh.kps.is_empty()).unwrap_or(false) {
            return;
        }
        self.push_undo();
        let cur = self.cur;
        if let Some(sh) = self.shapes.get_mut(&cur).and_then(|l| l.get_mut(s)) {
            if sh.obb {
                sh.pts = rect_pts(sh.bbox());
                sh.obb = false;
                sh.poly = false;
            } else {
                sh.pts = min_area_rect(&sh.pts);
                sh.obb = true;
                sh.poly = true;
            }
        }
    }

    /// Close the polygon being drawn and add it as a shape of the active class.
    fn finish_polygon(&mut self) {
        if self.poly_pts.len() < 3 {
            return;
        }
        if self.classes.is_empty() {
            self.classes.push("object".to_string());
            self.active = 0;
        }
        self.push_undo();
        let label = self.classes[self.active.min(self.classes.len() - 1)].clone();
        let pts = std::mem::take(&mut self.poly_pts);
        let list = self.shapes.entry(self.cur).or_default();
        list.push(Shape { label, pts, poly: true, obb: false, kps: Vec::new(), score: None });
        self.selected = Some(list.len() - 1);
    }

    fn delete_selected(&mut self) {
        if let Some(s) = self.selected.take() {
            self.push_undo();
            if let Some(l) = self.shapes.get_mut(&self.cur) {
                if s < l.len() {
                    l.remove(s);
                }
            }
        }
    }

    fn zoom_about(&mut self, factor: f32, canvas: Rect, at: Pos2) {
        if self.img_size.x <= 0.0 {
            return;
        }
        let fit = ((canvas.width() - 48.0) / self.img_size.x).min((canvas.height() - 48.0) / self.img_size.y);
        let old = fit * self.zoom;
        let origin = canvas.center() - self.img_size * old * 0.5 + self.pan;
        let img_pt = ((at - origin) / old).to_pos2();
        self.zoom = (self.zoom * factor).clamp(0.3, 24.0);
        let new = fit * self.zoom;
        let want_origin: Pos2 = at - img_pt.to_vec2() * new;
        let base: Pos2 = canvas.center() - self.img_size * new * 0.5;
        self.pan = want_origin - base;
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        // background jobs
        if let Some(rx) = &self.job {
            if let Ok(res) = rx.try_recv() {
                self.job = None;
                match res {
                    Ok(out) => self.load_annotations(&out, ctx),
                    Err(e) => self.status = format!("Auto-label failed: {e}"),
                }
            }
        }
        if self.first_frame {
            self.first_frame = false;
            if !self.folder_text.is_empty() {
                self.open_folder(ctx);
            }
        }
        let mut agent_msgs = vec![];
        if let Some(rx) = &self.agent_rx {
            while let Ok(m) = rx.try_recv() {
                agent_msgs.push(m);
            }
        }
        for m in agent_msgs {
            match m {
                AgentMsg::Line(l) => {
                    if !l.trim().is_empty() && !l.trim_start().starts_with(['{', '}', '[', ']', '"']) {
                        self.agent_log.push(l);
                    }
                }
                AgentMsg::Done(Ok(out)) => {
                    self.agent_rx = None;
                    let classes: Vec<String> = std::fs::read_to_string(out.join("classes.txt")).unwrap_or_default().lines().map(|s| s.to_string()).collect();
                    self.load_yolo(&out.join("dataset/labels"), &classes, ctx);
                }
                AgentMsg::Done(Err(e)) => {
                    self.agent_rx = None;
                    self.status = format!("Agent failed: {e}");
                }
            }
        }

        // keyboard
        let typing = ctx.wants_keyboard_input();
        let mut nav = 0i32;
        let (mut del, mut undo, mut save, mut fit, mut esc) = (false, false, false, false, false);
        let mut tool_key: Option<Tool> = None;
        let mut class_key: Option<usize> = None;
        let mut zoom_key = 0i32;
        let mut enter = false;
        let mut key_r = false;
        let mut key_o = false;
        let mut key_n = false;
        ctx.input(|i| {
            if !typing {
                if i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::D) {
                    nav = 1;
                }
                if i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::A) {
                    nav = -1;
                }
                del = i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace);
                fit = i.key_pressed(Key::F);
                esc = i.key_pressed(Key::Escape);
                enter = i.key_pressed(Key::Enter);
                if i.key_pressed(Key::V) {
                    tool_key = Some(Tool::Select);
                }
                if i.key_pressed(Key::P) {
                    tool_key = Some(Tool::Polygon);
                }
                if i.key_pressed(Key::S) && !i.modifiers.command {
                    tool_key = Some(Tool::Smart);
                }
                key_r = i.key_pressed(Key::R);
                key_o = i.key_pressed(Key::O);
                key_n = i.key_pressed(Key::N);
                if i.key_pressed(Key::K) {
                    tool_key = Some(Tool::Pose);
                }
                if i.key_pressed(Key::B) {
                    tool_key = Some(Tool::Box);
                }
                if i.key_pressed(Key::H) {
                    tool_key = Some(Tool::Pan);
                }
                if i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals) {
                    zoom_key = 1;
                }
                if i.key_pressed(Key::Minus) {
                    zoom_key = -1;
                }
                for (k, n) in [
                    (Key::Num1, 0),
                    (Key::Num2, 1),
                    (Key::Num3, 2),
                    (Key::Num4, 3),
                    (Key::Num5, 4),
                    (Key::Num6, 5),
                    (Key::Num7, 6),
                    (Key::Num8, 7),
                    (Key::Num9, 8),
                ] {
                    if i.key_pressed(k) {
                        class_key = Some(n);
                    }
                }
            }
            undo = i.modifiers.command && i.key_pressed(Key::Z);
            save = i.modifiers.command && i.key_pressed(Key::S);
        });
        if nav != 0 && !self.images.is_empty() {
            let n = self.images.len() as i32;
            let next = (self.cur as i32 + nav).rem_euclid(n) as usize;
            self.goto(ctx, next);
        }
        if key_r {
            if self.tool == Tool::Smart && self.sam_preview.is_some() {
                self.accept_smart_obb();
            } else {
                tool_key = Some(Tool::Obb);
            }
        }
        if key_o {
            self.convert_selected();
        }
        if key_n && self.tool == Tool::Pose {
            self.pose_pts.push(Kp { p: Pos2::ZERO, v: 0 });
            if self.pose_pts.len() >= POSE_NAMES.len() {
                self.finish_pose();
            }
        }
        if self.tool != Tool::Pose {
            self.pose_pts.clear();
        }
        if let Some(t) = tool_key {
            self.tool = t;
        }
        if self.tool != Tool::Polygon {
            self.poly_pts.clear();
        }
        if self.tool != Tool::Smart {
            self.clear_smart();
        } else {
            self.ensure_sam(ctx);
            let waiting = self.samc.as_ref().map(|s| s.ready && s.encoded_for != Some(self.cur)).unwrap_or(false) && self.sam_encoding != Some(self.cur);
            if waiting {
                self.sam_encode();
            }
        }
        let mut sam_msgs = vec![];
        if let Some(s) = &self.samc {
            while let Ok(m) = s.rx.try_recv() {
                sam_msgs.push(m);
            }
        }
        for m in sam_msgs {
            match m {
                SamMsg::Ready => {
                    if let Some(s) = &mut self.samc {
                        s.ready = true;
                    }
                    self.sam_encode();
                }
                SamMsg::Encoded => {
                    let idx = self.sam_encoding;
                    if let Some(s) = &mut self.samc {
                        s.encoded_for = idx;
                    }
                    self.status = "Click an object or drag a box".into();
                    self.sam_decode();
                }
                SamMsg::Mask(p) => self.sam_preview = if p.len() >= 3 { Some(p) } else { None },
                SamMsg::Error(e) => self.status = format!("Segmentation: {e}"),
            }
        }
        if let Some(k) = class_key {
            self.set_active_class(k);
        }
        if fit {
            self.fit();
        }
        if esc {
            self.selected = None;
            self.poly_pts.clear();
            self.pose_pts.clear();
            self.clear_smart();
        }
        if enter && self.tool == Tool::Polygon {
            self.finish_polygon();
        }
        if enter && self.tool == Tool::Smart {
            self.accept_smart();
        }
        if enter && self.tool == Tool::Pose {
            self.finish_pose();
        }
        if undo {
            if let Some((i, list)) = self.undo.pop() {
                self.shapes.insert(i, list);
                self.selected = None;
            }
        }
        if save {
            self.save();
        }
        if del {
            if self.tool == Tool::Smart && (self.sam_box.is_some() || !self.sam_points.is_empty()) {
                if self.sam_points.pop().is_none() {
                    self.sam_box = None;
                }
                self.sam_preview = None;
                self.sam_decode();
            } else if self.tool == Tool::Pose && !self.pose_pts.is_empty() {
                self.pose_pts.pop();
            } else if self.poly_pts.is_empty() {
                self.delete_selected();
            } else {
                self.poly_pts.pop();
            }
        }

        let n_images = self.images.len();
        let counts: Vec<usize> =
            self.classes.iter().map(|c| self.shapes.get(&self.cur).map(|l| l.iter().filter(|s| &s.label == c).count()).unwrap_or(0)).collect();
        let mut go_to: Option<usize> = None;
        let mut do_save = false;
        let mut do_open = false;
        let mut do_auto = false;
        let mut do_agent = false;
        let mut zoom_btn = 0i32;
        let mut do_fit = false;
        self.hover_shape = None;

        // header
        egui::TopBottomPanel::top("header")
            .exact_height(54.0)
            .frame(egui::Frame::none().fill(PANEL).inner_margin(egui::Margin::symmetric(16.0, 0.0)).stroke(Stroke::new(1.0_f32, BORDER)))
            .show(ctx, |ui| {
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.label(RichText::new("Label Studio").size(17.0).strong().color(TEXT));
                    ui.add_space(14.0);
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut self.folder_text)
                            .hint_text("Path to a folder of images")
                            .desired_width(320.0)
                            .margin(Vec2::new(10.0, 7.0)),
                    );
                    if ui.button("Open").clicked() || (r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter))) {
                        do_open = true;
                    }
                    ui.add_space(10.0);
                    if ui.add_enabled(n_images > 0, egui::Button::new("‹")).clicked() {
                        go_to = Some((self.cur + n_images - 1) % n_images.max(1));
                    }
                    ui.label(RichText::new(format!("{} / {}", if n_images == 0 { 0 } else { self.cur + 1 }, n_images)).strong());
                    if ui.add_enabled(n_images > 0, egui::Button::new("›")).clicked() {
                        go_to = Some((self.cur + 1) % n_images.max(1));
                    }
                    if let Some(p) = self.images.get(self.cur) {
                        ui.label(RichText::new(p.file_name().and_then(|n| n.to_str()).unwrap_or("")).color(MUTED));
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if primary(ui, "Save", n_images > 0).clicked() {
                            do_save = true;
                        }
                        if !self.status.is_empty() {
                            ui.label(RichText::new(&self.status).size(13.0).color(MUTED));
                        }
                    });
                });
            });

        // filmstrip
        egui::TopBottomPanel::bottom("strip")
            .exact_height(108.0)
            .frame(egui::Frame::none().fill(PANEL).inner_margin(egui::Margin::symmetric(12.0, 10.0)).stroke(Stroke::new(1.0_f32, BORDER)))
            .show(ctx, |ui| {
                let mut to_load: Vec<usize> = vec![];
                egui::ScrollArea::horizontal().id_salt("strip").auto_shrink([false, false]).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        for i in 0..n_images {
                            let (rect, resp) = ui.allocate_exact_size(Vec2::splat(82.0), Sense::click());
                            if ui.is_rect_visible(rect) {
                                ui.painter().rect_filled(rect, 6.0, PANEL2);
                                if let Some(t) = self.thumbs.get(&i) {
                                    ui.painter().image(t.id(), rect.shrink(2.0), Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                                } else {
                                    to_load.push(i);
                                }
                                let n = self.shapes.get(&i).map(|l| l.len()).unwrap_or(0);
                                if n > 0 {
                                    let chip = Rect::from_min_size(rect.right_bottom() - Vec2::new(26.0, 20.0), Vec2::new(24.0, 18.0));
                                    ui.painter().rect_filled(chip, 5.0, Color32::from_black_alpha(190));
                                    ui.painter().text(chip.center(), Align2::CENTER_CENTER, n.to_string(), FontId::proportional(11.0), Color32::WHITE);
                                }
                                let stroke = if i == self.cur {
                                    Stroke::new(2.5_f32, ACCENT)
                                } else if resp.hovered() {
                                    Stroke::new(1.5_f32, MUTED)
                                } else {
                                    Stroke::new(1.0_f32, BORDER)
                                };
                                ui.painter().rect_stroke(rect, 6.0, stroke);
                            }
                            if i == self.cur && self.scroll_strip {
                                resp.scroll_to_me(Some(Align::Center));
                            }
                            if resp.clicked() {
                                go_to = Some(i);
                            }
                        }
                    });
                });
                self.scroll_strip = false;
                for i in to_load.into_iter().take(4) {
                    self.load_thumb(ctx, i);
                }
                if self.thumbs.len() < n_images {
                    ctx.request_repaint();
                }
            });

        // tool rail
        egui::SidePanel::left("rail")
            .exact_width(68.0)
            .resizable(false)
            .frame(egui::Frame::none().fill(PANEL).inner_margin(egui::Margin::symmetric(11.0, 14.0)).stroke(Stroke::new(1.0_f32, BORDER)))
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                if tool_button(ui, Icon::Select, self.tool == Tool::Select, "Select and edit (V)").clicked() {
                    self.tool = Tool::Select;
                }
                if tool_button(ui, Icon::Box, self.tool == Tool::Box, "Draw box (B)").clicked() {
                    self.tool = Tool::Box;
                }
                if tool_button(ui, Icon::Obb, self.tool == Tool::Obb, "Draw rotated box (R), rotate with the round handle, O converts the selection").clicked()
                {
                    self.tool = Tool::Obb;
                }
                if tool_button(ui, Icon::Polygon, self.tool == Tool::Polygon, "Draw polygon (P)").clicked() {
                    self.tool = Tool::Polygon;
                }
                if tool_button(ui, Icon::Smart, self.tool == Tool::Smart, "Smart select with the segmentation model (S)").clicked() {
                    self.tool = Tool::Smart;
                }
                if tool_button(ui, Icon::Pose, self.tool == Tool::Pose, "Pose keypoints (K): click each joint in order, right-click for hidden, N to skip")
                    .clicked()
                {
                    self.tool = Tool::Pose;
                }
                if tool_button(ui, Icon::Pan, self.tool == Tool::Pan, "Pan (H)").clicked() {
                    self.tool = Tool::Pan;
                }
                ui.add_space(10.0);
                ui.separator();
                ui.add_space(4.0);
                if tool_button(ui, Icon::ZoomIn, false, "Zoom in (+)").clicked() {
                    zoom_btn = 1;
                }
                if tool_button(ui, Icon::ZoomOut, false, "Zoom out (-)").clicked() {
                    zoom_btn = -1;
                }
                if tool_button(ui, Icon::Fit, false, "Fit to view (F)").clicked() {
                    do_fit = true;
                }
            });

        // right sidebar
        egui::SidePanel::right("side").exact_width(332.0).resizable(false).frame(egui::Frame::none().fill(PANEL).inner_margin(egui::Margin::same(14.0)).stroke(Stroke::new(1.0_f32, BORDER))).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for (t, name) in [(Tab::Annotate, "Annotate"), (Tab::Auto, "Auto-label"), (Tab::Agent, "Agent")] {
                    if ui.selectable_label(self.tab == t, RichText::new(name).strong()).clicked() {
                        self.tab = t;
                    }
                }
            });
            ui.separator();
            match self.tab {
                Tab::Annotate => {
                    section(ui, "Classes");
                    let w = ui.available_width();
                    let mut pick: Option<usize> = None;
                    for (i, c) in self.classes.iter().enumerate() {
                        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 34.0), Sense::click());
                        let active = i == self.active;
                        if active {
                            ui.painter().rect_filled(rect, 8.0, ACCENT.gamma_multiply(0.28));
                            ui.painter().rect_stroke(rect, 8.0, Stroke::new(1.0_f32, ACCENT));
                        } else if resp.hovered() {
                            ui.painter().rect_filled(rect, 8.0, PANEL2);
                        }
                        ui.painter().circle_filled(rect.left_center() + Vec2::new(16.0, 0.0), 6.0, class_color(&self.classes, c));
                        ui.painter().text(rect.left_center() + Vec2::new(32.0, 0.0), Align2::LEFT_CENTER, c, FontId::proportional(14.0), TEXT);
                        ui.painter().text(rect.right_center() - Vec2::new(12.0, 0.0), Align2::RIGHT_CENTER, format!("{}  [{}]", counts.get(i).copied().unwrap_or(0), i + 1), FontId::proportional(12.0), MUTED);
                        if resp.clicked() {
                            pick = Some(i);
                        }
                    }
                    if self.classes.is_empty() {
                        ui.label(RichText::new("No classes yet. Auto-label, run the agent, or add one below.").color(MUTED).size(13.0));
                    }
                    if let Some(i) = pick {
                        self.set_active_class(i);
                    }
                    ui.horizontal(|ui| {
                        let r = ui.add(egui::TextEdit::singleline(&mut self.new_class).hint_text("New class").desired_width(ui.available_width() - 76.0).margin(Vec2::new(10.0, 7.0)));
                        if (ui.button("Add").clicked() || (r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)))) && !self.new_class.trim().is_empty() {
                            let n = self.new_class.trim().to_string();
                            self.active = self.class_index(&n);
                            self.new_class.clear();
                        }
                    });
                    ui.add_space(6.0);
                    let n_shapes = self.shapes.get(&self.cur).map(|l| l.len()).unwrap_or(0);
                    section(ui, &format!("Annotations on this image ({n_shapes})"));
                    let mut select: Option<usize> = None;
                    let mut remove: Option<usize> = None;
                    egui::ScrollArea::vertical().id_salt("layers").auto_shrink([false, false]).show(ui, |ui| {
                        let w = ui.available_width();
                        if let Some(list) = self.shapes.get(&self.cur) {
                            for (i, s) in list.iter().enumerate() {
                                let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 32.0), Sense::click());
                                let sel = self.selected == Some(i);
                                if sel {
                                    ui.painter().rect_filled(rect, 8.0, ACCENT.gamma_multiply(0.28));
                                } else if resp.hovered() {
                                    ui.painter().rect_filled(rect, 8.0, PANEL2);
                                }
                                if resp.hovered() {
                                    self.hover_shape = Some(i);
                                }
                                let col = class_color(&self.classes, &s.label);
                                ui.painter().rect_filled(Rect::from_center_size(rect.left_center() + Vec2::new(14.0, 0.0), Vec2::splat(12.0)), 3.0, col);
                                let text = match s.score {
                                    Some(sc) => format!("{}   {:.2}", s.label, sc),
                                    None => s.label.clone(),
                                };
                                ui.painter().text(rect.left_center() + Vec2::new(30.0, 0.0), Align2::LEFT_CENTER, text, FontId::proportional(13.0), TEXT);
                                let del_rect = Rect::from_center_size(rect.right_center() - Vec2::new(18.0, 0.0), Vec2::splat(24.0));
                                let del = ui.interact(del_rect, ui.id().with(("del", i)), Sense::click());
                                if del.hovered() {
                                    ui.painter().rect_filled(del_rect, 6.0, HOVER);
                                }
                                ui.painter().text(del_rect.center(), Align2::CENTER_CENTER, "×", FontId::proportional(17.0), MUTED);
                                if del.clicked() {
                                    remove = Some(i);
                                } else if resp.clicked() {
                                    select = Some(i);
                                }
                            }
                        }
                    });
                    if let Some(i) = select {
                        self.selected = Some(i);
                    }
                    if let Some(i) = remove {
                        self.selected = Some(i);
                        self.delete_selected();
                    }
                }
                Tab::Auto => {
                    section(ui, "What to find");
                    ui.add(egui::TextEdit::singleline(&mut self.prompt).hint_text("e.g. hard hat. head").desired_width(f32::INFINITY).margin(Vec2::new(10.0, 8.0)));
                    ui.label(RichText::new("Separate several things with a period.").size(12.0).color(MUTED));
                    section(ui, "Detection threshold");
                    ui.spacing_mut().slider_width = ui.available_width() - 74.0;
                    ui.add(egui::Slider::new(&mut self.threshold, 0.05..=0.9).fixed_decimals(2));
                    section(ui, "Segmenter");
                    egui::ComboBox::from_id_salt("sam").width(ui.available_width()).selected_text(SAM_SIZES[self.sam]).show_ui(ui, |ui| {
                        for (i, n) in SAM_SIZES.iter().enumerate() {
                            ui.selectable_value(&mut self.sam, i, *n);
                        }
                    });
                    section(ui, "Device");
                    egui::ComboBox::from_id_salt("dev").width(ui.available_width()).selected_text(if self.cuda { "GPU (CUDA)" } else { "CPU" }).show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.cuda, true, "GPU (CUDA)");
                        ui.selectable_value(&mut self.cuda, false, "CPU");
                    });
                    ui.add_space(12.0);
                    let busy = self.job.is_some();
                    let label = if busy { "Labelling...".to_string() } else { format!("Auto-label {n_images} images") };
                    if ui.add_sized([ui.available_width(), 38.0], egui::Button::new(RichText::new(label).color(Color32::WHITE).strong()).fill(if busy { PANEL2 } else { ACCENT })).clicked() && !busy {
                        do_auto = true;
                    }
                    if busy {
                        ui.horizontal(|ui| {
                            ui.add(egui::Spinner::new());
                            ui.label(RichText::new("Working on the whole folder").color(MUTED));
                        });
                    }
                }
                Tab::Agent => {
                    section(ui, "Describe the whole job");
                    ui.add(egui::TextEdit::multiline(&mut self.sentence).hint_text("e.g. Label every worker's hard hat, and flag anyone who is not wearing one.").desired_width(f32::INFINITY).desired_rows(4).margin(Vec2::new(10.0, 8.0)));
                    ui.label(RichText::new("The agent plans the classes, labels every image, checks each box with a vision-language model, exports a YOLO dataset and trains a small detector.").size(12.0).color(MUTED));
                    ui.add_space(8.0);
                    let busy = self.agent_rx.is_some();
                    if ui.add_sized([ui.available_width(), 38.0], egui::Button::new(RichText::new(if busy { "Agent running..." } else { "Run agent" }).color(Color32::WHITE).strong()).fill(if busy { PANEL2 } else { ACCENT })).clicked() && !busy {
                        do_agent = true;
                    }
                    if busy {
                        ui.horizontal(|ui| {
                            ui.add(egui::Spinner::new());
                            ui.label(RichText::new("Working").color(MUTED));
                        });
                    }
                    if !self.agent_log.is_empty() {
                        section(ui, "Progress");
                        for l in self.agent_log.iter().rev().take(12).rev() {
                            ui.label(RichText::new(l).monospace().size(12.0).color(MUTED));
                        }
                    }
                }
            }
        });

        // canvas
        egui::CentralPanel::default().frame(egui::Frame::none().fill(BG)).show(ctx, |ui| {
            let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
            let Some(tex) = self.tex.clone() else {
                ui.painter().text(
                    rect.center() - Vec2::new(0.0, 12.0),
                    Align2::CENTER_CENTER,
                    "Open a folder of images to start",
                    FontId::proportional(20.0),
                    TEXT,
                );
                ui.painter().text(
                    rect.center() + Vec2::new(0.0, 16.0),
                    Align2::CENTER_CENTER,
                    "Type a path in the header and press Open",
                    FontId::proportional(14.0),
                    MUTED,
                );
                return;
            };
            if resp.hovered() {
                let sc = ui.input(|i| i.smooth_scroll_delta.y);
                if sc != 0.0 {
                    if let Some(p) = resp.hover_pos() {
                        self.zoom_about((sc * 0.0016).exp(), rect, p);
                    }
                }
            }
            let fit = ((rect.width() - 48.0) / self.img_size.x).min((rect.height() - 48.0) / self.img_size.y);
            let scale = fit * self.zoom;
            let origin = rect.center() - self.img_size * scale * 0.5 + self.pan;
            let to_screen = |p: Pos2| origin + p.to_vec2() * scale;
            let img_of = |p: Pos2| ((p - origin) / scale).to_pos2();
            let bounds = Rect::from_min_size(Pos2::ZERO, self.img_size);
            let pointer = resp.interact_pointer_pos().or(resp.hover_pos());

            if resp.dragged_by(PointerButton::Middle) || resp.dragged_by(PointerButton::Secondary) {
                self.pan += resp.drag_delta();
            }
            if resp.drag_started_by(PointerButton::Primary) {
                if let Some(sp) = ui.input(|i| i.pointer.press_origin()).or(resp.interact_pointer_pos()) {
                    let p = img_of(sp);
                    match self.tool {
                        Tool::Box | Tool::Obb | Tool::Smart => self.drag = Drag::Draw(p),
                        Tool::Pan | Tool::Polygon | Tool::Pose => self.drag = Drag::Pan,
                        Tool::Select => {
                            let mut mode = Drag::None;
                            if let Some(si) = self.selected {
                                if let Some(sh) = self.shapes.get(&self.cur).and_then(|l| l.get(si)) {
                                    if !sh.kps.is_empty() {
                                        for (k, kp) in sh.kps.iter().enumerate() {
                                            if kp.v > 0 && (to_screen(kp.p) - sp).length() < 10.0 {
                                                mode = Drag::Kp(k);
                                                break;
                                            }
                                        }
                                    } else if sh.obb && sh.pts.len() == 4 {
                                        let (m, out) = obb_top(&sh.pts);
                                        let handle = to_screen(m) + out * 26.0;
                                        if (handle - sp).length() < 12.0 {
                                            let c = centroid(&sh.pts);
                                            mode = Drag::Rotate(c, (p.y - c.y).atan2(p.x - c.x));
                                        } else {
                                            for (k, c) in sh.pts.iter().enumerate() {
                                                if (to_screen(*c) - sp).length() < 10.0 {
                                                    mode = Drag::ResizeObb(k);
                                                    break;
                                                }
                                            }
                                        }
                                    } else if sh.poly {
                                        for (k, c) in sh.pts.iter().enumerate() {
                                            if (to_screen(*c) - sp).length() < 10.0 {
                                                mode = Drag::Vertex(k);
                                                break;
                                            }
                                        }
                                    } else {
                                        let b = sh.bbox();
                                        let cs = [b.left_top(), b.right_top(), b.right_bottom(), b.left_bottom()];
                                        for (k, c) in cs.iter().enumerate() {
                                            if (to_screen(*c) - sp).length() < 11.0 {
                                                mode = Drag::Resize(cs[(k + 2) % 4]);
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            if matches!(mode, Drag::None) {
                                if let Some(hit) = self.hit_test(p) {
                                    self.selected = Some(hit);
                                    mode = Drag::Move(p);
                                }
                            }
                            if matches!(mode, Drag::None) {
                                self.selected = None;
                                mode = Drag::Pan;
                            } else {
                                self.push_undo();
                            }
                            self.drag = mode;
                        }
                    }
                }
            }
            if resp.dragged_by(PointerButton::Primary) {
                match self.drag {
                    Drag::Pan => self.pan += resp.drag_delta(),
                    Drag::Move(last) => {
                        if let (Some(sp), Some(si)) = (pointer, self.selected) {
                            let p = img_of(sp);
                            let d = p - last;
                            let cur = self.cur;
                            if let Some(sh) = self.shapes.get_mut(&cur).and_then(|l| l.get_mut(si)) {
                                let b = sh.bbox();
                                let dx = d.x.clamp(bounds.left() - b.left(), bounds.right() - b.right());
                                let dy = d.y.clamp(bounds.top() - b.top(), bounds.bottom() - b.bottom());
                                for pt in sh.pts.iter_mut() {
                                    *pt += Vec2::new(dx, dy);
                                }
                                for kp in sh.kps.iter_mut() {
                                    if kp.v > 0 {
                                        kp.p += Vec2::new(dx, dy);
                                    }
                                }
                                self.drag = Drag::Move(last + Vec2::new(dx, dy));
                            }
                        }
                    }
                    Drag::Kp(k) => {
                        if let (Some(sp), Some(si)) = (pointer, self.selected) {
                            let p = img_of(sp);
                            let p = Pos2::new(p.x.clamp(0.0, self.img_size.x), p.y.clamp(0.0, self.img_size.y));
                            let cur = self.cur;
                            if let Some(sh) = self.shapes.get_mut(&cur).and_then(|l| l.get_mut(si)) {
                                if let Some(kp) = sh.kps.get_mut(k) {
                                    kp.p = p;
                                }
                                sh.sync_pose_box();
                            }
                        }
                    }
                    Drag::Rotate(c, last) => {
                        if let (Some(sp), Some(si)) = (pointer, self.selected) {
                            let p = img_of(sp);
                            let ang = (p.y - c.y).atan2(p.x - c.x);
                            let cur = self.cur;
                            if let Some(sh) = self.shapes.get_mut(&cur).and_then(|l| l.get_mut(si)) {
                                for pt in sh.pts.iter_mut() {
                                    *pt = rotate_about(*pt, c, ang - last);
                                }
                            }
                            self.drag = Drag::Rotate(c, ang);
                        }
                    }
                    Drag::ResizeObb(k) => {
                        if let (Some(sp), Some(si)) = (pointer, self.selected) {
                            let p = img_of(sp);
                            let cur = self.cur;
                            if let Some(sh) = self.shapes.get_mut(&cur).and_then(|l| l.get_mut(si)) {
                                if sh.pts.len() == 4 {
                                    let (e1, e2) = (sh.pts[1] - sh.pts[0], sh.pts[3] - sh.pts[0]);
                                    if e1.length() > 1e-3 && e2.length() > 1e-3 {
                                        let (u, v) = (e1 / e1.length(), e2 / e2.length());
                                        let a = sh.pts[(k + 2) % 4];
                                        let dot = |q: Pos2, w: Vec2| q.x * w.x + q.y * w.y;
                                        let (au, av, pu, pv) = (dot(a, u), dot(a, v), dot(p, u), dot(p, v));
                                        let (u0, u1, v0, v1) = (au.min(pu), au.max(pu), av.min(pv), av.max(pv));
                                        if u1 - u0 > 2.0 && v1 - v0 > 2.0 {
                                            let at = |uc: f32, vc: f32| Pos2::new(u.x * uc + v.x * vc, u.y * uc + v.y * vc);
                                            sh.pts = vec![at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Drag::Vertex(k) => {
                        if let (Some(sp), Some(si)) = (pointer, self.selected) {
                            let p = img_of(sp);
                            let p = Pos2::new(p.x.clamp(0.0, self.img_size.x), p.y.clamp(0.0, self.img_size.y));
                            let cur = self.cur;
                            if let Some(pt) = self.shapes.get_mut(&cur).and_then(|l| l.get_mut(si)).and_then(|sh| sh.pts.get_mut(k)) {
                                *pt = p;
                            }
                        }
                    }
                    Drag::Resize(anchor) => {
                        if let (Some(sp), Some(si)) = (pointer, self.selected) {
                            let p = img_of(sp);
                            let p = Pos2::new(p.x.clamp(0.0, self.img_size.x), p.y.clamp(0.0, self.img_size.y));
                            let cur = self.cur;
                            if let Some(sh) = self.shapes.get_mut(&cur).and_then(|l| l.get_mut(si)) {
                                sh.pts = rect_pts(Rect::from_two_pos(anchor, p));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if resp.drag_stopped() {
                if let Drag::Draw(a) = self.drag {
                    if let Some(sp) = pointer {
                        let r = Rect::from_two_pos(a, img_of(sp)).intersect(bounds);
                        if self.tool == Tool::Smart {
                            if r.width() >= 4.0 && r.height() >= 4.0 {
                                self.sam_box = Some([r.min.x, r.min.y, r.max.x, r.max.y]);
                                self.sam_decode();
                            }
                        } else if r.width() >= 3.0 && r.height() >= 3.0 {
                            if self.classes.is_empty() {
                                self.classes.push("object".to_string());
                                self.active = 0;
                            }
                            self.push_undo();
                            let label = self.classes[self.active.min(self.classes.len() - 1)].clone();
                            let list = self.shapes.entry(self.cur).or_default();
                            let rotated = self.tool == Tool::Obb;
                            list.push(Shape { label, pts: rect_pts(r), poly: rotated, obb: rotated, kps: Vec::new(), score: None });
                            self.selected = Some(list.len() - 1);
                        }
                    }
                }
                self.drag = Drag::None;
            }
            if self.tool == Tool::Pose && (resp.clicked_by(PointerButton::Primary) || resp.clicked_by(PointerButton::Secondary)) {
                if let Some(sp) = resp.interact_pointer_pos() {
                    let p = img_of(sp);
                    if bounds.contains(p) {
                        self.pose_pts.push(Kp { p, v: if resp.clicked_by(PointerButton::Primary) { 2 } else { 1 } });
                        if self.pose_pts.len() >= POSE_NAMES.len() {
                            self.finish_pose();
                        }
                    }
                }
            }
            if self.tool == Tool::Smart && (resp.clicked_by(PointerButton::Primary) || resp.clicked_by(PointerButton::Secondary)) {
                if let Some(sp) = resp.interact_pointer_pos() {
                    let p = img_of(sp);
                    if bounds.contains(p) {
                        self.sam_points.push(([p.x, p.y], resp.clicked_by(PointerButton::Primary)));
                        self.sam_decode();
                    }
                }
            }
            if self.tool == Tool::Polygon && resp.clicked_by(PointerButton::Primary) {
                if let Some(sp) = resp.interact_pointer_pos() {
                    let p = img_of(sp);
                    let p = Pos2::new(p.x.clamp(0.0, self.img_size.x), p.y.clamp(0.0, self.img_size.y));
                    if resp.double_clicked() {
                        self.poly_pts.pop();
                        self.finish_polygon();
                    } else if self.poly_pts.len() >= 3 && (to_screen(self.poly_pts[0]) - sp).length() < 12.0 {
                        self.finish_polygon();
                    } else {
                        self.poly_pts.push(p);
                    }
                }
            }
            if resp.clicked_by(PointerButton::Primary) && self.tool == Tool::Select {
                if let Some(sp) = resp.interact_pointer_pos() {
                    self.selected = self.hit_test(img_of(sp));
                }
            }

            // cursor
            if resp.hovered() {
                let icon = match (self.tool, self.drag) {
                    (Tool::Box | Tool::Obb | Tool::Polygon | Tool::Smart | Tool::Pose, _) => CursorIcon::Crosshair,
                    (_, Drag::Kp(_)) => CursorIcon::Grabbing,
                    (_, Drag::Rotate(..)) => CursorIcon::Grabbing,
                    (_, Drag::ResizeObb(_)) => CursorIcon::ResizeNwSe,
                    (Tool::Pan, Drag::Pan) | (_, Drag::Pan) => CursorIcon::Grabbing,
                    (Tool::Pan, _) => CursorIcon::Grab,
                    (_, Drag::Move(_)) => CursorIcon::Move,
                    (_, Drag::Resize(_)) => CursorIcon::ResizeNwSe,
                    _ => CursorIcon::Default,
                };
                ctx.set_cursor_icon(icon);
            }

            let painter = ui.painter_at(rect);
            let img_rect = Rect::from_min_size(to_screen(Pos2::ZERO), self.img_size * scale);
            painter.rect_filled(img_rect.expand(1.0), 2.0, Color32::from_black_alpha(120));
            painter.image(tex.id(), img_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

            if let Some(list) = self.shapes.get(&self.cur) {
                for (i, s) in list.iter().enumerate() {
                    let col = class_color(&self.classes, &s.label);
                    let sel = self.selected == Some(i);
                    let hov = self.hover_shape == Some(i);
                    let stroke = Stroke::new(if sel || hov { 3.0 } else { 2.0_f32 }, col);
                    let b = Rect::from_min_max(to_screen(s.bbox().min), to_screen(s.bbox().max));
                    if s.poly {
                        let pts: Vec<Pos2> = s.pts.iter().map(|p| to_screen(*p)).collect();
                        fill_polygon(
                            &painter,
                            &pts,
                            col.gamma_multiply(if sel {
                                0.28
                            } else if hov {
                                0.2
                            } else {
                                0.1
                            }),
                        );
                        painter.add(egui::Shape::closed_line(pts, stroke));
                    } else {
                        let faint = if s.kps.is_empty() { 1.0 } else { 0.35 };
                        painter.rect_filled(
                            b,
                            2.0,
                            col.gamma_multiply(
                                if sel {
                                    0.22
                                } else if hov {
                                    0.16
                                } else {
                                    0.07
                                } * faint,
                            ),
                        );
                        painter.rect_stroke(b, 2.0, Stroke::new(stroke.width * if s.kps.is_empty() { 1.0 } else { 0.6 }, col));
                    }
                    if !s.kps.is_empty() {
                        for (a, bb) in POSE_EDGES {
                            if let (Some(ka), Some(kb)) = (s.kps.get(a), s.kps.get(bb)) {
                                if ka.v > 0 && kb.v > 0 {
                                    painter.line_segment([to_screen(ka.p), to_screen(kb.p)], Stroke::new(2.0_f32, col));
                                }
                            }
                        }
                        for kp in s.kps.iter().filter(|k| k.v > 0) {
                            let q = to_screen(kp.p);
                            if kp.v == 2 {
                                painter.circle_filled(q, 4.5, col);
                                painter.circle_stroke(q, 4.5, Stroke::new(1.5_f32, Color32::WHITE));
                            } else {
                                painter.circle_stroke(q, 4.5, Stroke::new(2.0_f32, col));
                            }
                        }
                    }
                    let text = match s.score {
                        Some(sc) => format!("{}  {:.2}", s.label, sc),
                        None => s.label.clone(),
                    };
                    let galley = painter.layout_no_wrap(text, FontId::proportional(12.0), Color32::from_rgb(12, 12, 16));
                    let chip = Rect::from_min_size(b.left_top() - Vec2::new(0.0, galley.size().y + 6.0), galley.size() + Vec2::new(10.0, 4.0));
                    painter.rect_filled(chip, 4.0, col);
                    painter.galley(chip.min + Vec2::new(5.0, 2.0), galley, Color32::BLACK);
                    if sel && s.kps.is_empty() {
                        let handles: Vec<Pos2> = if s.poly {
                            s.pts.iter().map(|p| to_screen(*p)).collect()
                        } else {
                            vec![b.left_top(), b.right_top(), b.right_bottom(), b.left_bottom()]
                        };
                        let size = if s.poly && s.pts.len() > 24 {
                            4.0
                        } else if s.poly {
                            7.0
                        } else {
                            9.0
                        };
                        for c in handles {
                            painter.rect_filled(Rect::from_center_size(c, Vec2::splat(size)), 2.0, Color32::WHITE);
                            painter.rect_stroke(Rect::from_center_size(c, Vec2::splat(size)), 2.0, Stroke::new(1.5_f32, col));
                        }
                        if s.obb && s.pts.len() == 4 {
                            let (m, out) = obb_top(&s.pts);
                            let (from, to) = (to_screen(m), to_screen(m) + out * 26.0);
                            painter.line_segment([from, to], Stroke::new(1.5_f32, col));
                            painter.circle_filled(to, 6.5, Color32::WHITE);
                            painter.circle_stroke(to, 6.5, Stroke::new(2.0_f32, col));
                        }
                    }
                }
            }
            if self.tool == Tool::Box && resp.hovered() {
                if let Some(p) = resp.hover_pos().or(pointer) {
                    let g = Stroke::new(1.0_f32, Color32::from_white_alpha(90));
                    painter.line_segment([Pos2::new(img_rect.left(), p.y), Pos2::new(img_rect.right(), p.y)], g);
                    painter.line_segment([Pos2::new(p.x, img_rect.top()), Pos2::new(p.x, img_rect.bottom())], g);
                }
            }
            if let (Drag::Draw(a), Some(p)) = (self.drag, pointer) {
                let col = self.classes.get(self.active).map(|c| class_color(&self.classes, c)).unwrap_or(ACCENT);
                let r = Rect::from_two_pos(to_screen(a), p);
                painter.rect_filled(r, 2.0, col.gamma_multiply(0.18));
                painter.rect_stroke(r, 2.0, Stroke::new(2.0_f32, col));
            }
            if self.tool == Tool::Pose {
                let col = self.classes.get(self.active).map(|c| class_color(&self.classes, c)).unwrap_or(ACCENT);
                for (a, bb) in POSE_EDGES {
                    if let (Some(ka), Some(kb)) = (self.pose_pts.get(a), self.pose_pts.get(bb)) {
                        if ka.v > 0 && kb.v > 0 {
                            painter.line_segment([to_screen(ka.p), to_screen(kb.p)], Stroke::new(2.0_f32, col));
                        }
                    }
                }
                for kp in self.pose_pts.iter().filter(|k| k.v > 0) {
                    let q = to_screen(kp.p);
                    painter.circle_filled(q, 4.5, if kp.v == 2 { col } else { Color32::TRANSPARENT });
                    painter.circle_stroke(q, 4.5, Stroke::new(2.0_f32, if kp.v == 2 { Color32::WHITE } else { col }));
                }
            }
            if self.tool == Tool::Smart {
                let col = self.classes.get(self.active).map(|c| class_color(&self.classes, c)).unwrap_or(ACCENT);
                if let Some(poly) = &self.sam_preview {
                    let pts: Vec<Pos2> = poly.iter().map(|p| to_screen(*p)).collect();
                    fill_polygon(&painter, &pts, col.gamma_multiply(0.38));
                    painter.add(egui::Shape::closed_line(pts, Stroke::new(2.0_f32, col)));
                }
                if let Some(b) = self.sam_box {
                    let r = Rect::from_min_max(to_screen(Pos2::new(b[0], b[1])), to_screen(Pos2::new(b[2], b[3])));
                    painter.rect_stroke(r, 2.0, Stroke::new(1.5_f32, Color32::WHITE));
                }
                for (p, positive) in &self.sam_points {
                    let q = to_screen(Pos2::new(p[0], p[1]));
                    let c = if *positive { Color32::from_rgb(52, 211, 130) } else { Color32::from_rgb(255, 99, 110) };
                    painter.circle_filled(q, 6.0, c);
                    painter.circle_stroke(q, 6.0, Stroke::new(1.5_f32, Color32::WHITE));
                }
            }
            if self.tool == Tool::Polygon {
                let col = self.classes.get(self.active).map(|c| class_color(&self.classes, c)).unwrap_or(ACCENT);
                let pts: Vec<Pos2> = self.poly_pts.iter().map(|p| to_screen(*p)).collect();
                if pts.len() >= 3 {
                    fill_polygon(&painter, &pts, col.gamma_multiply(0.18));
                }
                for w in pts.windows(2) {
                    painter.line_segment([w[0], w[1]], Stroke::new(2.0_f32, col));
                }
                if let (Some(last), Some(p)) = (pts.last(), resp.hover_pos()) {
                    painter.line_segment([*last, p], Stroke::new(1.5_f32, col.gamma_multiply(0.7)));
                }
                for (i, q) in pts.iter().enumerate() {
                    painter.circle_filled(*q, if i == 0 { 6.0 } else { 4.0 }, if i == 0 { Color32::WHITE } else { col });
                    painter.circle_stroke(*q, if i == 0 { 6.0 } else { 4.0 }, Stroke::new(1.5_f32, col));
                }
            }
            // tool hint
            let pose_hint = format!(
                "Place {} ({}/{}): click it, right-click if hidden, N skips, Enter finishes",
                POSE_NAMES[self.pose_pts.len().min(POSE_NAMES.len() - 1)],
                self.pose_pts.len() + 1,
                POSE_NAMES.len()
            );
            let hint = match self.tool {
                Tool::Pose => Some(pose_hint.as_str()),
                Tool::Box => Some("Drag to draw a box"),
                Tool::Obb => Some("Drag to draw a box, then turn it with the round handle (V to select it)"),
                Tool::Smart => Some(if self.samc.as_ref().map(|s| s.encoded_for == Some(self.cur)).unwrap_or(false) {
                    if self.sam_preview.is_some() {
                        "Enter keeps the mask, R keeps a rotated box, right-click excludes a spot, Esc starts over"
                    } else {
                        "Click an object, or drag a box around it"
                    }
                } else {
                    "Loading the segmentation model..."
                }),
                Tool::Polygon => Some(if self.poly_pts.len() >= 3 {
                    "Click the first point or press Enter to close, Backspace removes a point"
                } else {
                    "Click to add points"
                }),
                _ => None,
            };
            if let Some(h) = hint {
                let galley = painter.layout_no_wrap(h.to_string(), FontId::proportional(13.0), TEXT);
                let hr = Rect::from_center_size(Pos2::new(rect.center().x, rect.top() + 26.0), galley.size() + Vec2::new(28.0, 14.0));
                painter.rect_filled(hr, 16.0, Color32::from_black_alpha(170));
                painter.galley(hr.min + Vec2::new(14.0, 7.0), galley, TEXT);
            }
            // zoom readout
            let z = format!("{:.0}%", self.zoom * 100.0);
            let zr = Rect::from_min_size(rect.right_bottom() - Vec2::new(70.0, 36.0), Vec2::new(58.0, 24.0));
            painter.rect_filled(zr, 12.0, Color32::from_black_alpha(150));
            painter.text(zr.center(), Align2::CENTER_CENTER, z, FontId::proportional(12.0), TEXT);
        });

        // deferred actions
        if do_open {
            self.open_folder(ctx);
        }
        if let Some(i) = go_to {
            self.goto(ctx, i);
        }
        if do_save {
            self.save();
        }
        if do_auto {
            self.run_autolabel(ctx);
        }
        if do_agent {
            self.run_agent(ctx);
        }
        if do_fit {
            self.fit();
        }
        let zk = if zoom_btn != 0 { zoom_btn } else { zoom_key };
        if zk != 0 {
            let c = ctx.screen_rect();
            let canvas = Rect::from_min_max(Pos2::new(68.0, 54.0), Pos2::new(c.right() - 332.0, c.bottom() - 108.0));
            self.zoom_about(if zk > 0 { 1.25 } else { 0.8 }, canvas, canvas.center());
        }
        if self.job.is_some() || self.agent_rx.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
    }
}

fn main() -> eframe::Result {
    let mut vp = egui::ViewportBuilder::default().with_inner_size([1360.0, 860.0]).with_min_inner_size([960.0, 600.0]).with_title("Label Studio");
    if std::env::var("LABELGUI_FRAMELESS").is_ok() {
        vp = vp.with_decorations(false).with_inner_size([1280.0, 800.0]);
    }
    let opts = eframe::NativeOptions {
        viewport: vp,
        renderer: if std::env::var("LABELGUI_RENDERER").as_deref() == Ok("wgpu") { eframe::Renderer::Wgpu } else { eframe::Renderer::Glow },
        ..Default::default()
    };
    eframe::run_native(
        "Label Studio",
        opts,
        Box::new(|cc| {
            apply_theme(&cc.egui_ctx);
            Ok(Box::new(App::new()))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> Vec<Pos2> {
        vec![Pos2::new(0.0, 0.0), Pos2::new(10.0, 0.0), Pos2::new(10.0, 10.0), Pos2::new(0.0, 10.0)]
    }

    fn area(p: &[Pos2]) -> f32 {
        let n = p.len();
        (0..n).map(|i| p[i].x * p[(i + 1) % n].y - p[(i + 1) % n].x * p[i].y).sum::<f32>().abs() / 2.0
    }

    #[test]
    fn point_in_polygon_inside_and_outside() {
        assert!(point_in_polygon(Pos2::new(5.0, 5.0), &square()));
        assert!(!point_in_polygon(Pos2::new(15.0, 5.0), &square()));
        assert!(!point_in_polygon(Pos2::new(5.0, 5.0), &[]));
    }

    #[test]
    fn point_in_concave_polygon() {
        let l = vec![Pos2::new(0.0, 0.0), Pos2::new(10.0, 0.0), Pos2::new(10.0, 4.0), Pos2::new(4.0, 4.0), Pos2::new(4.0, 10.0), Pos2::new(0.0, 10.0)];
        assert!(point_in_polygon(Pos2::new(2.0, 8.0), &l));
        assert!(!point_in_polygon(Pos2::new(8.0, 8.0), &l));
    }

    #[test]
    fn hull_drops_interior_points() {
        let mut pts = square();
        pts.push(Pos2::new(5.0, 5.0));
        assert_eq!(convex_hull(&pts).len(), 4);
    }

    #[test]
    fn min_area_rect_fits_a_rotated_rectangle() {
        let c = Pos2::new(50.0, 50.0);
        let base = [Pos2::new(40.0, 49.0), Pos2::new(60.0, 49.0), Pos2::new(60.0, 51.0), Pos2::new(40.0, 51.0)];
        let pts: Vec<Pos2> = base.iter().map(|p| rotate_about(*p, c, 0.5)).collect();
        let r = min_area_rect(&pts);
        assert_eq!(r.len(), 4);
        assert!((area(&r) - 40.0).abs() < 0.5, "area {}", area(&r));
    }

    #[test]
    fn rotate_about_a_quarter_turn() {
        let p = rotate_about(Pos2::new(1.0, 0.0), Pos2::new(0.0, 0.0), std::f32::consts::FRAC_PI_2);
        assert!(p.x.abs() < 1e-6 && (p.y - 1.0).abs() < 1e-6);
    }

    #[test]
    fn centroid_of_a_square_is_its_centre() {
        let c = centroid(&square());
        assert!((c.x - 5.0).abs() < 1e-6 && (c.y - 5.0).abs() < 1e-6);
    }

    #[test]
    fn rotation_handle_points_away_from_the_box() {
        let (m, out) = obb_top(&rect_pts(Rect::from_min_max(Pos2::new(0.0, 10.0), Pos2::new(10.0, 20.0))));
        assert_eq!(m, Pos2::new(5.0, 10.0));
        assert!(out.y < 0.0 && out.x.abs() < 1e-6);
    }
}
