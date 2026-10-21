//! Basic desktop labeller: browse a folder, draw and edit boxes, auto-label from a sentence, save YOLO + JSON.
use eframe::egui::{self, Color32, Key, Pos2, Rect, Sense, Stroke, TextureHandle, Vec2};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::io::{BufRead, BufReader};
use std::process::Stdio;
use std::sync::mpsc::{channel, Receiver};

enum AgentMsg {
    Line(String),
    Done(Result<PathBuf, String>),
}

#[derive(Clone)]
struct Shape {
    label: String,
    pts: Vec<Pos2>,
    poly: bool,
    score: Option<f32>,
}

impl Shape {
    fn bbox(&self) -> Rect {
        let mut r = Rect::NOTHING;
        for p in &self.pts {
            r.extend_with(*p);
        }
        r
    }
}

#[derive(PartialEq, Clone, Copy)]
enum Tool {
    Select,
    Box,
}

const SAM_SIZES: [&str; 5] = ["off (boxes only)", "tiny", "small", "base_plus", "large"];

struct App {
    folder_text: String,
    images: Vec<PathBuf>,
    cur: usize,
    tex: Option<TextureHandle>,
    img_size: Vec2,
    shapes: HashMap<usize, Vec<Shape>>,
    undo: Vec<(usize, Vec<Shape>)>,
    classes: Vec<String>,
    active: usize,
    new_class: String,
    tool: Tool,
    selected: Option<usize>,
    zoom: f32,
    pan: Vec2,
    drag_start: Option<Pos2>,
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

fn color_for(label: &str) -> Color32 {
    let h = label.bytes().fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
    let pal = [(230, 57, 70), (29, 158, 117), (69, 123, 224), (240, 160, 30), (155, 89, 182), (23, 165, 188), (214, 80, 160)];
    let (r, g, b) = pal[(h % pal.len() as u32) as usize];
    Color32::from_rgb(r, g, b)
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
            shapes: HashMap::new(),
            undo: vec![],
            classes: vec![],
            active: 0,
            new_class: String::new(),
            tool: Tool::Select,
            selected: None,
            zoom: 1.0,
            pan: Vec2::ZERO,
            drag_start: None,
            prompt: String::new(),
            threshold: 0.30,
            sam: 0,
            cuda: true,
            home_text: home,
            status: "Open a folder of images.".into(),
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
        self.undo.clear();
        self.classes.clear();
        self.cur = 0;
        self.status = format!("{} images", self.images.len());
        self.load_current(ctx);
    }

    fn load_current(&mut self, ctx: &egui::Context) {
        self.selected = None;
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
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
                list.push(Shape { label, pts, poly: s["shape_type"] == "polygon", score: s["score"].as_f64().map(|x| x as f32) });
            }
            loaded += list.len();
            self.shapes.insert(i, list);
        }
        self.status = format!("Auto-label done: {loaded} shapes");
        self.load_current(ctx);
    }

    fn run_autolabel(&mut self, ctx: &egui::Context) {
        let home = PathBuf::from(self.home_text.trim());
        let work = home.join("work");
        let folder = PathBuf::from(self.folder_text.trim());
        let out = folder.join("_labelgui_out");
        let mut phrases: Vec<String> = self.prompt.split(|c| c == '.' || c == ',').map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect();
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
            (work.join(format!("sam2.1_hiera_{}.encoder.onnx", SAM_SIZES[self.sam])).display().to_string(), work.join("sam2.1_decoder.onnx").display().to_string())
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
            cmd.args(["label-folder"])
                .arg(det)
                .arg(tok)
                .arg(enc)
                .arg(dec)
                .arg(&folder)
                .arg(&prompt)
                .arg(&classes_file)
                .arg(&out)
                .arg(format!("{thr}"));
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
            self.status = "Open a folder and type a sentence for the agent.".into();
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
                list.push(Shape { label, pts: vec![Pos2::new(cx - bw / 2.0, cy - bh / 2.0), Pos2::new(cx + bw / 2.0, cy + bh / 2.0)], poly: false, score: None });
            }
            n += list.len();
            self.shapes.insert(i, list);
        }
        self.status = format!("Agent done: {n} reviewed boxes loaded");
        self.load_current(ctx);
    }

    fn save(&mut self) {
        let out = PathBuf::from(self.folder_text.trim()).join("labels_saved");
        let (ydir, jdir) = (out.join("yolo"), out.join("annotations"));
        if std::fs::create_dir_all(&ydir).is_err() || std::fs::create_dir_all(&jdir).is_err() {
            self.status = "Cannot create output folder".into();
            return;
        }
        for (i, img) in self.images.iter().enumerate() {
            let stem = img.file_stem().and_then(|s| s.to_str()).unwrap_or("x");
            let Some(list) = self.shapes.get(&i) else { continue };
            let (w, h) = image::image_dimensions(img).map(|(w, h)| (w as f32, h as f32)).unwrap_or((1.0, 1.0));
            let mut y = String::new();
            let mut shapes = vec![];
            for s in list {
                let b = s.bbox();
                let ci = self.classes.iter().position(|c| *c == s.label).unwrap_or(0);
                y += &format!("{} {:.6} {:.6} {:.6} {:.6}\n", ci, (b.center().x / w), (b.center().y / h), b.width() / w, b.height() / h);
                shapes.push(serde_json::json!({"label": s.label, "score": s.score, "points": s.pts.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>(), "shape_type": if s.poly {"polygon"} else {"rectangle"}}));
            }
            let _ = std::fs::write(ydir.join(format!("{stem}.txt")), y);
            let _ = std::fs::write(jdir.join(format!("{stem}.json")), serde_json::to_string_pretty(&serde_json::json!({"imagePath": img.file_name().and_then(|n| n.to_str()), "imageWidth": w, "imageHeight": h, "shapes": shapes})).unwrap_or_default());
        }
        let _ = std::fs::write(out.join("classes.txt"), self.classes.join("\n") + "\n");
        self.status = format!("Saved to {}", out.display());
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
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
        let (mut nav, mut del, mut undo, mut save) = (0i32, false, false, false);
        let typing = ctx.wants_keyboard_input();
        ctx.input(|i| {
            if !typing {
                if i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::D) {
                    nav = 1;
                }
                if i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::A) {
                    nav = -1;
                }
                del = i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace);
                if i.key_pressed(Key::B) {
                    nav = 0;
                }
            }
            undo = i.modifiers.command && i.key_pressed(Key::Z);
            save = i.modifiers.command && i.key_pressed(Key::S);
        });
        if nav != 0 && !self.images.is_empty() {
            self.cur = ((self.cur as i32 + nav).rem_euclid(self.images.len() as i32)) as usize;
            self.load_current(ctx);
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
            if let Some(s) = self.selected.take() {
                self.push_undo();
                if let Some(l) = self.shapes.get_mut(&self.cur) {
                    if s < l.len() {
                        l.remove(s);
                    }
                }
            }
        }

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("Agent: describe the job");
                ui.add(egui::TextEdit::singleline(&mut self.sentence).hint_text("e.g. Label every worker's hard hat, and flag anyone who is not wearing one.").desired_width(560.0));
                if ui.add_enabled(self.agent_rx.is_none(), egui::Button::new("Run agent")).clicked() {
                    self.run_agent(ctx);
                }
            });
            ui.horizontal(|ui| {
                ui.label("Folder");
                let r = ui.add(egui::TextEdit::singleline(&mut self.folder_text).desired_width(360.0));
                if ui.button("Open").clicked() || (r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter))) {
                    self.open_folder(ctx);
                }
                ui.separator();
                ui.selectable_value(&mut self.tool, Tool::Select, "Select");
                ui.selectable_value(&mut self.tool, Tool::Box, "Box");
                ui.separator();
                if ui.button("Save").clicked() {
                    self.save();
                }
            });
            ui.horizontal(|ui| {
                ui.label("Label with a sentence");
                ui.add(egui::TextEdit::singleline(&mut self.prompt).hint_text("e.g. head. hard hat").desired_width(260.0));
                ui.label("threshold");
                ui.add(egui::DragValue::new(&mut self.threshold).speed(0.01).range(0.01..=0.95));
                ui.label("segmenter");
                egui::ComboBox::from_id_salt("sam").selected_text(SAM_SIZES[self.sam]).show_ui(ui, |ui| {
                    for (i, n) in SAM_SIZES.iter().enumerate() {
                        ui.selectable_value(&mut self.sam, i, *n);
                    }
                });
                ui.label("device");
                egui::ComboBox::from_id_salt("dev").selected_text(if self.cuda { "GPU (CUDA)" } else { "CPU" }).show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.cuda, true, "GPU (CUDA)");
                    ui.selectable_value(&mut self.cuda, false, "CPU");
                });
                if ui.add_enabled(self.job.is_none(), egui::Button::new("Auto-label folder")).clicked() {
                    self.run_autolabel(ctx);
                }
            });
        });
        if !self.agent_log.is_empty() {
            egui::TopBottomPanel::bottom("agentlog").show(ctx, |ui| {
                for l in self.agent_log.iter().rev().take(6).rev() {
                    ui.monospace(l);
                }
            });
        }
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.label(format!("{}   |   image {}/{}   |   keys: A/D prev/next, Del delete, Ctrl+Z undo, Ctrl+S save", self.status, self.cur + 1, self.images.len().max(1)));
        });
        egui::SidePanel::left("files").default_width(250.0).show(ctx, |ui| {
            ui.heading("Images");
            egui::ScrollArea::vertical().id_salt("files").max_height(ui.available_height() * 0.55).show(ui, |ui| {
                let mut go = None;
                for (i, p) in self.images.iter().enumerate() {
                    let n = self.shapes.get(&i).map(|l| l.len()).unwrap_or(0);
                    let name = p.file_stem().and_then(|n| n.to_str()).unwrap_or("?");
                    if ui.selectable_label(i == self.cur, format!("{name}   [{n}]")).clicked() {
                        go = Some(i);
                    }
                }
                if let Some(i) = go {
                    self.cur = i;
                    self.load_current(ctx);
                }
            });
            ui.separator();
            ui.heading("Classes");
            let mut relabel = None;
            for (i, c) in self.classes.clone().iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.colored_label(color_for(c), "■");
                    if ui.selectable_label(i == self.active, c).clicked() {
                        self.active = i;
                        if self.selected.is_some() {
                            relabel = Some(c.clone());
                        }
                    }
                });
            }
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.new_class).desired_width(100.0).hint_text("new class"));
                if ui.button("+").clicked() && !self.new_class.trim().is_empty() {
                    let n = self.new_class.trim().to_string();
                    self.active = self.class_index(&n);
                    self.new_class.clear();
                }
            });
            if let (Some(l), Some(s)) = (relabel, self.selected) {
                self.push_undo();
                if let Some(sh) = self.shapes.get_mut(&self.cur).and_then(|v| v.get_mut(s)) {
                    sh.label = l;
                }
            }
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
            let Some(tex) = self.tex.clone() else { return };
            let fit = (rect.width() / self.img_size.x).min(rect.height() / self.img_size.y);
            if resp.hovered() {
                let sc = ui.input(|i| i.raw_scroll_delta.y);
                if sc != 0.0 {
                    self.zoom = (self.zoom * (1.0 + sc * 0.002)).clamp(0.5, 20.0);
                }
            }
            let scale = fit * self.zoom;
            let origin = rect.center() - self.img_size * scale * 0.5 + self.pan;
            let to_screen = |p: Pos2| origin + p.to_vec2() * scale;
            let to_img = |p: Pos2| ((p - origin) / scale).to_pos2();
            if resp.dragged_by(egui::PointerButton::Middle) || (resp.dragged_by(egui::PointerButton::Secondary)) {
                self.pan += resp.drag_delta();
            }
            let painter = ui.painter_at(rect);
            painter.image(tex.id(), Rect::from_min_size(to_screen(Pos2::ZERO), self.img_size * scale), Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

            let bounds = Rect::from_min_size(Pos2::ZERO, self.img_size);
            if self.tool == Tool::Box && resp.dragged_by(egui::PointerButton::Primary) {
                if self.drag_start.is_none() {
                    self.drag_start = resp.interact_pointer_pos().map(to_img);
                }
            }
            if self.tool == Tool::Box && resp.drag_stopped() {
                if let (Some(a), Some(b)) = (self.drag_start.take(), resp.interact_pointer_pos().map(to_img)) {
                    let r = Rect::from_two_pos(a, b).intersect(bounds);
                    if r.width() >= 3.0 && r.height() >= 3.0 && !self.classes.is_empty() {
                        self.push_undo();
                        let label = self.classes[self.active.min(self.classes.len() - 1)].clone();
                        self.shapes.entry(self.cur).or_default().push(Shape { label, pts: vec![r.min, r.max], poly: false, score: None });
                        self.selected = self.shapes.get(&self.cur).map(|l| l.len() - 1);
                    } else if self.classes.is_empty() {
                        self.status = "Add a class first (side panel, +).".into();
                    }
                }
            }
            if self.tool == Tool::Select && resp.clicked_by(egui::PointerButton::Primary) {
                if let Some(p) = resp.interact_pointer_pos().map(to_img) {
                    self.selected = self.shapes.get(&self.cur).and_then(|l| l.iter().enumerate().rev().filter(|(_, s)| s.bbox().contains(p)).min_by(|a, b| (a.1.bbox().area()).partial_cmp(&b.1.bbox().area()).unwrap()).map(|(i, _)| i));
                }
            }
            if let Some(list) = self.shapes.get(&self.cur) {
                for (i, s) in list.iter().enumerate() {
                    let col = color_for(&s.label);
                    let sel = self.selected == Some(i);
                    let stroke = Stroke::new(if sel { 3.0 } else { 1.8 }, col);
                    if s.poly {
                        let pts: Vec<Pos2> = s.pts.iter().map(|p| to_screen(*p)).collect();
                        painter.add(egui::Shape::closed_line(pts, stroke));
                    } else {
                        let r = Rect::from_min_max(to_screen(s.bbox().min), to_screen(s.bbox().max));
                        painter.rect_stroke(r, 0.0, stroke);
                        if sel {
                            painter.rect_filled(r, 0.0, col.gamma_multiply(0.15));
                        }
                    }
                    let tl = to_screen(s.bbox().min);
                    let text = match s.score {
                        Some(sc) => format!("{} {:.2}", s.label, sc),
                        None => s.label.clone(),
                    };
                    let galley = painter.layout_no_wrap(text, egui::FontId::proportional(12.0), Color32::WHITE);
                    let bg = Rect::from_min_size(tl - Vec2::new(0.0, galley.size().y + 2.0), galley.size() + Vec2::new(6.0, 2.0));
                    painter.rect_filled(bg, 2.0, col);
                    painter.galley(bg.min + Vec2::new(3.0, 1.0), galley, Color32::WHITE);
                }
            }
            if let (Some(a), Some(b)) = (self.drag_start, resp.interact_pointer_pos()) {
                painter.rect_stroke(Rect::from_two_pos(to_screen(a), b), 0.0, Stroke::new(1.5, Color32::WHITE));
            }
        });
        if self.job.is_some() || self.agent_rx.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
    }
}

fn main() -> eframe::Result {
    let opts = eframe::NativeOptions { viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 800.0]).with_title("Label Studio").with_decorations(false), renderer: if std::env::var("LABELGUI_RENDERER").as_deref() == Ok("wgpu") { eframe::Renderer::Wgpu } else { eframe::Renderer::Glow }, ..Default::default() };
    eframe::run_native("Label Studio", opts, Box::new(|cc| {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        Ok(Box::new(App::new()))
    }))
}
