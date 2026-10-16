//! Annotation file and dataset writers (rea/findings/06, 13).
use serde_json::{json, Map, Value};

#[derive(Clone, Debug)]
pub struct Shape {
    pub label: String,
    pub score: f64,
    /// x1, y1, x2, y2 in original-image pixels.
    pub bbox: [f32; 4],
    pub polygon: Option<Vec<[i32; 2]>>,
}

#[derive(Clone, Debug)]
pub struct ImageAnn {
    pub file_name: String,
    pub width: usize,
    pub height: usize,
    pub shapes: Vec<Shape>,
}

pub fn pretty(v: &Value, indent: usize) -> String {
    use serde::Serialize;
    let pad = " ".repeat(indent);
    let mut buf = Vec::new();
    let fmt = serde_json::ser::PrettyFormatter::with_indent(pad.as_bytes());
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
    v.serialize(&mut ser).expect("json");
    String::from_utf8(buf).expect("utf8")
}

fn shape_json(label: &str, score: f64, points: Vec<Vec<f64>>, kind: &str) -> Value {
    json!({
        "label": label, "score": score, "points": points, "group_id": null, "description": null,
        "difficult": false, "shape_type": kind, "flags": null, "attributes": {}, "kie_linking": []
    })
}

/// Per-image annotation JSON in the reference app's schema: rectangles first, then polygons (finding 06, 11).
pub fn annotation_json(a: &ImageAnn, version: &str) -> String {
    let mut shapes: Vec<Value> = Vec::new();
    for s in &a.shapes {
        let [x1, y1, x2, y2] = s.bbox.map(|v| v as f64);
        shapes.push(shape_json(&s.label, s.score, vec![vec![x1, y1], vec![x2, y1], vec![x2, y2], vec![x1, y2]], "rectangle"));
    }
    for s in &a.shapes {
        if let Some(p) = &s.polygon {
            if p.len() >= 3 {
                shapes.push(shape_json(&s.label, s.score, p.iter().map(|q| vec![q[0] as f64, q[1] as f64]).collect(), "polygon"));
            }
        }
    }
    let mut m = Map::new();
    m.insert("version".into(), json!(version));
    m.insert("flags".into(), json!({}));
    m.insert("checked".into(), json!(false));
    m.insert("shapes".into(), Value::Array(shapes));
    m.insert("imagePath".into(), json!(a.file_name));
    m.insert("imageHeight".into(), json!(a.height));
    m.insert("imageWidth".into(), json!(a.width));
    m.insert("imageData".into(), Value::Null);
    pretty(&Value::Object(m), 2)
}

fn clamp_box(b: [f32; 4], w: usize, h: usize) -> [f64; 4] {
    let cx = |v: f32| (v as f64).clamp(0.0, w as f64);
    let cy = |v: f32| (v as f64).clamp(0.0, h as f64);
    [cx(b[0]), cy(b[1]), cx(b[2]), cy(b[3])]
}

/// YOLO horizontal boxes: `class xc yc w h`, 6 decimals, class id = index in `classes`; rectangles only.
pub fn yolo_hbb(a: &ImageAnn, classes: &[String]) -> String {
    let (w, h) = (a.width as f64, a.height as f64);
    let mut out = String::new();
    for s in &a.shapes {
        let Some(ci) = classes.iter().position(|c| c == &s.label) else { continue };
        let [x1, y1, x2, y2] = clamp_box(s.bbox, a.width, a.height);
        out.push_str(&format!("{} {:.6} {:.6} {:.6} {:.6}\n", ci, (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h, (x2 - x1).abs() / w, (y2 - y1).abs() / h));
    }
    out
}

/// YOLO segmentation: `class x1 y1 x2 y2 ...` normalized polygon (format not yet observed in the reference app).
pub fn yolo_seg(a: &ImageAnn, classes: &[String]) -> String {
    let (w, h) = (a.width as f64, a.height as f64);
    let mut out = String::new();
    for s in &a.shapes {
        let (Some(ci), Some(p)) = (classes.iter().position(|c| c == &s.label), &s.polygon) else { continue };
        if p.len() < 3 {
            continue;
        }
        out.push_str(&ci.to_string());
        for q in p {
            out.push_str(&format!(" {:.6} {:.6}", (q[0] as f64).clamp(0.0, w) / w, (q[1] as f64).clamp(0.0, h) / h));
        }
        out.push('\n');
    }
    out
}

/// COCO detection (finding 13): categories from the class list with ids from 1, image ids from 0, annotation ids from 0.
pub fn coco_detection(images: &[ImageAnn], classes: &[String], tool: &str, version: &str, date: &str) -> String {
    let mut imgs = images.to_vec();
    imgs.sort_by(|a, b| a.file_name.cmp(&b.file_name));
    let categories: Vec<Value> = classes.iter().enumerate().map(|(i, c)| json!({"id": i + 1, "name": c, "supercategory": ""})).collect();
    let mut images_json = Vec::new();
    let mut ann_json = Vec::new();
    let mut ann_id = 0usize;
    for (iid, a) in imgs.iter().enumerate() {
        images_json.push(json!({"license": 0, "url": null, "file_name": a.file_name, "height": a.height, "width": a.width, "date_captured": null, "id": iid}));
        for s in &a.shapes {
            let Some(ci) = classes.iter().position(|c| c == &s.label) else { continue };
            let [x1, y1, x2, y2] = clamp_box(s.bbox, a.width, a.height);
            let (bw, bh) = ((x2 - x1).abs(), (y2 - y1).abs());
            ann_json.push(json!({"id": ann_id, "image_id": iid, "category_id": ci + 1, "bbox": [x1, y1, bw, bh], "area": bw * bh, "iscrowd": 0, "ignore": 0, "segmentation": []}));
            ann_id += 1;
        }
    }
    let year: i64 = date.get(..4).and_then(|y| y.parse().ok()).unwrap_or(0);
    let v = json!({
        "info": {"year": year, "version": version, "description": format!("COCO annotations written by {tool}"), "contributor": tool, "url": "", "date_created": date},
        "licenses": [],
        "categories": categories,
        "images": images_json,
        "annotations": ann_json
    });
    pretty(&v, 4)
}
