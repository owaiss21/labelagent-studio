use anyhow::{bail, Result};
use labelcore::detect::{runtime, Detector};
use labelcore::export::{self, ImageAnn, Shape};
use labelcore::preprocess;
use labelcore::segment::{Embeds, Prompt, Segmenter};
use serde_json::json;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "usage:
  labelcli detect <det.onnx> <tokenizer.json> <image> <prompt> [threshold]
  labelcli ground <det.onnx> <tokenizer.json> <sam_enc.onnx> <sam_dec.onnx> <image> <prompt> [threshold]
  labelcli label-folder <det.onnx> <tokenizer.json> <sam_enc.onnx|-> <sam_dec.onnx|-> <images_dir> <prompt> <classes.txt|-> <out_dir> [threshold]
  labelcli sam-serve <sam_enc.onnx> <sam_dec.onnx>   (JSON lines on stdin/stdout: encode an image, then decode box or click prompts)
  labelcli export-app <annotations_dir> <classes.txt> <out_dir>   (re-export app-format annotation JSONs to YOLO HBB + COCO)
  labelcli dump-pre <image> <out_prefix>";

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("dump-pre") if a.len() == 4 => {
            let img = preprocess::decode(&PathBuf::from(&a[2]))?;
            std::fs::write(format!("{}.rgb", a[3]), &img.data)?;
            let r = preprocess::resize_linear_u8(&img, preprocess::DET_W, preprocess::DET_H);
            std::fs::write(format!("{}.resized", a[3]), &r)?;
            println!("{} {}", img.w, img.h);
        }
        Some("detect") if a.len() >= 6 => {
            let thr: f32 = a.get(6).map(|s| s.parse()).transpose()?.unwrap_or(0.30);
            let env = runtime()?;
            let mut det = Detector::new(&env, &PathBuf::from(&a[2]), &PathBuf::from(&a[3]))?;
            let res = det.detect(&PathBuf::from(&a[4]), &a[5], thr)?;
            println!("{}", serde_json::to_string(&res)?);
        }
        Some("ground") if a.len() >= 8 => {
            let thr: f32 = a.get(8).map(|s| s.parse()).transpose()?.unwrap_or(0.30);
            let env = runtime()?;
            let t0 = Instant::now();
            let mut det = Detector::new(&env, &PathBuf::from(&a[2]), &PathBuf::from(&a[3]))?;
            let mut seg = Segmenter::new(&env, &PathBuf::from(&a[4]), &PathBuf::from(&a[5]))?;
            let t_load = t0.elapsed();
            let image = PathBuf::from(&a[6]);
            let t1 = Instant::now();
            let dets = det.detect(&image, &a[7], thr)?;
            let t_det = t1.elapsed();
            let img = preprocess::decode(&image)?;
            let boxes: Vec<[f32; 4]> = dets.iter().map(|d| d.bbox).collect();
            let t2 = Instant::now();
            let segs = seg.segment(&img, &boxes)?;
            let t_seg = t2.elapsed();
            let items: Vec<_> = dets
                .iter()
                .zip(&segs)
                .map(|(d, s)| json!({"label": d.label, "score": d.score, "bbox": d.bbox, "polygon": s.polygon, "pred_iou": s.pred_iou, "mask_pixels": s.mask_pixels}))
                .collect();
            eprintln!("load={:?} detect={:?} segment={:?}", t_load, t_det, t_seg);
            println!("{}", serde_json::to_string(&items)?);
        }
        Some("sam-serve") if a.len() >= 4 => {
            // line-oriented JSON over stdin/stdout, used by the desktop app for click and box prompts
            let env = runtime()?;
            let mut seg = Segmenter::new(&env, &PathBuf::from(&a[2]), &PathBuf::from(&a[3]))?;
            let mut emb: Option<Embeds> = None;
            println!("{}", json!({"ready": true}));
            std::io::stdout().flush()?;
            for line in std::io::stdin().lock().lines() {
                let v: serde_json::Value = match serde_json::from_str(&line?) {
                    Ok(v) => v,
                    Err(e) => {
                        println!("{}", json!({"error": e.to_string()}));
                        continue;
                    }
                };
                let reply = match v["cmd"].as_str() {
                    Some("encode") => match preprocess::decode(&PathBuf::from(v["image"].as_str().unwrap_or(""))).and_then(|img| seg.encode(&img)) {
                        Ok(e) => {
                            emb = Some(e);
                            json!({"encoded": true})
                        }
                        Err(e) => json!({"error": e.to_string()}),
                    },
                    Some("decode") => {
                        let boxx = v["box"].as_array().filter(|b| b.len() == 4).map(|b| [0, 1, 2, 3].map(|i| b[i].as_f64().unwrap_or(0.0) as f32));
                        let points: Vec<([f32; 2], bool)> = v["points"]
                            .as_array()
                            .map(|ps| ps.iter().filter_map(|p| Some(([p[0].as_f64()? as f32, p[1].as_f64()? as f32], p[2].as_i64()? == 1))).collect())
                            .unwrap_or_default();
                        match &emb {
                            Some(e) => match seg.decode(e, &Prompt { boxx, points }) {
                                Ok(s) => json!({"polygon": s.polygon, "iou": s.pred_iou}),
                                Err(e) => json!({"error": e.to_string()}),
                            },
                            None => json!({"error": "no image encoded"}),
                        }
                    }
                    Some("quit") => break,
                    _ => json!({"error": "unknown command"}),
                };
                println!("{reply}");
                std::io::stdout().flush()?;
            }
        }
        Some("label-folder") if a.len() >= 10 => {
            let thr: f32 = a.get(10).map(|s| s.parse()).transpose()?.unwrap_or(0.30);
            let env = runtime()?;
            let mut det = Detector::new(&env, &PathBuf::from(&a[2]), &PathBuf::from(&a[3]))?;
            let mut seg = if a[4] != "-" { Some(Segmenter::new(&env, &PathBuf::from(&a[4]), &PathBuf::from(&a[5]))?) } else { None };
            let classes: Vec<String> = if a[8] == "-" {
                a[7].to_lowercase().trim().trim_end_matches('.').split('.').map(|s| s.trim().to_string()).collect()
            } else {
                std::fs::read_to_string(&a[8])?.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()
            };
            let out = PathBuf::from(&a[9]);
            std::fs::create_dir_all(out.join("annotations"))?;
            std::fs::create_dir_all(out.join("yolo"))?;
            let mut files: Vec<PathBuf> = std::fs::read_dir(&a[6])?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| matches!(p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(), Some("jpg" | "jpeg" | "png")))
                .collect();
            files.sort();
            let t_all = Instant::now();
            let anns = if std::env::var("LABEL_SERIAL").is_ok() {
                let mut anns = Vec::new();
                for f in &files {
                    let dets = det.detect(f, &a[7], thr)?;
                    let img = preprocess::decode(f)?;
                    let polys = match (&mut seg, dets.is_empty()) {
                        (Some(s), false) => s.segment(&img, &dets.iter().map(|d| d.bbox).collect::<Vec<_>>())?.into_iter().map(|x| Some(x.polygon)).collect(),
                        _ => vec![None; dets.len()],
                    };
                    let shapes = dets.iter().zip(polys).map(|(d, p)| Shape { label: d.label.clone(), score: d.score, bbox: d.bbox, polygon: p }).collect();
                    anns.push(ImageAnn { file_name: f.file_name().unwrap().to_string_lossy().to_string(), width: img.w, height: img.h, shapes });
                }
                anns
            } else {
                let threads = std::env::var("LABEL_PREP_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
                labelcore::pipeline::label_images(det, seg, files.clone(), &a[7], thr, threads)?
            };
            for ann in &anns {
                let stem = ann.file_name.rsplit_once('.').map(|x| x.0.to_string()).unwrap_or(ann.file_name.clone());
                std::fs::write(out.join("annotations").join(format!("{stem}.json")), export::annotation_json(ann, env!("CARGO_PKG_VERSION")))?;
                std::fs::write(out.join("yolo").join(format!("{stem}.txt")), export::yolo_hbb(ann, &classes))?;
            }
            std::fs::write(out.join("coco_detection.json"), export::coco_detection(&anns, &classes, "labelcli", env!("CARGO_PKG_VERSION"), &today()))?;
            std::fs::write(
                out.join("classes.txt"),
                classes.join(
                    "
",
                ) + "
",
            )?;
            println!(
                "{}",
                json!({"images": files.len(), "objects": anns.iter().map(|a| a.shapes.len()).sum::<usize>(), "seconds": t_all.elapsed().as_secs_f64()})
            );
        }
        Some("export-app") if a.len() == 5 => {
            let classes: Vec<String> = std::fs::read_to_string(&a[3])?.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
            let out = PathBuf::from(&a[4]);
            std::fs::create_dir_all(out.join("yolo"))?;
            let mut paths: Vec<PathBuf> =
                std::fs::read_dir(&a[2])?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json")).collect();
            paths.sort();
            let mut anns = Vec::new();
            for p in &paths {
                let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p)?)?;
                let mut shapes = Vec::new();
                for s in v["shapes"].as_array().cloned().unwrap_or_default() {
                    if s["shape_type"] != "rectangle" {
                        continue;
                    }
                    let pt = |i: usize, j: usize| s["points"][i][j].as_f64().unwrap_or(0.0) as f32;
                    shapes.push(Shape {
                        label: s["label"].as_str().unwrap_or("").to_string(),
                        score: s["score"].as_f64().unwrap_or(0.0),
                        bbox: [pt(0, 0), pt(0, 1), pt(2, 0), pt(2, 1)],
                        polygon: None,
                    });
                }
                let name = v["imagePath"].as_str().unwrap_or("").to_string();
                let ann = ImageAnn {
                    file_name: name.clone(),
                    width: v["imageWidth"].as_u64().unwrap_or(0) as usize,
                    height: v["imageHeight"].as_u64().unwrap_or(0) as usize,
                    shapes,
                };
                let stem = name.rsplit_once('.').map(|x| x.0.to_string()).unwrap_or(name.clone());
                std::fs::write(out.join("yolo").join(format!("{stem}.txt")), export::yolo_hbb(&ann, &classes))?;
                anns.push(ann);
            }
            std::fs::write(out.join("coco_detection.json"), export::coco_detection(&anns, &classes, "labelcli", env!("CARGO_PKG_VERSION"), &today()))?;
        }
        _ => bail!("{USAGE}"),
    }
    Ok(())
}

/// Today's date (UTC) as YYYY-MM-DD without a date library.
fn today() -> String {
    let days = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) / 86400) as i64;
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}
