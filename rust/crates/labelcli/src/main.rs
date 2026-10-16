use anyhow::{bail, Result};
use labelcore::detect::{runtime, Detector};
use labelcore::export::{self, ImageAnn, Shape};
use labelcore::preprocess;
use labelcore::segment::Segmenter;
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "usage:
  labelcli detect <det.onnx> <tokenizer.json> <image> <prompt> [threshold]
  labelcli ground <det.onnx> <tokenizer.json> <sam_enc.onnx> <sam_dec.onnx> <image> <prompt> [threshold]
  labelcli label-folder <det.onnx> <tokenizer.json> <sam_enc.onnx|-> <sam_dec.onnx|-> <images_dir> <prompt> <classes.txt|-> <out_dir> [threshold]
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
            let mut anns = Vec::new();
            let t_all = Instant::now();
            for f in &files {
                let t = Instant::now();
                let dets = det.detect(f, &a[7], thr)?;
                let img = preprocess::decode(f)?;
                let polys = match (&mut seg, dets.is_empty()) {
                    (Some(s), false) => s.segment(&img, &dets.iter().map(|d| d.bbox).collect::<Vec<_>>())?.into_iter().map(|x| Some(x.polygon)).collect(),
                    _ => vec![None; dets.len()],
                };
                let shapes = dets.iter().zip(polys).map(|(d, p)| Shape { label: d.label.clone(), score: d.score, bbox: d.bbox, polygon: p }).collect();
                let name = f.file_name().unwrap().to_string_lossy().to_string();
                let ann = ImageAnn { file_name: name.clone(), width: img.w, height: img.h, shapes };
                let stem = f.file_stem().unwrap().to_string_lossy().to_string();
                std::fs::write(out.join("annotations").join(format!("{stem}.json")), export::annotation_json(&ann, env!("CARGO_PKG_VERSION")))?;
                std::fs::write(out.join("yolo").join(format!("{stem}.txt")), export::yolo_hbb(&ann, &classes))?;
                eprintln!("{name}: {} objects in {:?}", ann.shapes.len(), t.elapsed());
                anns.push(ann);
            }
            std::fs::write(out.join("coco_detection.json"), export::coco_detection(&anns, &classes, "labelcli", env!("CARGO_PKG_VERSION"), &today()))?;
            std::fs::write(out.join("classes.txt"), classes.join("
") + "
")?;
            println!("{}", json!({"images": files.len(), "objects": anns.iter().map(|a| a.shapes.len()).sum::<usize>(), "seconds": t_all.elapsed().as_secs_f64()}));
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
