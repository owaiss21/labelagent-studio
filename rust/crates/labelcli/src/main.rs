use anyhow::{bail, Result};
use labelcore::detect::{runtime, Detector};
use labelcore::preprocess;
use labelcore::segment::Segmenter;
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "usage:
  labelcli detect <det.onnx> <tokenizer.json> <image> <prompt> [threshold]
  labelcli ground <det.onnx> <tokenizer.json> <sam_enc.onnx> <sam_dec.onnx> <image> <prompt> [threshold]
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
        _ => bail!("{USAGE}"),
    }
    Ok(())
}
