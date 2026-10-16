use anyhow::{bail, Result};
use labelcore::detect::Detector;
use std::path::PathBuf;

fn main() -> Result<()> {
    // labelcli detect <model.onnx> <tokenizer.json> <image> <prompt> [threshold]
    let a: Vec<String> = std::env::args().collect();
    if a.len() == 4 && a[1] == "dump-pre" {
        // labelcli dump-pre <image> <out_prefix>: raw decoded RGB and the 1200x800 resized RGB, for pixel-parity checks
        let img = labelcore::preprocess::decode(&PathBuf::from(&a[2]))?;
        std::fs::write(format!("{}.rgb", a[3]), &img.data)?;
        let r = labelcore::preprocess::resize_linear_u8(&img, labelcore::preprocess::DET_W, labelcore::preprocess::DET_H);
        std::fs::write(format!("{}.resized", a[3]), &r)?;
        println!("{} {}", img.w, img.h);
        return Ok(());
    }
    if a.len() < 6 || a[1] != "detect" {
        bail!("usage: labelcli detect <model.onnx> <tokenizer.json> <image> <prompt> [threshold]");
    }
    let thr: f32 = a.get(6).map(|s| s.parse()).transpose()?.unwrap_or(0.30);
    let mut det = Detector::new(&PathBuf::from(&a[2]), &PathBuf::from(&a[3]))?;
    let res = det.detect(&PathBuf::from(&a[4]), &a[5], thr)?;
    println!("{}", serde_json::to_string(&res)?);
    Ok(())
}
