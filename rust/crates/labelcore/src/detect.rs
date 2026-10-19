//! Text-prompt detector inference + post-processing (rea/findings/07, 10).
use crate::{preprocess, text};
use anyhow::{anyhow, Result};
use ort::{environment::Environment, session::Session, value::Tensor};
use serde::Serialize;
use std::path::Path;
use tokenizers::Tokenizer;

#[derive(Serialize, Debug, Clone)]
pub struct Detection {
    pub label: String,
    pub score: f64,
    /// x1, y1, x2, y2 in original-image pixels, truncated toward zero, not clamped.
    pub bbox: [f32; 4],
}

/// One ONNX Runtime environment per process; libonnxruntime is located through ORT_DYLIB_PATH (load-dynamic).
pub fn runtime() -> Result<Environment> {
    Ok(ort::init().with_telemetry(false).build()?)
}

pub struct Detector {
    session: Session,
    tok: Tokenizer,
}

impl Detector {
    pub fn new(env: &Environment, model: &Path, tokenizer_json: &Path) -> Result<Self> {
        let session = crate::session_builder(env)?.commit_from_file(model)?;
        let tok = Tokenizer::from_file(tokenizer_json).map_err(|e| anyhow!("{e}"))?;
        Ok(Self { session, tok })
    }

    /// Token ids and masks for a prompt; compute once and reuse for every image.
    pub fn prompt(&self, prompt: &str) -> Result<text::TextInputs> {
        text::encode(&self.tok, prompt)
    }

    pub fn detect(&mut self, image: &Path, prompt: &str, threshold: f32) -> Result<Vec<Detection>> {
        let img = preprocess::decode(image)?;
        let blob = preprocess::prepare_detector_input(&img);
        let t = self.prompt(prompt)?;
        self.infer(blob, img.w, img.h, &t, threshold)
    }

    /// Run the detector on an already preprocessed image (`prepare_detector_input`) of original size w x h.
    pub fn infer(&mut self, blob: Vec<f32>, w: usize, h: usize, t: &text::TextInputs, threshold: f32) -> Result<Vec<Detection>> {
        let n = t.ids.len();
        let img_t = Tensor::from_array(([1usize, 3, preprocess::DET_H, preprocess::DET_W], blob))?;
        let ids = Tensor::from_array(([1usize, n], t.ids.clone()))?;
        let att = Tensor::from_array(([1usize, n], vec![true; n]))?;
        let tt = Tensor::from_array(([1usize, n], vec![0i64; n]))?;
        let pos = Tensor::from_array(([1usize, n], t.position_ids.clone()))?;
        let tm = Tensor::from_array(([1usize, n, n], t.mask.clone()))?;
        let outputs = self.session.run(ort::inputs![
            "img" => img_t, "input_ids" => ids, "attention_mask" => att,
            "token_type_ids" => tt, "position_ids" => pos, "text_token_mask" => tm
        ])?;
        let (lshape, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
        let (_, boxes) = outputs["boxes"].try_extract_tensor::<f32>()?;
        let (q, l) = (lshape[1] as usize, lshape[2] as usize);
        let (fw, fh) = (w as f64, h as f64);
        let mut out = Vec::new();
        for qi in 0..q {
            let row = &logits[qi * l..qi * l + l.min(n)];
            let (mut best, mut best_t) = (f32::MIN, 0usize);
            for (ti, &v) in row.iter().enumerate() {
                let s = 1.0 / (1.0 + (-v).exp());
                if s > best {
                    best = s;
                    best_t = ti;
                }
            }
            if best <= threshold {
                continue;
            }
            let b = &boxes[qi * 4..qi * 4 + 4];
            let (cx, cy, bw, bh) = (b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64);
            let x1 = ((cx - bw / 2.0) * fw).trunc() as f32;
            let y1 = ((cy - bh / 2.0) * fh).trunc() as f32;
            let x2 = ((cx + bw / 2.0) * fw).trunc() as f32;
            let y2 = ((cy + bh / 2.0) * fh).trunc() as f32;
            let ph = t.phrase_of_token[best_t];
            let label = if ph >= 0 { t.phrases[ph as usize].clone() } else { String::new() };
            out.push(Detection { label, score: best as f64, bbox: [x1, y1, x2, y2] });
        }
        Ok(out)
    }
}
