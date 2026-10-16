//! Text-prompt detector inference + post-processing (rea/findings/07, 10).
use crate::{preprocess, text};
use anyhow::{anyhow, Result};
use ndarray::{Array2, Array3, Array4};
use ort::{session::Session, value::Tensor};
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

pub struct Detector {
    session: Session,
    tok: Tokenizer,
}

impl Detector {
    pub fn new(model: &Path, tokenizer_json: &Path) -> Result<Self> {
        let session = Session::builder()?.commit_from_file(model)?;
        let tok = Tokenizer::from_file(tokenizer_json).map_err(|e| anyhow!("{e}"))?;
        Ok(Self { session, tok })
    }

    pub fn detect(&mut self, image: &Path, prompt: &str, threshold: f32) -> Result<Vec<Detection>> {
        let img = preprocess::decode(image)?;
        let blob = preprocess::prepare_detector_input(&img);
        let t = text::encode(&self.tok, prompt)?;
        let n = t.ids.len();
        let img_t = Tensor::from_array(Array4::from_shape_vec((1, 3, preprocess::DET_H, preprocess::DET_W), blob)?)?;
        let ids = Tensor::from_array(Array2::from_shape_vec((1, n), t.ids.clone())?)?;
        let att = Tensor::from_array(Array2::from_elem((1, n), true))?;
        let tt = Tensor::from_array(Array2::from_elem((1, n), 0i64))?;
        let pos = Tensor::from_array(Array2::from_shape_vec((1, n), t.position_ids.clone())?)?;
        let tm = Tensor::from_array(Array3::from_shape_vec((1, n, n), t.mask.clone())?)?;
        let outputs = self.session.run(ort::inputs![
            "img" => img_t, "input_ids" => ids, "attention_mask" => att,
            "token_type_ids" => tt, "position_ids" => pos, "text_token_mask" => tm
        ])?;
        let (lshape, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
        let (_, boxes) = outputs["boxes"].try_extract_tensor::<f32>()?;
        let (q, l) = (lshape[1] as usize, lshape[2] as usize);
        let (fw, fh) = (img.w as f64, img.h as f64);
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
