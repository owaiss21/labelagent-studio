//! Image preprocessing for the text-prompt detector (rea/findings/07, 10).
use anyhow::Result;
use std::path::Path;

pub const DET_W: usize = 1200;
pub const DET_H: usize = 800;
pub const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
pub const STD: [f32; 3] = [58.395, 57.12, 57.375];

pub struct Rgb8 {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>, // HWC
}

pub fn decode(path: &Path) -> Result<Rgb8> {
    // JPEG via libjpeg-turbo (mozjpeg) so pixels match OpenCV's decoder; other formats via `image`.
    let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).unwrap_or_default();
    if ext == "jpg" || ext == "jpeg" {
        let mut d = mozjpeg::Decompress::new_path(path)?.rgb()?;
        let (w, h) = (d.width(), d.height());
        let px: Vec<[u8; 3]> = d.read_scanlines()?;
        d.finish()?;
        let mut data = Vec::with_capacity(w * h * 3);
        for p in px {
            data.extend_from_slice(&p);
        }
        return Ok(Rgb8 { w, h, data });
    }
    let img = image::open(path)?.to_rgb8();
    let (w, h) = img.dimensions();
    Ok(Rgb8 { w: w as usize, h: h as usize, data: img.into_raw() })
}

/// Bilinear resize with half-pixel centers and 11-bit fixed-point weights (the 8-bit path OpenCV's INTER_LINEAR uses).
pub fn resize_linear_u8(src: &Rgb8, dw: usize, dh: usize) -> Vec<u8> {
    const BITS: i32 = 11;
    const ONE: i32 = 1 << BITS;
    let coefs = |dsize: usize, ssize: usize| -> Vec<(usize, usize, i32, i32)> {
        let scale = ssize as f64 / dsize as f64;
        (0..dsize)
            .map(|d| {
                let s = (d as f64 + 0.5) * scale - 0.5;
                let mut i = s.floor() as isize;
                let mut f = (s - i as f64) as f32;
                if i < 0 {
                    i = 0;
                    f = 0.0;
                }
                if i as usize >= ssize - 1 {
                    i = ssize as isize - 1;
                    f = 0.0;
                }
                let i0 = i as usize;
                let i1 = (i0 + 1).min(ssize - 1);
                let a1 = ((f * ONE as f32).round() as i32).clamp(0, ONE);
                (i0, i1, ONE - a1, a1)
            })
            .collect()
    };
    let xc = coefs(dw, src.w);
    let yc = coefs(dh, src.h);
    let mut out = vec![0u8; dw * dh * 3];
    let mut row = vec![0i32; dw * 3 * 2];
    for (dy, &(y0, y1, b0, b1)) in yc.iter().enumerate() {
        for (k, &y) in [y0, y1].iter().enumerate() {
            let srow = &src.data[y * src.w * 3..(y + 1) * src.w * 3];
            for (dx, &(x0, x1, a0, a1)) in xc.iter().enumerate() {
                for c in 0..3 {
                    row[k * dw * 3 + dx * 3 + c] = srow[x0 * 3 + c] as i32 * a0 + srow[x1 * 3 + c] as i32 * a1;
                }
            }
        }
        for i in 0..dw * 3 {
            let v = (row[i] as i64 * b0 as i64 + row[dw * 3 + i] as i64 * b1 as i64 + (1 << 21)) >> 22;
            out[dy * dw * 3 + i] = v.clamp(0, 255) as u8;
        }
    }
    out
}

/// CHW float32 tensor, `(x - mean) / std` per channel.
pub fn normalize_chw(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let mut t = vec![0f32; 3 * w * h];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                t[c * w * h + y * w + x] = (rgb[(y * w + x) * 3 + c] as f32 - MEAN[c]) / STD[c];
            }
        }
    }
    t
}

pub fn prepare_detector_input(img: &Rgb8) -> Vec<f32> {
    let r = resize_linear_u8(img, DET_W, DET_H);
    normalize_chw(&r, DET_W, DET_H)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_keeps_a_flat_image_flat() {
        let src = Rgb8 { w: 7, h: 5, data: vec![100; 7 * 5 * 3] };
        let out = resize_linear_u8(&src, 13, 9);
        assert_eq!(out.len(), 13 * 9 * 3);
        assert!(out.iter().all(|&v| (99..=101).contains(&v)));
    }

    #[test]
    fn normalize_uses_per_channel_mean_and_std() {
        let rgb = [124u8, 116, 104];
        let t = normalize_chw(&rgb, 1, 1);
        assert_eq!(t.len(), 3);
        assert!((t[0] - (124.0 - MEAN[0]) / STD[0]).abs() < 1e-6);
        assert!((t[1] - (116.0 - MEAN[1]) / STD[1]).abs() < 1e-6);
        assert!((t[2] - (104.0 - MEAN[2]) / STD[2]).abs() < 1e-6);
    }

    #[test]
    fn detector_input_has_the_fixed_shape() {
        let src = Rgb8 { w: 64, h: 48, data: vec![0; 64 * 48 * 3] };
        assert_eq!(prepare_detector_input(&src).len(), 3 * DET_W * DET_H);
    }
}
