//! Box-prompted segmentation (SAM 2 encoder + decoder) and mask -> polygon (rea/findings/11).
use crate::preprocess::{resize_linear_u8, Rgb8};
use anyhow::Result;
use ort::{environment::Environment, session::Session, value::Tensor};
use std::path::Path;

const SIZE: usize = 1024;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

pub struct Segmenter {
    enc: Session,
    dec: Session,
}

pub struct Segment {
    /// Polygon vertices in original-image pixels (integers).
    pub polygon: Vec<[i32; 2]>,
    /// Predicted IoU of the chosen mask candidate.
    pub pred_iou: f32,
    pub mask_pixels: usize,
}

impl Segmenter {
    pub fn new(env: &Environment, encoder: &Path, decoder: &Path) -> Result<Self> {
        Ok(Self { enc: crate::session_builder(env)?.commit_from_file(encoder)?, dec: crate::session_builder(env)?.commit_from_file(decoder)? })
    }

    /// Encoder input for an image: 1024x1024 squash-resize, ImageNet normalisation, CHW.
    pub fn prepare(img: &Rgb8) -> Vec<f32> {
        let r = resize_linear_u8(img, SIZE, SIZE);
        let n = SIZE * SIZE;
        let mut t = vec![0f32; 3 * n];
        for p in 0..n {
            for c in 0..3 {
                t[c * n + p] = (r[p * 3 + c] as f32 / 255.0 - MEAN[c]) / STD[c];
            }
        }
        t
    }

    /// One mask/polygon per box (x1, y1, x2, y2 in original-image pixels).
    pub fn segment(&mut self, img: &Rgb8, boxes: &[[f32; 4]]) -> Result<Vec<Segment>> {
        self.segment_prepared(Self::prepare(img), img.w, img.h, boxes)
    }

    /// Same as `segment`, with the encoder input already built by `prepare`.
    pub fn segment_prepared(&mut self, t: Vec<f32>, w: usize, h: usize, boxes: &[[f32; 4]]) -> Result<Vec<Segment>> {
        let e = self.encode_prepared(t, w, h)?;
        let mut out = Vec::with_capacity(boxes.len());
        for b in boxes {
            out.push(self.decode(&e, &Prompt { boxx: Some(*b), points: Vec::new() })?);
        }
        Ok(out)
    }

    /// Run the image encoder once; the result can be decoded with many prompts.
    pub fn encode(&mut self, img: &Rgb8) -> Result<Embeds> {
        self.encode_prepared(Self::prepare(img), img.w, img.h)
    }

    pub fn encode_prepared(&mut self, t: Vec<f32>, w: usize, h: usize) -> Result<Embeds> {
        let eo = self.enc.run(ort::inputs!["image" => Tensor::from_array(([1usize, 3, SIZE, SIZE], t))?])?;
        let grab = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let (s, d) = eo[name].try_extract_tensor::<f32>()?;
            Ok((s.iter().map(|&x| x as usize).collect(), d.to_vec()))
        };
        let (s0, f0) = grab("high_res_feats_0")?;
        let (s1, f1) = grab("high_res_feats_1")?;
        let (se, emb) = grab("image_embed")?;
        Ok(Embeds { s0, f0, s1, f1, se, emb, w, h })
    }

    /// Decode one prompt (a box, clicks, or both) against an encoded image.
    pub fn decode(&mut self, e: &Embeds, p: &Prompt) -> Result<Segment> {
        let (fw, fh, k) = (e.w as f32, e.h as f32, SIZE as f32);
        let mut coords: Vec<f32> = Vec::new();
        let mut labels: Vec<f32> = Vec::new();
        if let Some(b) = p.boxx {
            coords.extend([b[0] * k / fw, b[1] * k / fh, b[2] * k / fw, b[3] * k / fh]);
            labels.extend([2f32, 3f32]);
        }
        for (pt, positive) in &p.points {
            coords.extend([pt[0] * k / fw, pt[1] * k / fh]);
            labels.push(if *positive { 1.0 } else { 0.0 });
        }
        let n = labels.len();
        if n == 0 {
            anyhow::bail!("empty prompt");
        }
        let o = self.dec.run(ort::inputs![
            "image_embed" => Tensor::from_array((e.se.clone(), e.emb.clone()))?,
            "high_res_feats_0" => Tensor::from_array((e.s0.clone(), e.f0.clone()))?,
            "high_res_feats_1" => Tensor::from_array((e.s1.clone(), e.f1.clone()))?,
            "point_coords" => Tensor::from_array(([1usize, n, 2], coords))?,
            "point_labels" => Tensor::from_array(([1usize, n], labels))?,
            "mask_input" => Tensor::from_array(([1usize, 1, 256, 256], vec![0f32; 256 * 256]))?,
            "has_mask_input" => Tensor::from_array(([1usize], vec![0f32]))?
        ])?;
        let (_, masks) = o["masks"].try_extract_tensor::<f32>()?;
        let (_, ious) = o["iou_predictions"].try_extract_tensor::<f32>()?;
        let mut best = 0;
        for i in 1..3 {
            if ious[i] > ious[best] {
                best = i;
            }
        }
        let low = &masks[best * 256 * 256..(best + 1) * 256 * 256];
        let mask = upsample_threshold(low, 256, 256, e.w, e.h);
        let mask_pixels = mask.iter().filter(|&&v| v != 0).count();
        let polygon = largest_polygon(&mask, e.w, e.h);
        Ok(Segment { polygon, pred_iou: ious[best], mask_pixels })
    }
}

/// Encoder output for one image (reusable for many prompts).
pub struct Embeds {
    s0: Vec<usize>,
    f0: Vec<f32>,
    s1: Vec<usize>,
    f1: Vec<f32>,
    se: Vec<usize>,
    emb: Vec<f32>,
    pub w: usize,
    pub h: usize,
}

/// A decoder prompt in original-image pixels: an optional box and any number of clicks (true = inside, false = outside).
pub struct Prompt {
    pub boxx: Option<[f32; 4]>,
    pub points: Vec<([f32; 2], bool)>,
}

/// Bilinear upsample of float logits (half-pixel centers, edge clamp) then `> 0`.
pub fn upsample_threshold(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let axis = |d: usize, s: usize| -> Vec<(usize, usize, f32)> {
        (0..d)
            .map(|i| {
                let x = (i as f32 + 0.5) * s as f32 / d as f32 - 0.5;
                let x0 = x.floor();
                let f = x - x0;
                let a = (x0 as isize).clamp(0, s as isize - 1) as usize;
                let b = ((x0 as isize) + 1).clamp(0, s as isize - 1) as usize;
                (a, b, f)
            })
            .collect()
    };
    let (xs, ys) = (axis(dw, sw), axis(dh, sh));
    let mut out = vec![0u8; dw * dh];
    for (y, &(y0, y1, fy)) in ys.iter().enumerate() {
        for (x, &(x0, x1, fx)) in xs.iter().enumerate() {
            let top = src[y0 * sw + x0] * (1.0 - fx) + src[y0 * sw + x1] * fx;
            let bot = src[y1 * sw + x0] * (1.0 - fx) + src[y1 * sw + x1] * fx;
            out[y * dw + x] = u8::from(top * (1.0 - fy) + bot * fy > 0.0);
        }
    }
    out
}

const DIRS: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];

/// Outer boundary of the largest 8-connected component, simplified with Douglas-Peucker at 0.001 x perimeter.
pub fn largest_polygon(mask: &[u8], w: usize, h: usize) -> Vec<[i32; 2]> {
    let mut label = vec![0u32; w * h];
    let (mut best, mut best_area, mut best_start, mut next) = (0u32, 0usize, (0usize, 0usize), 1u32);
    let mut stack = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] == 0 || label[y * w + x] != 0 {
                continue;
            }
            let (mut area, id) = (0usize, next);
            next += 1;
            label[y * w + x] = id;
            stack.push((x, y));
            while let Some((cx, cy)) = stack.pop() {
                area += 1;
                for &(dx, dy) in &DIRS {
                    let (nx, ny) = (cx as i32 + dx, cy as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let i = ny as usize * w + nx as usize;
                    if mask[i] != 0 && label[i] == 0 {
                        label[i] = id;
                        stack.push((nx as usize, ny as usize));
                    }
                }
            }
            if area > best_area {
                best = id;
                best_area = area;
                best_start = (x, y); // first pixel in raster order = topmost-leftmost
            }
        }
    }
    if best == 0 {
        return Vec::new();
    }
    let contour = trace_outer(&label, best, w, h, best_start);
    simplify_closed(&contour, 0.001 * perimeter(&contour))
}

fn trace_outer(label: &[u32], id: u32, w: usize, h: usize, s: (usize, usize)) -> Vec<(i32, i32)> {
    let get = |x: i32, y: i32| x >= 0 && y >= 0 && x < w as i32 && y < h as i32 && label[y as usize * w + x as usize] == id;
    let start = (s.0 as i32, s.1 as i32);
    let mut contour = vec![start];
    let mut cur = start;
    let mut back_dir = 4usize; // west neighbor of the start pixel is background
    let mut second: Option<(i32, i32)> = None;
    loop {
        let mut found = None;
        for k in 1..=8 {
            let d = (back_dir + k) % 8;
            let n = (cur.0 + DIRS[d].0, cur.1 + DIRS[d].1);
            if get(n.0, n.1) {
                found = Some((d, n));
                break;
            }
        }
        let Some((d, n)) = found else { break };
        if cur == start && second.is_some() && Some(n) == second {
            break;
        }
        if second.is_none() {
            second = Some(n);
        }
        // new backtrack: the neighbor examined just before n, seen from n
        let prev = (cur.0 + DIRS[(d + 7) % 8].0, cur.1 + DIRS[(d + 7) % 8].1);
        let v = (prev.0 - n.0, prev.1 - n.1);
        back_dir = DIRS.iter().position(|&x| x == v).unwrap_or(4);
        cur = n;
        if cur == start {
            // closed loop; Jacob's criterion is applied on the next iteration
            if contour.len() > 1 && second == Some(cur) {
                break;
            }
        } else {
            contour.push(cur);
        }
        if contour.len() > w * h {
            break;
        }
    }
    contour
}

fn perimeter(c: &[(i32, i32)]) -> f64 {
    let n = c.len();
    (0..n)
        .map(|i| {
            let (a, b) = (c[i], c[(i + 1) % n]);
            (((a.0 - b.0).pow(2) + (a.1 - b.1).pow(2)) as f64).sqrt()
        })
        .sum()
}

fn dist_to_line(p: (i32, i32), a: (i32, i32), b: (i32, i32)) -> f64 {
    let (dx, dy) = ((b.0 - a.0) as f64, (b.1 - a.1) as f64);
    let len = (dx * dx + dy * dy).sqrt();
    if len == 0.0 {
        return (((p.0 - a.0).pow(2) + (p.1 - a.1).pow(2)) as f64).sqrt();
    }
    (((p.0 - a.0) as f64) * dy - ((p.1 - a.1) as f64) * dx).abs() / len
}

fn dp(pts: &[(i32, i32)], eps: f64, out: &mut Vec<(i32, i32)>) {
    // pts includes both endpoints; pushes all kept points except the last endpoint
    let n = pts.len();
    if n < 3 {
        out.push(pts[0]);
        return;
    }
    let (a, b) = (pts[0], pts[n - 1]);
    let (mut imax, mut dmax) = (0usize, -1.0f64);
    for (i, &p) in pts.iter().enumerate().take(n - 1).skip(1) {
        let d = dist_to_line(p, a, b);
        if d > dmax {
            dmax = d;
            imax = i;
        }
    }
    if dmax > eps {
        dp(&pts[..=imax], eps, out);
        dp(&pts[imax..], eps, out);
    } else {
        out.push(a);
    }
}

fn simplify_closed(c: &[(i32, i32)], eps: f64) -> Vec<[i32; 2]> {
    let n = c.len();
    if n < 4 || eps <= 0.0 {
        return c.iter().map(|p| [p.0, p.1]).collect();
    }
    // split at the point farthest from the first one, as OpenCV does for closed curves
    let mut far = 0usize;
    let mut fd = -1i64;
    for (i, p) in c.iter().enumerate() {
        let d = ((p.0 - c[0].0).pow(2) + (p.1 - c[0].1).pow(2)) as i64;
        if d > fd {
            fd = d;
            far = i;
        }
    }
    let mut half_a: Vec<(i32, i32)> = c[..=far].to_vec();
    let mut half_b: Vec<(i32, i32)> = c[far..].to_vec();
    half_b.push(c[0]);
    let mut out = Vec::new();
    dp(&half_a, eps, &mut out);
    dp(&half_b, eps, &mut out);
    half_a.clear();
    out.iter().map(|p| [p.0, p.1]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsample_follows_the_sign_of_the_logits() {
        let out = upsample_threshold(&[1.0, 1.0, -1.0, -1.0], 2, 2, 4, 4);
        let rows: Vec<&[u8]> = out.chunks(4).collect();
        assert_eq!(rows[0], [1, 1, 1, 1]);
        assert_eq!(rows[1], [1, 1, 1, 1]);
        assert_eq!(rows[2], [0, 0, 0, 0]);
        assert_eq!(rows[3], [0, 0, 0, 0]);
    }

    #[test]
    fn polygon_traces_the_largest_blob_only() {
        let (w, h) = (24, 24);
        let mut mask = vec![0u8; w * h];
        for y in 8..18 {
            for x in 8..18 {
                mask[y * w + x] = 1;
            }
        }
        for y in 0..2 {
            for x in 0..2 {
                mask[y * w + x] = 1;
            }
        }
        let poly = largest_polygon(&mask, w, h);
        assert!(poly.len() >= 4);
        assert!(poly.iter().all(|p| (7..=18).contains(&p[0]) && (7..=18).contains(&p[1])));
        let (x0, x1) = (poly.iter().map(|p| p[0]).min().unwrap(), poly.iter().map(|p| p[0]).max().unwrap());
        assert!(x0 <= 9 && x1 >= 16);
    }

    #[test]
    fn empty_mask_gives_no_polygon() {
        assert!(largest_polygon(&[0u8; 16], 4, 4).is_empty());
    }
}
