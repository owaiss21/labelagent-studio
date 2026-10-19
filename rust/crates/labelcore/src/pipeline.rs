//! Folder-scale labelling pipeline: image decode/resize on worker threads overlaps detector and segmenter inference.
use crate::detect::{Detection, Detector};
use crate::export::{ImageAnn, Shape};
use crate::preprocess::{self, Rgb8};
use crate::segment::Segmenter;
use crate::text::TextInputs;
use anyhow::{anyhow, Result};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;

struct Prepared {
    idx: usize,
    name: String,
    img: Rgb8,
    det_blob: Vec<f32>,
    sam_blob: Option<Vec<f32>>,
}

struct Detected {
    idx: usize,
    name: String,
    w: usize,
    h: usize,
    dets: Vec<Detection>,
    sam_blob: Option<Vec<f32>>,
}

/// Label every image in `files`. Results come back in the order of `files`.
/// `prep_threads` workers decode and preprocess; one thread owns the detector, one owns the segmenter.
pub fn label_images(
    mut det: Detector,
    seg: Option<Segmenter>,
    files: Vec<PathBuf>,
    prompt: &str,
    threshold: f32,
    prep_threads: usize,
) -> Result<Vec<ImageAnn>> {
    let text: Arc<TextInputs> = Arc::new(det.prompt(prompt)?);
    let n = files.len();
    let files = Arc::new(files);
    let next = Arc::new(AtomicUsize::new(0));
    let with_seg = seg.is_some();
    let (prep_tx, prep_rx) = mpsc::sync_channel::<Result<Prepared>>(prep_threads.max(1) * 2);
    let (det_tx, det_rx) = mpsc::sync_channel::<Result<Detected>>(4);
    let (out_tx, out_rx) = mpsc::channel::<Result<(usize, ImageAnn)>>();

    let mut workers = Vec::new();
    for _ in 0..prep_threads.max(1) {
        let (files, next, tx) = (files.clone(), next.clone(), prep_tx.clone());
        workers.push(thread::spawn(move || loop {
            let idx = next.fetch_add(1, Ordering::SeqCst);
            if idx >= files.len() {
                break;
            }
            let path = &files[idx];
            let r = preprocess::decode(path).map(|img| {
                let det_blob = preprocess::prepare_detector_input(&img);
                let sam_blob = if with_seg { Some(Segmenter::prepare(&img)) } else { None };
                let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                Prepared { idx, name, img, det_blob, sam_blob }
            });
            if tx.send(r.map_err(|e| anyhow!("{}: {e}", path.display()))).is_err() {
                break;
            }
        }));
    }
    drop(prep_tx);

    let text2 = text.clone();
    let detect_thread = thread::spawn(move || {
        for item in prep_rx {
            let r = item.and_then(|p| {
                let (w, h) = (p.img.w, p.img.h);
                let dets = det.infer(p.det_blob, w, h, &text2, threshold)?;
                Ok(Detected { idx: p.idx, name: p.name, w, h, dets, sam_blob: p.sam_blob })
            });
            if det_tx.send(r).is_err() {
                break;
            }
        }
    });

    let segment_thread = thread::spawn(move || {
        let mut seg = seg;
        for item in det_rx {
            let r = item.and_then(|d| {
                let polys: Vec<Option<Vec<[i32; 2]>>> = match (seg.as_mut(), d.sam_blob, d.dets.is_empty()) {
                    (Some(s), Some(blob), false) => {
                        let boxes: Vec<[f32; 4]> = d.dets.iter().map(|x| x.bbox).collect();
                        s.segment_prepared(blob, d.w, d.h, &boxes)?.into_iter().map(|x| Some(x.polygon)).collect()
                    }
                    _ => vec![None; d.dets.len()],
                };
                let shapes = d.dets.iter().zip(polys).map(|(x, p)| Shape { label: x.label.clone(), score: x.score, bbox: x.bbox, polygon: p }).collect();
                Ok((d.idx, ImageAnn { file_name: d.name, width: d.w, height: d.h, shapes }))
            });
            if out_tx.send(r).is_err() {
                break;
            }
        }
    });

    let mut slots: Vec<Option<ImageAnn>> = (0..n).map(|_| None).collect();
    let mut first_err = None;
    for r in out_rx {
        match r {
            Ok((i, ann)) => slots[i] = Some(ann),
            Err(e) => {
                first_err.get_or_insert(e);
            }
        }
    }
    for w in workers {
        let _ = w.join();
    }
    let _ = detect_thread.join();
    let _ = segment_thread.join();
    if let Some(e) = first_err {
        return Err(e);
    }
    slots.into_iter().map(|s| s.ok_or_else(|| anyhow!("missing result"))).collect()
}
