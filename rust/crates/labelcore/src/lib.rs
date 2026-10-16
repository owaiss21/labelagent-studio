//! Pipeline core: decode -> preprocess -> text encode -> detect -> segment -> polygonize -> export.
//! Stages are implemented one at a time and checked against the oracle outputs in `rea/evidence`.

pub mod preprocess {
    /// Detector input size observed from the reference app (see rea/findings/07, 10).
    pub const DET_WIDTH: u32 = 1200;
    pub const DET_HEIGHT: u32 = 800;
    /// ImageNet statistics in 0-255 space.
    pub const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
    pub const STD: [f32; 3] = [58.395, 57.12, 57.375];
}
