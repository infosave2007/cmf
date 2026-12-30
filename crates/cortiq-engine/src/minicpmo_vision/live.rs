//! Camera-only host cache. Nothing is shared across calls, models, or
//! sessions except the usual bounded group of layers on the accelerator.

use super::*;
use crate::qtensor::sgemm_public;
use std::time::Instant;

/// One instance per active camera worker. Create it on the first frame;
/// dropping it on camera-off releases the decoded weights and worker pool.
/// No previous image, JPEG, or projected rows are retained.
pub struct LiveVision {
    embed: Embedding,
    layers: Vec<Layer>,
    merger: WindowMerger,
    norm: Norm,
    resampler: Mlp,
    pool: Option<Arc<Pool>>,
}

impl LiveVision {
    /// Materialize each matrix once, including the fused Q/K/V projections.
    /// For the supported merger widths the 27 layers plus both mergers and
    /// embeddings take at most 2.07 GiB of f32 storage, independent of time.
    pub fn new(model: &Arc<CmfModel>) -> Result<Self, String> {
        if model.arch().hidden_size != TEXT {
            return Err("MiniCPM-o 5.5 requires a 2048-wide language decoder".into());
        }
        let embed = Embedding::load(model)?;
        let merger = WindowMerger::load(model)?;
        let norm = Norm::load(model, "vpm.post_layernorm", D)?;
        let resampler = Mlp::merger(model, "resampler.mlp.0", TEXT)?;
        let layers = (0..27)
            .map(|i| Layer::load(model, i))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            embed,
            layers,
            merger,
            norm,
            resampler,
            pool: Pool::for_duplex(),
        })
    }

    /// Same one-view processor and device grouping as encode_with_limit(..., 1).
    /// A mutable receiver serializes access to the dedicated CPU pool.
    pub fn encode(&mut self, image: &DynamicImage) -> Result<EncodedImage, String> {
        let start = Instant::now();
        let (mut views, grid) = preprocess(image, 1)?;
        let run = Run {
            pool: self.pool.as_deref(),
            // The smaller cards intentionally do not keep the extra merger
            // matrices in the GPU GEMM ledger. Use packed f32 GEMM on x86.
            packed_host: cfg!(target_arch = "x86_64")
                && (!crate::gpu::enabled_here() || small_card())
                && std::env::var("CMF_MINICPMO_VISION_PACKED").as_deref() != Ok("0"),
        };
        let layers = Layers::Cached(&self.layers);
        self.embed.apply(&mut views, run);
        let embedded = Instant::now();
        stage(layers, &mut views, 0, 7, run)?;
        let early = Instant::now();
        self.merger.apply(&mut views, run);
        let merged = Instant::now();
        stage(layers, &mut views, 7, 27, run)?;
        let late = Instant::now();
        let result = finish(&self.norm, &self.resampler, views, grid, run)?;
        if std::env::var("CMF_MINICPMO_VISION_PROF").as_deref() == Ok("1") {
            eprintln!(
                "live vision ms: embed={} layers0-6={} merge={} layers7-26={} head={} total={}",
                (embedded - start).as_millis(),
                (early - embedded).as_millis(),
                (merged - early).as_millis(),
                (late - merged).as_millis(),
                late.elapsed().as_millis(),
                start.elapsed().as_millis()
            );
        }
        Ok(result)
    }

    pub fn encode_jpeg(&mut self, jpeg: &[u8]) -> Result<EncodedImage, String> {
        self.encode(&decode(jpeg)?)
    }
}

fn decode(jpeg: &[u8]) -> Result<DynamicImage, String> {
    let dim = image::ImageReader::with_format(std::io::Cursor::new(jpeg), image::ImageFormat::Jpeg)
        .into_dimensions()
        .map_err(|e| e.to_string())?;
    if dim.0 > 1024 || dim.1 > 1024 {
        return Err("MiniCPM-o live: expected at most 1024×1024 JPEG".into());
    }
    image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg).map_err(|e| e.to_string())
}

// X[n,k] W[m,k]^T. Split by output channels: in the last projection just
// ~64 patches share a 4608×4608 matrix. Splitting those patches would pack
// and stream the entire matrix once per thread. Workers instead read a
// disjoint panel of W, use the existing f32 microkernel, and add the bias
// while scattering their output columns to the interleaved patch rows.
pub(super) fn linear(layer: &Linear, x: &[f32], pool: Option<&Pool>) -> Vec<f32> {
    let (m, k) = (layer.b.len(), layer.input);
    let n = x.len() / k;
    let w = layer.w.weights();
    let mut y = vec![0.; n * m];
    let Some(pool) = pool else {
        sgemm_public(n, m, k, 1., x, k, w, k, true, &mut y, m);
        for row in y.chunks_exact_mut(m) {
            for (v, b) in row.iter_mut().zip(&layer.b) {
                *v += b;
            }
        }
        return y;
    };
    let grain = m
        .div_ceil(pool.n_workers() + 1)
        .next_multiple_of(32)
        .max(64);
    let dest = crate::pool::SendMut::new(y.as_mut_ptr());
    pool.run_rows_grain(m, grain, &|lo, hi| {
        let width = hi - lo;
        let mut part = vec![0.; n * width];
        sgemm_public(
            n,
            width,
            k,
            1.,
            x,
            k,
            &w[lo * k..hi * k],
            k,
            true,
            &mut part,
            width,
        );
        for (i, row) in part.chunks_exact(width).enumerate() {
            // SAFETY: Each worker owns [lo,hi) of every row. The pool
            // joins before the output vector is returned or reallocated.
            let dst = unsafe { std::slice::from_raw_parts_mut(dest.at(i * m + lo), width) };
            for ((v, a), b) in dst.iter_mut().zip(row).zip(&layer.b[lo..hi]) {
                *v = a + b;
            }
        }
    });
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_projection_keeps_patch_order_bias_and_partial_panels() {
        let (n, k, m) = (63, 77, 269);
        let values = |len: usize| {
            (0..len)
                .map(|i| (i % 13) as f32 * 0.125 - 0.75)
                .collect::<Vec<_>>()
        };
        let x = values(n * k);
        let layer = Linear {
            input: k,
            w: Mat::from_vec(values(m * k), m, k),
            b: values(m),
        };
        let want = crate::gpu::cpu_scope(|| layer.apply(&x, Run::default()));
        assert_eq!(linear(&layer, &x, None), want);
        assert_eq!(linear(&layer, &x, Some(&Pool::new(2))), want);
    }

    fn camera(width: u32, tick: u32) -> Vec<u8> {
        let image = image::RgbImage::from_fn(width, 288, |x, y| {
            let x = x + tick * 31;
            image::Rgb([x as u8, (y + x / 3) as u8, (x ^ y) as u8])
        });
        let mut jpeg = std::io::Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(image)
            .write_to(&mut jpeg, image::ImageFormat::Jpeg)
            .unwrap();
        jpeg.into_inner()
    }

    #[test]
    fn camera_validates_format_and_dimensions_before_encoding() {
        assert!(decode(&[0xff, 0xd8]).is_err());
        assert!(decode(&camera(1025, 0)).is_err());
        assert_eq!(decode(&camera(384, 0)).unwrap().width(), 384);
    }

    #[test]
    #[ignore = "requires a full MiniCPM-o CMF"]
    fn live_vision_changed_frames() {
        let path = std::env::var_os("CMF_MINICPMO_MODEL").expect("CMF_MINICPMO_MODEL");
        let model = Arc::new(CmfModel::open_sharded(path).unwrap());
        let frames = [0, 1, 2, 3].map(|i| camera(384, i));
        let init = Instant::now();
        let mut live = LiveVision::new(&model).unwrap();
        eprintln!("live vision cache load: {:?}", init.elapsed());
        let mut all = Vec::new();
        for (i, jpeg) in frames.iter().enumerate() {
            let start = Instant::now();
            let got = live.encode_jpeg(jpeg).unwrap();
            eprintln!("changed camera {i}: {:?}", start.elapsed());
            all.push(got);
        }
        drop(live);
        for pair in all.windows(2) {
            assert_ne!(pair[0].rows, pair[1].rows);
        }
        for (got, jpeg) in all.iter().zip(&frames) {
            let start = Instant::now();
            let want = encode_with_limit(&model, &decode(jpeg).unwrap(), 1).unwrap();
            assert_eq!(got.grids, want.grids);
            assert_eq!(got.slice_grid, want.slice_grid);
            assert_eq!(got.rows.len(), want.rows.len());
            let mut err = 0.;
            let mut energy = 0.;
            for (&x, &y) in got.rows.iter().zip(&want.rows) {
                err += f64::from(x - y).powi(2);
                energy += f64::from(y).powi(2);
            }
            let rel = (err / energy).sqrt();
            eprintln!("uncached camera: {:?}, rel_l2={rel:e}", start.elapsed());
            assert!(rel <= 0.01);
        }
    }
}
