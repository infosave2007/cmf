//! Hy4-flash's vision tower against the reference's rows (`CMF_HY4_VIT_CASE`: a directory with `model.cmf`, `pic.png` and
//! the rows PyTorch made of them in `rows.f32`, little-endian). Skipped without it.
use cortiq_core::CmfModel;
use cortiq_engine::hy4_vision::Tower;
use std::path::PathBuf;

#[test]
fn rows_are_the_references() {
    let Some(dir) = std::env::var_os("CMF_HY4_VIT_CASE").map(PathBuf::from) else { return };
    let model = CmfModel::open(dir.join("model.cmf")).unwrap();
    let tower = Tower::load(&model).unwrap();
    let img = cortiq_engine::media::read_rgb(&dir.join("pic.png")).unwrap();
    let (patches, gh, gw) = tower.patches(&img, usize::MAX).unwrap();
    let t0 = std::time::Instant::now();
    let got = tower.forward(&patches, gh, gw);
    println!("{gh}x{gw} patches in {:.2} s", t0.elapsed().as_secs_f64());
    let want: Vec<f32> = std::fs::read(dir.join("rows.f32")).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(got.len(), want.len());
    let mut worst = 1.0f64;
    for (a, b) in got.chunks_exact(tower.out).zip(want.chunks_exact(tower.out)) {
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
        worst = worst.min(dot(a, b) / (dot(a, a) * dot(b, b)).sqrt());
    }
    println!("the least cosine of a row: {worst:.6}");
    assert!(worst > 0.995, "{worst}");
}
