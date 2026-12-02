use crate::gpu::{KsrPrepareArgs, KsrStepper};

pub struct KsrDev;

pub fn prepare(_a: &KsrPrepareArgs<'_>) -> Option<KsrDev> {
    None
}

impl KsrStepper for KsrDev {
    fn step(&mut self, _tok: &[f32]) -> Result<Vec<f32>, String> {
        Err("no program".into())
    }
}
