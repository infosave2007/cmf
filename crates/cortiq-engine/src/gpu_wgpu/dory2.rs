//! NVIDIA Nemotron Labs Dory 2.0 on wgpu: the board under `dory2_dev`. Every matrix stands in VRAM, a call is one
//! compute pass; `dory2.wgsl` has the stages between the matvecs.

use super::dory::{Mat, STORE, buf, mm_one, mv_steps, upload};
use super::*;
use crate::dory2::Dory2;
use crate::dory2_dev::{Board, Dev, PASS, Res, Seq, expand, split};
use crate::passes::Talks;
use std::collections::HashMap;

const SRC: &str = include_str!("dory2.wgsl");
const FEW: &str = include_str!("dory2_few.wgsl");
/// Rows of x a dispatch of [`FEW`] takes.
const FEW_ROWS: std::ops::RangeInclusive<usize> = 2..=4;
const KERNELS: [&str; 18] = [
    "d2_norm", "d2_norm0", "d2_mulg", "d2_add", "d2_enter0", "d2_enter", "d2_leave", "d2_relu2", "d2_ab", "d2_taps", "d2_scan", "d2_gout", "d2_push", "d2_score", "d2_soft", "d2_sum", "d2_fin", "d2_last",
];

#[derive(Clone, Copy)]
pub(crate) struct Wgpu(&'static Ctx);

pub(crate) struct Pipe {
    p: wgpu::ComputePipeline,
    l: wgpu::BindGroupLayout,
}

/// A matrix; a q8_2f one with its row scales and its column field as f32 for [`FEW`].
pub(crate) struct Weight {
    m: Mat,
    scales: Option<[wgpu::Buffer; 2]>,
}

pub(crate) struct Kernels {
    stages: HashMap<&'static str, Pipe>,
    /// `d2_few8` and `d2_few4` for 2, 3 and 4 rows; none on a card without 32-lane subgroups.
    few: Vec<[Pipe; 2]>,
}

/// The text of [`FEW`] for `k` rows.
fn few_source(k: usize) -> String {
    let mut out = String::new();
    for l in FEW.lines() {
        let t = l.trim_start();
        let (ks, us, t) = match t.strip_prefix("//@") {
            Some(t) if t.starts_with("uk ") => (k, 4, &t[3..]),
            Some(t) if t.starts_with("k ") => (k, 1, &t[2..]),
            Some(t) if t.starts_with("u ") => (1, 4, &t[2..]),
            _ => (1, 1, l),
        };
        for u in 0..us {
            for k in 0..ks {
                out += &t.replace("{K}", &k.to_string()).replace("{U}", &u.to_string());
                out.push('\n');
            }
        }
    }
    out
}

fn sg32(c: &Ctx) -> bool {
    c.device.features().contains(wgpu::Features::SUBGROUP) && c.adapter_info.subgroup_min_size == 32 && c.adapter_info.subgroup_max_size == 32
}

static TALKS: Talks<Dev<Wgpu>, Seq<Wgpu>> = Talks::new();
/// Bytes on their way to the card since the last wait.
static PENDING: std::sync::Mutex<u64> = std::sync::Mutex::new(0);

/// This backend's board, when it is up and chosen.
pub(crate) fn board() -> Option<Wgpu> {
    if !selected() {
        return None;
    }
    ctx().map(Wgpu)
}

impl Board for Wgpu {
    type Buf = wgpu::Buffer;
    type Mat = Weight;
    type Disp = (wgpu::ComputePipeline, wgpu::BindGroup);
    type Kernels = Kernels;
    const NAME: &'static str = "wgpu";

    fn talks() -> &'static Talks<Dev<Self>, Seq<Self>> {
        &TALKS
    }

    fn chunk(self, _: &Dory2) -> usize {
        64
    }

    fn kernels(self, m: &Dory2) -> Res<Self::Kernels> {
        let c = self.0;
        let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sg = sg32(c);
        let source = super::dory::reductions(sg) + &expand(SRC, m, |k, v| format!("const {k}: u32 = {v}u;\n"), |k, v| format!("const {k}: f32 = {v:e};\n"));
        let pipe = |module: &wgpu::ShaderModule, k: &str| {
            let p = c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(k),
                layout: None,
                module,
                entry_point: Some(k),
                compilation_options: pco(),
                cache: c.pipeline_cache.as_ref(),
            });
            let l = p.get_bind_group_layout(0);
            Pipe { p, l }
        };
        let module = |source: String| c.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("dory2"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let main = module(source);
        let few = FEW_ROWS.filter(|_| sg).map(|k| module(few_source(k))).map(|m| [pipe(&m, "d2_few8"), pipe(&m, "d2_few4")]).collect();
        let out = Kernels { stages: KERNELS.iter().map(|&k| (k, pipe(&main, k))).collect(), few };
        match pollster::block_on(scope.pop()) {
            Some(e) => Err(format!("kernels rejected: {e}")),
            None => Ok(out),
        }
    }

    fn buf(self, bytes: usize) -> wgpu::Buffer {
        // a place record is a uniform, which has no other use
        let usage = if bytes == 32 { wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST } else { STORE };
        buf(self.0, "dory2", bytes, usage)
    }

    fn staging(self, bytes: usize) -> wgpu::Buffer {
        buf(self.0, "dory2-staging", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)
    }

    fn size(b: &wgpu::Buffer) -> u64 {
        b.size()
    }

    fn write(self, b: &wgpu::Buffer, v: &[u8]) {
        self.0.queue.write_buffer(b, 0, v);
    }

    fn mat(self, t: &crate::qtensor::QTensor) -> Option<Weight> {
        let m = upload(self.0, t, &mut PENDING.lock().unwrap())?;
        let scales = t.q8_2f_codes().filter(|_| sg32(self.0)).map(|(_, rs, cs)| {
            [rs, cs].map(|v| {
                let b = self.buf(v.len() * 4);
                self.write(&b, bytemuck::cast_slice(v));
                b
            })
        });
        Some(Weight { m, scales })
    }

    fn few_rows(self) -> bool {
        sg32(self.0)
    }

    fn disp(self, ks: &Self::Kernels, name: &'static str, pairs: &[(u32, &wgpu::Buffer)]) -> Self::Disp {
        let p = &ks.stages[name];
        (p.p.clone(), bind_pairs(self.0, &p.l, pairs))
    }

    fn mul(self, ks: &Kernels, k: usize, x: &wgpu::Buffer, mats: &[(&Weight, &wgpu::Buffer)]) -> Option<Vec<(Self::Disp, u32, u32)>> {
        let c = self.0;
        let mut out = Vec::new();
        if k == 1 {
            for group in mats.chunks(3) {
                let group: Vec<_> = group.iter().map(|(w, y)| (&w.m, *y)).collect();
                out.extend(mv_steps(c, x, group[0].0.cols, &group)?.into_iter().map(|s| ((s.pipe, s.bg), s.x, s.y)));
            }
            return Some(out);
        }
        for (w, y) in mats {
            let (rows, groups) = (w.m.rows, (w.m.rows / 16) as u32);
            if ks.few.is_empty() || k > PASS || rows % 16 != 0 || groups > MAX_WG {
                let s = mm_one(c, &w.m, x, y, k)?;
                out.push(((s.pipe, s.bg), s.x, s.y));
                continue;
            }
            for (from, n) in split(k) {
                let u = uniform_u32x4(c, [rows as u32, w.m.cols as u32, from as u32, 0]);
                let p = &ks.few[n - FEW_ROWS.start()];
                let d = match &w.scales {
                    Some([rs, cs]) => (p[0].p.clone(), bind_pairs(c, &p[0].l, &[(0, &w.m.buf), (1, x), (2, *y), (3, &u), (4, cs), (5, rs)])),
                    None => (p[1].p.clone(), bind_pairs(c, &p[1].l, &[(0, &w.m.buf), (1, x), (2, *y), (3, &u), (6, &w.m.buf)])),
                };
                out.push((d, groups, 1));
            }
        }
        Some(out)
    }

    fn copy(self, list: &[(&wgpu::Buffer, u64, &wgpu::Buffer, u64, u64)]) {
        let mut e = self.0.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2-copy") });
        for (a, at, b, to, n) in list {
            e.copy_buffer_to_buffer(a, *at, b, *to, *n);
        }
        submit(self.0, e.finish());
    }

    fn zero(self, list: &[&wgpu::Buffer]) {
        let mut e = self.0.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2-zero") });
        list.iter().for_each(|b| e.clear_buffer(b, 0, None));
        submit(self.0, e.finish());
    }

    fn go(self, steps: &mut dyn Iterator<Item = (&Self::Disp, [u32; 3])>, read: Option<(&wgpu::Buffer, &wgpu::Buffer, &mut [f32])>) -> Res<()> {
        let c = self.0;
        let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2") });
        let _merge = PassMergeGuard::new(&enc);
        {
            let mut pass = begin_pass(&mut enc);
            for ((pipe, bg), [x, y, z]) in steps {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(x, y, z);
            }
        }
        match read {
            Some((from, staging, out)) => {
                let n = (out.len() * 4) as u64;
                if !readback(c, enc, from, staging, n, out) {
                    return Err("no answer from the card".into());
                }
            }
            None => {
                flush_pass(&enc);
                submit(c, finish_enc(enc));
                let _ = c.device.poll(wgpu::PollType::Poll);
            }
        }
        Ok(())
    }

    fn wait(self) {
        self.0.queue.submit(None);
        let _ = self.0.device.poll(wgpu::PollType::wait_indefinitely());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`FEW`] parses and validates without a device, for every row count.
    #[test]
    fn dory2_few_rows_text_validates() {
        for k in FEW_ROWS {
            let src = few_source(k);
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{k}: {}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{k}: {}", e.emit_to_string(&src)));
        }
    }
}
