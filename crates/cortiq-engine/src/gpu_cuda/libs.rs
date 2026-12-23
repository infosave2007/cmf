//! NVRTC and cuBLAS of the CUDA toolkit this machine has, 12 or 13.
//!
//! `cudarc` opens them by the names of the one toolkit it was built for. With CUDA 13 alone that fails on Windows
//! (`nvrtc64_130_0.dll`, `cublas64_13.dll`) and on a Linux without the unversioned links, and the card stayed unused
//! until the engine was rebuilt for that toolkit. What the engine calls is declared alike in both, so one build serves
//! either. The driver library has no version in its name and stays with `cudarc`.

use std::ffi::{CString, c_char, c_int, c_longlong, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use libloading::Library;

pub(super) use cudarc::cublas::sys::{
    cublasComputeType_t, cublasDiagType_t, cublasFillMode_t, cublasGemmAlgo_t, cublasHandle_t, cublasOperation_t, cublasSideMode_t,
    cublasStatus_t, cudaDataType, cudaStream_t,
};

struct Lib {
    lib: Library,
    name: String,
}

/// File names of `lib` ("nvrtc", "cublas") in the order they are tried: `cudarc`'s for CUDA 12.8 and older, then CUDA 13's.
fn names(lib: &str) -> Vec<String> {
    let mut v = cudarc::get_lib_name_candidates(lib);
    v.push(match (cfg!(windows), lib) {
        (true, "nvrtc") => "nvrtc64_130_0.dll".into(),
        (true, _) => format!("{lib}64_13.dll"),
        (false, _) => format!("lib{lib}.so.13"),
    });
    v
}

/// Where an installed toolkit keeps its libraries, for when the loader's own path lacks them.
fn folders() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = ["CUDA_PATH", "CUDA_HOME"].iter().filter_map(std::env::var_os).filter(|v| !v.is_empty()).map(PathBuf::from).collect();
    // CUDA 13 keeps its DLLs one folder deeper
    let subs = if cfg!(windows) {
        ["bin/x64", "bin"]
    } else {
        roots.push("/usr/local/cuda".into());
        ["lib64", "lib"]
    };
    roots.iter().flat_map(|r| subs.map(|s| r.join(s))).collect()
}

/// A library by its full path, with the libraries it needs taken from its own folder.
fn open_file(path: &Path) -> Option<Library> {
    // SAFETY: NVIDIA's library from the toolkit's folder; its initialisers have no conditions.
    #[cfg(windows)]
    return unsafe { libloading::os::windows::Library::load_with_flags(path, libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH) }.ok().map(Into::into);
    #[cfg(not(windows))]
    return unsafe { Library::new(path) }.ok();
}

fn open(lib: &str) -> Option<Lib> {
    let names = names(lib);
    // SAFETY: as in `open_file`.
    let on_path = names.iter().find_map(|n| unsafe { Library::new(n) }.ok().map(|lib| Lib { lib, name: n.clone() }));
    on_path.or_else(|| {
        folders().iter().flat_map(|d| names.iter().map(move |n| d.join(n))).filter(|p| p.is_file()).find_map(|p| {
            let lib = open_file(&p)?;
            Some(Lib { lib, name: p.display().to_string() })
        })
    })
}

fn nvrtc() -> Option<&'static Lib> {
    static L: OnceLock<Option<Lib>> = OnceLock::new();
    L.get_or_init(|| open("nvrtc")).as_ref()
}

fn cublas() -> Option<&'static Lib> {
    static L: OnceLock<Option<Lib>> = OnceLock::new();
    L.get_or_init(|| open("cublas")).as_ref()
}

/// The names both libraries were opened by, or what is missing.
pub(super) fn found() -> Result<(&'static str, &'static str), String> {
    let missing = |what: &str, lib: &str| {
        let n = names(lib);
        let (old, new) = if cfg!(windows) { (if lib == "nvrtc" { "nvrtc64_120_0.dll" } else { "cublas64_12.dll" }.to_string(), &n[n.len() - 1]) } else { (format!("lib{lib}.so.12"), &n[n.len() - 1]) };
        format!("{what} of the CUDA toolkit was not found: {old} or {new}, on the loader's path or in the folder CUDA_PATH names")
    };
    let rtc = nvrtc().ok_or_else(|| missing("NVRTC, which compiles the kernels,", "nvrtc"))?;
    let blas = cublas().ok_or_else(|| missing("cuBLAS", "cublas"))?;
    Ok((&rtc.name, &blas.name))
}

/// Functions of a library, each looked up on its first call; a library without one answers `$none`.
macro_rules! of_lib {
    ($lib:ident, $ret:ty, $none:expr; $($f:ident($($a:ident: $t:ty),*);)*) => {$(
        #[allow(non_snake_case, clippy::too_many_arguments)]
        pub(super) unsafe fn $f($($a: $t),*) -> $ret {
            type F = unsafe extern "C" fn($($t),*) -> $ret;
            static S: OnceLock<Option<F>> = OnceLock::new();
            let f = S.get_or_init(|| unsafe { $lib()?.lib.get::<F>(concat!(stringify!($f), "\0").as_bytes()) }.ok().map(|s| *s));
            match f {
                Some(f) => unsafe { f($($a),*) },
                None => $none,
            }
        }
    )*};
}

of_lib! { cublas, cublasStatus_t, cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED;
    cublasCreate_v2(handle: *mut cublasHandle_t);
    cublasDestroy_v2(handle: cublasHandle_t);
    cublasSetStream_v2(handle: cublasHandle_t, stream: cudaStream_t);
    cublasSetMatrix(rows: c_int, cols: c_int, elem: c_int, a: *const c_void, lda: c_int, b: *mut c_void, ldb: c_int);
    cublasGetMatrix(rows: c_int, cols: c_int, elem: c_int, a: *const c_void, lda: c_int, b: *mut c_void, ldb: c_int);
    cublasDcopy_v2(handle: cublasHandle_t, n: c_int, x: *const f64, incx: c_int, y: *mut f64, incy: c_int);
    cublasSgemm_v2(handle: cublasHandle_t, ta: cublasOperation_t, tb: cublasOperation_t, m: c_int, n: c_int, k: c_int, alpha: *const f32, a: *const f32, lda: c_int, b: *const f32, ldb: c_int, beta: *const f32, c: *mut f32, ldc: c_int);
    cublasGemmEx(handle: cublasHandle_t, ta: cublasOperation_t, tb: cublasOperation_t, m: c_int, n: c_int, k: c_int, alpha: *const c_void, a: *const c_void, at: cudaDataType, lda: c_int, b: *const c_void, bt: cudaDataType, ldb: c_int, beta: *const c_void, c: *mut c_void, ct: cudaDataType, ldc: c_int, compute: cublasComputeType_t, algo: cublasGemmAlgo_t);
    cublasSgemmStridedBatched(handle: cublasHandle_t, ta: cublasOperation_t, tb: cublasOperation_t, m: c_int, n: c_int, k: c_int, alpha: *const f32, a: *const f32, lda: c_int, sa: c_longlong, b: *const f32, ldb: c_int, sb: c_longlong, beta: *const f32, c: *mut f32, ldc: c_int, sc: c_longlong, count: c_int);
    cublasGemmStridedBatchedEx(handle: cublasHandle_t, ta: cublasOperation_t, tb: cublasOperation_t, m: c_int, n: c_int, k: c_int, alpha: *const c_void, a: *const c_void, at: cudaDataType, lda: c_int, sa: c_longlong, b: *const c_void, bt: cudaDataType, ldb: c_int, sb: c_longlong, beta: *const c_void, c: *mut c_void, ct: cudaDataType, ldc: c_int, sc: c_longlong, count: c_int, compute: cublasComputeType_t, algo: cublasGemmAlgo_t);
    cublasSsyrk_v2(handle: cublasHandle_t, uplo: cublasFillMode_t, trans: cublasOperation_t, n: c_int, k: c_int, alpha: *const f32, a: *const f32, lda: c_int, beta: *const f32, c: *mut f32, ldc: c_int);
    cublasDsyrk_v2(handle: cublasHandle_t, uplo: cublasFillMode_t, trans: cublasOperation_t, n: c_int, k: c_int, alpha: *const f64, a: *const f64, lda: c_int, beta: *const f64, c: *mut f64, ldc: c_int);
    cublasStrsm_v2(handle: cublasHandle_t, side: cublasSideMode_t, uplo: cublasFillMode_t, trans: cublasOperation_t, diag: cublasDiagType_t, m: c_int, n: c_int, alpha: *const f32, a: *const f32, lda: c_int, b: *mut f32, ldb: c_int);
    cublasDtrsm_v2(handle: cublasHandle_t, side: cublasSideMode_t, uplo: cublasFillMode_t, trans: cublasOperation_t, diag: cublasDiagType_t, m: c_int, n: c_int, alpha: *const f64, a: *const f64, lda: c_int, b: *mut f64, ldb: c_int);
    cublasStrsv_v2(handle: cublasHandle_t, uplo: cublasFillMode_t, trans: cublasOperation_t, diag: cublasDiagType_t, n: c_int, a: *const f32, lda: c_int, x: *mut f32, incx: c_int);
}

// `nvrtcResult` as a number: 0 is success, and a later toolkit may know values that an enum of 12.8 lacks.
of_lib! { nvrtc, c_int, -1;
    nvrtcCreateProgram(prog: *mut *mut c_void, src: *const c_char, name: *const c_char, headers: c_int, texts: *const *const c_char, includes: *const *const c_char);
    nvrtcCompileProgram(prog: *mut c_void, n: c_int, options: *const *const c_char);
    nvrtcDestroyProgram(prog: *mut *mut c_void);
    nvrtcGetProgramLogSize(prog: *mut c_void, bytes: *mut usize);
    nvrtcGetProgramLog(prog: *mut c_void, log: *mut c_char);
    nvrtcGetPTXSize(prog: *mut c_void, bytes: *mut usize);
    nvrtcGetPTX(prog: *mut c_void, ptx: *mut c_char);
    nvrtcGetCUBINSize(prog: *mut c_void, bytes: *mut usize);
    nvrtcGetCUBIN(prog: *mut c_void, cubin: *mut c_char);
}

/// CUDA C with the options `defs`, as zero-terminated PTX for `arch` `compute_86`, as that card's own code for `sm_86`.
pub(super) fn compile(src: &str, defs: &[String], arch: Option<&str>) -> Result<Vec<u8>, String> {
    let cubin = arch.is_some_and(|a| a.starts_with("sm_"));
    let c = |s: &str| CString::new(s).map_err(|e| e.to_string());
    let src = c(src)?;
    let options = arch.map(|a| format!("--gpu-architecture={a}")).iter().chain(defs).map(|o| c(o)).collect::<Result<Vec<_>, _>>()?;
    let raw: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
    // SAFETY: `size` gives the bytes `get` writes.
    let read = |prog, size: unsafe fn(*mut c_void, *mut usize) -> c_int, get: unsafe fn(*mut c_void, *mut c_char) -> c_int| unsafe {
        let mut n = 0usize;
        let mut v = if size(prog, &mut n) == 0 { vec![0u8; n] } else { return None };
        if n > 0 && get(prog, v.as_mut_ptr().cast()) != 0 {
            return None;
        }
        Some(v)
    };
    let mut prog = std::ptr::null_mut();
    // SAFETY: `src` and `options` outlive the program, which is destroyed below on every path.
    unsafe {
        let r = nvrtcCreateProgram(&mut prog, src.as_ptr(), std::ptr::null(), 0, std::ptr::null(), std::ptr::null());
        if r != 0 {
            return Err(format!("NVRTC: create failed ({r})"));
        }
        let r = nvrtcCompileProgram(prog, raw.len() as c_int, raw.as_ptr());
        let out = if r == 0 {
            let out = if cubin { read(prog, nvrtcGetCUBINSize, nvrtcGetCUBIN) } else { read(prog, nvrtcGetPTXSize, nvrtcGetPTX) };
            out.ok_or_else(|| "NVRTC: no output".to_string())
        } else {
            let log = read(prog, nvrtcGetProgramLogSize, nvrtcGetProgramLog).unwrap_or_default();
            let log = String::from_utf8_lossy(&log);
            Err(format!("NVRTC ({}): error {r}, options {options:?}: {}", nvrtc().map_or("", |l| &l.name), log.trim_end_matches('\0')))
        };
        nvrtcDestroyProgram(&mut prog);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One build knows the libraries of CUDA 12 and of CUDA 13, and tries the older names first.
    #[test]
    fn names_of_cuda_12_and_13() {
        for (lib, old, new) in [("nvrtc", ["libnvrtc.so.12", "nvrtc64_120_0.dll"], ["libnvrtc.so.13", "nvrtc64_130_0.dll"]), ("cublas", ["libcublas.so.12", "cublas64_12.dll"], ["libcublas.so.13", "cublas64_13.dll"])] {
            let (n, w) = (names(lib), usize::from(cfg!(windows)));
            let at = |x: &str| n.iter().position(|y| y == x).unwrap_or_else(|| panic!("{x} is not among {n:?}"));
            if cfg!(any(windows, target_os = "linux")) {
                assert!(at(old[w]) < at(new[w]), "{n:?}");
            }
        }
    }

    /// The toolkit's compiler gives PTX, a card's own code, and its log when the source is wrong.
    #[test]
    fn compiles_and_reports() {
        if nvrtc().is_none() {
            eprintln!("no NVRTC — skipped");
            return;
        }
        let defs = ["-DN=3".to_string()];
        let src = "extern \"C\" __global__ void k(int* x) { x[0] = N; }";
        let ptx = compile(src, &defs, Some("compute_75")).unwrap();
        assert!(String::from_utf8_lossy(&ptx).contains(".entry k(") && ptx.last() == Some(&0));
        assert!(compile(src, &defs, Some("sm_75")).unwrap().starts_with(b"\x7fELF"));
        let e = compile("extern \"C\" __global__ void k(int* x) { x[0] = nothing; }", &defs, None).unwrap_err();
        assert!(e.contains("nothing") && e.contains("undefined"), "{e}");
    }
}
