//! PCIe telemetry by physical bus address, independent of CUDA ordinals.
//! No polling thread or transfers: sample only when the inventory is read.

use crate::gpu::PcieInfo;
use libloading::Library;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

// nvml.h: nvmlDevice_t is opaque. Keep return codes numeric: newer drivers
// can return errors unknown to us. No CUDA context or toolkit is required.
type Device = *mut c_void;
type Init = unsafe extern "C" fn() -> c_int;
type ByBus = unsafe extern "C" fn(*const c_char, *mut Device) -> c_int;
type Link = unsafe extern "C" fn(Device, *mut c_uint) -> c_int;
type Traffic = unsafe extern "C" fn(Device, c_uint, *mut c_uint) -> c_int;
const NVML_PCIE_UTIL_TX_BYTES: c_uint = 0;
const NVML_PCIE_UTIL_RX_BYTES: c_uint = 1;

struct Nvml {
    _library: Library,
    by_bus: ByBus,
    current_gen: Option<Link>,
    gpu_max_gen: Option<Link>,
    max_gen: Option<Link>,
    current_width: Option<Link>,
    max_width: Option<Link>,
    traffic: Option<Traffic>,
}

#[cfg(target_os = "linux")]
fn library() -> Option<Library> {
    // SAFETY: NVIDIA's driver library on the system loader path.
    unsafe { Library::new("libnvidia-ml.so.1") }.ok()
}

#[cfg(target_os = "windows")]
fn library() -> Option<Library> {
    use libloading::os::windows::{LOAD_LIBRARY_SEARCH_SYSTEM32, Library as WinLib};
    // DCH drivers install in System32, older drivers in NVSMI. Do not
    // search the working directory or PATH for the DLL or its imports.
    let load = |path: &std::path::Path| {
        // SAFETY: only the NVIDIA driver locations below are queried.
        unsafe { WinLib::load_with_flags(path, LOAD_LIBRARY_SEARCH_SYSTEM32) }
            .ok()
            .map(Library::from)
    };
    load(std::path::Path::new("nvml.dll")).or_else(|| {
        let dir = std::path::PathBuf::from(std::env::var_os("ProgramFiles")?);
        if !dir.is_absolute() {
            return None;
        }
        load(&dir.join(r"NVIDIA Corporation\NVSMI\nvml.dll"))
    })
}

fn value(status: c_int, n: c_uint) -> Option<u32> {
    // Zero is a valid traffic rate; an unsupported counter is not zero.
    (status == 0 && n != c_uint::MAX).then_some(n)
}

fn width(n: u32) -> Option<u32> {
    matches!(n, 1 | 2 | 4 | 8 | 12 | 16 | 32).then_some(n)
}

impl Nvml {
    fn load() -> Option<Self> {
        let lib = library()?;
        // SAFETY: signatures match nvml.h. The process-wide instance retains
        // the library and one NVML initialization for all subsequent calls.
        unsafe {
            let init = lib.get::<Init>(b"nvmlInit_v2\0").ok()?;
            let by_bus = *lib
                .get::<ByBus>(b"nvmlDeviceGetHandleByPciBusId_v2\0")
                .ok()?;
            if init() != 0 {
                return None;
            }
            let link = |symbol: &[u8]| lib.get::<Link>(symbol).ok().map(|f| *f);
            Some(Self {
                by_bus,
                current_gen: link(b"nvmlDeviceGetCurrPcieLinkGeneration\0"),
                gpu_max_gen: link(b"nvmlDeviceGetGpuMaxPcieLinkGeneration\0"),
                max_gen: link(b"nvmlDeviceGetMaxPcieLinkGeneration\0"),
                current_width: link(b"nvmlDeviceGetCurrPcieLinkWidth\0"),
                max_width: link(b"nvmlDeviceGetMaxPcieLinkWidth\0"),
                traffic: lib
                    .get::<Traffic>(b"nvmlDeviceGetPcieThroughput\0")
                    .ok()
                    .map(|f| *f),
                _library: lib,
            })
        }
    }

    fn read(&self, id: &str) -> Option<PcieInfo> {
        let id = CString::new(id).ok()?;
        let mut device = std::ptr::null_mut();
        // SAFETY: id is NUL-terminated; the driver writes one opaque handle.
        if unsafe { (self.by_bus)(id.as_ptr(), &mut device) } != 0 || device.is_null() {
            return None;
        }
        let link = |query: Option<Link>| {
            let mut n = 0;
            // SAFETY: a handle returned by this NVML and one writable uint.
            value(unsafe { query?(device, &mut n) }, n).filter(|&v| v != 0)
        };
        let rate = |counter| {
            let mut n = 0;
            // SAFETY: same as link, with an nvmlPcieUtilCounter_t selector.
            // NVML already returns KB/s over a 20 ms window, from the GPU's
            // perspective. This is not a cumulative counter or a process rate.
            value(unsafe { (self.traffic?)(device, counter, &mut n) }, n)
        };
        Some(PcieInfo {
            r#gen: link(self.current_gen),
            max_gen: link(self.gpu_max_gen).or_else(|| link(self.max_gen)),
            width: link(self.current_width).and_then(width),
            max_width: link(self.max_width).and_then(width),
            rx_kb_s: rate(NVML_PCIE_UTIL_RX_BYTES),
            tx_kb_s: rate(NVML_PCIE_UTIL_TX_BYTES),
        })
    }
}

#[cfg(target_os = "linux")]
fn generation(speed: &str) -> Option<u32> {
    let (rate, unit) = speed.trim().split_once(' ')?;
    if unit != "GT/s PCIe" && unit != "GT/s" {
        return None;
    }
    match rate.strip_suffix(".0").unwrap_or(rate) {
        "2.5" => Some(1),
        "5" => Some(2),
        "8" => Some(3),
        "16" => Some(4),
        "32" => Some(5),
        "64" => Some(6),
        "128" => Some(7),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn with_sysfs(mut info: PcieInfo, read: impl Fn(&str) -> Option<String>) -> PcieInfo {
    let speed = |file| generation(&read(file)?);
    let lanes = |file| width(read(file)?.trim().parse().ok()?);
    // Prefer the endpoint's capabilities for maxima. NVML MaxPcieLinkWidth
    // and MaxPcieLinkGeneration can be capped by the slot (e.g. x16 in x4).
    info.max_gen = speed("max_link_speed").or(info.max_gen);
    info.max_width = lanes("max_link_width").or(info.max_width);
    // The PCI link status reflects power-state transitions before NVML's
    // cached generation catches up, e.g. Gen1 -> Gen4 on the first upload.
    info.r#gen = speed("current_link_speed").or(info.r#gen);
    info.width = lanes("current_link_width").or(info.width);
    info
}

/// Share a sample between simultaneous dashboard/health readers and CUDA
/// partitions on one physical card. Retry even missing readings on the next
/// poll. Keys come only from GPU enumeration, never from HTTP parameters.
pub(crate) fn cached(domain: u32, bdf: &str, nvidia: bool) -> Option<PcieInfo> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    type Samples = HashMap<(u32, String, bool), (Instant, Option<PcieInfo>)>;
    static CACHE: OnceLock<Mutex<Samples>> = OnceLock::new();
    let mut cache = CACHE.get_or_init(Default::default).lock().ok()?;
    let key = (domain, bdf.to_owned(), nvidia);
    if let Some((at, info)) = cache.get(&key)
        && at.elapsed() < Duration::from_millis(500)
    {
        return *info;
    }
    let info = sample(domain, bdf, nvidia);
    cache.insert(key, (Instant::now(), info));
    info
}

fn sample(domain: u32, bdf: &str, nvidia: bool) -> Option<PcieInfo> {
    // Require BB:DD.F before incorporating anything into a filesystem path.
    let [a, b, b':', b'0'..=b'1', d, b'.', b'0'..=b'7'] = bdf.as_bytes() else {
        return None;
    };
    if !a.is_ascii_hexdigit() || !b.is_ascii_hexdigit() || !d.is_ascii_hexdigit() {
        return None;
    }
    static NVML: OnceLock<Option<Nvml>> = OnceLock::new();
    let info = if nvidia {
        NVML.get_or_init(Nvml::load)
            .as_ref()
            .and_then(|lib| lib.read(&format!("{domain:08X}:{}", bdf.to_ascii_uppercase())))
            .unwrap_or_default()
    } else {
        PcieInfo::default()
    };
    #[cfg(target_os = "linux")]
    let info = {
        let dir = format!(
            "/sys/bus/pci/devices/{domain:04x}:{}",
            bdf.to_ascii_lowercase()
        );
        with_sysfs(info, |name| {
            std::fs::read_to_string(format!("{dir}/{name}")).ok()
        })
    };
    (info != PcieInfo::default()).then_some(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_addresses_never_reach_the_driver_or_filesystem() {
        for address in [
            "",
            "0000:3b:00.0",
            "3b:00",
            "3g:00.0",
            "3b:20.0",
            "3b:ff.0",
            "3b:00.8",
            "3b:00.0/",
            "3b:0/.0",
            "../0:00.0",
            "3b:00.\0",
            "б:00.0",
        ] {
            assert_eq!(sample(0, address, true), None);
        }
    }

    #[test]
    fn unsupported_is_not_idle() {
        assert_eq!(value(0, 0), Some(0));
        assert_eq!(value(0, 1234), Some(1234));
        assert_eq!(value(3, 0), None);
        assert_eq!(value(0, u32::MAX), None);
        assert_eq!(width(0), None);
        assert_eq!(width(63), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn endpoint_reports_card_maxima_and_link_transition_before_nvml() {
        let nvml = PcieInfo {
            r#gen: Some(1),
            max_gen: Some(3),
            width: Some(4),
            max_width: Some(4),
            rx_kb_s: Some(0),
            tx_kb_s: Some(113),
        };
        let info = with_sysfs(nvml, |name| {
            Some(
                match name {
                    "max_link_speed" => "16.0 GT/s PCIe\n",
                    "max_link_width" => "16\n",
                    "current_link_speed" => "16.0 GT/s PCIe\n",
                    _ => return None,
                }
                .to_owned(),
            )
        });
        assert_eq!(
            info,
            PcieInfo {
                r#gen: Some(4),
                max_gen: Some(4),
                max_width: Some(16),
                ..nvml
            }
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn unavailable_and_partial_link_data() {
        let empty = PcieInfo::default();
        assert_eq!(with_sysfs(empty, |_| None), empty);
        let info = with_sysfs(
            PcieInfo {
                max_width: Some(8),
                ..empty
            },
            |name| {
                Some(
                    match name {
                        "current_link_speed" => "2.5 GT/s PCIe\n",
                        "current_link_width" => "4\n",
                        "max_link_speed" => "Unknown speed\n",
                        "max_link_width" => "0\n",
                        _ => return None,
                    }
                    .to_owned(),
                )
            },
        );
        assert_eq!(
            info,
            PcieInfo {
                r#gen: Some(1),
                width: Some(4),
                max_width: Some(8),
                ..empty
            }
        );
        assert_eq!(generation("32 GT/s PCIe"), Some(5));
        assert_eq!(generation("64.0 GT/s"), Some(6));
        assert_eq!(generation("16 MB/s"), None);
    }
}
