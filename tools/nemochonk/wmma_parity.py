"""V100 grouped Q4 parity and timing: python3 wmma_parity.py OLD.cu NEW.cu.

Run on an idle V100 with Python 3.9+ and CUDA 12 NVRTC + driver (no nvcc).
Use any supported grid as OLD and the compact grid as NEW (including two current versions).
GDP replay is checked only for the original pre-tape vs fused-tape comparison.
Only use trusted source files: the test compiles and launches both modules.
"""

import argparse
import ctypes as c
import itertools
import random
import statistics
import struct
from array import array
from pathlib import Path


def check(rc):
    if rc:
        raise RuntimeError(f"CUDA/NVRTC error {rc}")


def module(cu, path):
    code = path.read_text()
    # An older gather ABI took an extra source-index pointer and paired with
    # a 1-D WMMA grid. Never pass arguments for the wrong version to CUDA.
    signature = code.split("void nc_moe_gather_h2(", 1)[1].split(")", 1)[0]
    per_pick = "src" in signature
    compact = "const int* __restrict__ count" in code.split("#define NC_Q4(", 1)[1].split("PDL_PRO()", 1)[0]
    gdp = code.split("void nc_gdp_conv_silu_qkv(", 1)[1].split(")", 1)[0]
    tape = "tape_q" in gdp
    if compact != (tape or "slots" in gdp) or (compact and per_pick):
        raise ValueError("unsupported combination of GDP and expert kernel ABIs")
    rtc = c.CDLL("libnvrtc.so.12")
    prog = c.c_void_p()
    check(rtc.nvrtcCreateProgram(c.byref(prog), code.encode(), b"parity.cu", 0, None, None))
    # Head widths are required when compiling the complete NemoChonk module.
    opts = (c.c_char_p * 5)(b"--gpu-architecture=compute_70", b"-std=c++17",
                            b"-DQK_HD=128", b"-DV_HD=64", b"-DMQA_HD=256")
    rc = rtc.nvrtcCompileProgram(prog, len(opts), opts)
    size = c.c_size_t()
    if rc:
        check(rtc.nvrtcGetProgramLogSize(prog, c.byref(size)))
        buf = c.create_string_buffer(size.value)
        check(rtc.nvrtcGetProgramLog(prog, buf))
        raise RuntimeError(buf.value.decode())
    check(rtc.nvrtcGetPTXSize(prog, c.byref(size)))
    buf = c.create_string_buffer(size.value)
    check(rtc.nvrtcGetPTX(prog, buf))
    check(rtc.nvrtcDestroyProgram(c.byref(prog)))
    mod = c.c_void_p()
    check(cu.cuModuleLoadData(c.byref(mod), buf))
    return mod, per_pick, compact, tape


def bind(cu, mod, name, grid, threads, *args):
    fn = c.c_void_p()
    check(cu.cuModuleGetFunction(c.byref(fn), mod, ("nc_" + name).encode()))
    values = [c.c_float(v) if isinstance(v, float) else c.c_int(v) if isinstance(v, int) else v for v in args]
    params = (c.c_void_p * len(values))(*(c.addressof(v) for v in values))

    def launch(keep=values):
        check(cu.cuLaunchKernel(fn, *grid, 1, threads, 1, 1, 0, None, params, None))
    return launch


def compare(cu, label, calls):
    a, b = c.c_void_p(), c.c_void_p()
    for ev in (a, b):
        check(cu.cuEventCreate(c.byref(ev), 0))
    times = [[], []]
    for repeat in range(9):
        for i in (repeat % 2, 1 - repeat % 2):
            check(cu.cuEventRecord(a, None))
            for _ in range(64):
                for call in calls[i]:
                    call()
            check(cu.cuEventRecord(b, None))
            check(cu.cuEventSynchronize(b))
            ms = c.c_float()
            check(cu.cuEventElapsedTime(c.byref(ms), a, b))
            if repeat:
                times[i].append(ms.value * 1000 / 64)
    for ev in (a, b):
        check(cu.cuEventDestroy_v2(ev))
    old, new = map(statistics.median, times)
    print(f"{label} old {old:.2f} new {new:.2f} us/batch", flush=True)


JOB = struct.Struct("<5Q6ifiQ")  # w, aux0/1, y, res, rows, kind, blk0, ystride, xoff, nr, lim, pad0, ocf
E, K = 512, 10


def check_replay(cu, modules):
    """GDP checks save the input for rollback; replay itself must not touch the tape."""
    rng = random.Random(770)
    dims = (128, 384, 192)
    for n, width in itertools.product((1, 3, 8, 16), (1, 4, 8)):
        def floats(count):
            return array("f", (rng.uniform(-2, 2) for _ in range(count))).tobytes()

        data = [(floats(n * d), floats(width * d), floats(max(1, width - 1) * d)) for d in dims]
        for variant, save in [(0, False), (1, True), (1, False)]:
            buffers = []

            def upload(raw):
                p = c.c_uint64()
                check(cu.cuMemAlloc_v2(c.byref(p), c.c_size_t(len(raw))))
                check(cu.cuMemcpyHtoD_v2(p, raw, c.c_size_t(len(raw))))
                buffers.append((p, len(raw)))
                return p

            args, tapes = [], []
            for d, (x, w, state) in zip(dims, data):
                args.extend([upload(x), upload(w), upload(state), upload(bytes(len(x))), d])
                tape = upload(bytes(len(x)))
                tapes.append(tape if save else c.c_uint64())
            mod = modules[variant][0]
            bind(cu, mod, "gdp_conv_silu_qkv", ((sum(dims) + 255) // 256, 1), 256,
                 *args, n, width, *(tapes if variant else ()))()
            result = []
            for i, (p, size) in enumerate(buffers):
                buf = c.create_string_buffer(size)
                check(cu.cuMemcpyDtoH_v2(buf, p, c.c_size_t(size)))
                check(cu.cuMemFree_v2(p))
                if i % 5 == 4:
                    if buf.raw != (data[i // 5][0] if save else bytes(size)):
                        raise ValueError(f"GDP replay input mismatch: {n=} {width=} {save=}")
                else:
                    result.append(buf.raw)
            if variant == 0:
                reference = result
            elif result != reference:
                raise ValueError(f"GDP state or output mismatch: {n=} {width=} {save=}")
    print("24 GDP cases bitwise equal: convolution, history and replay inputs", flush=True)


def case(cu, modules, n, layout, timing=False):
    rng = random.Random(1337 + n)
    nk = n * K
    lat, exp = (1536, 7168) if timing else (352, 224)
    if layout == "tails":
        # W1 has whole tiles. On W2, 512 columns take the specialised
        # path but 480 and 448 require the masked loop in the same grid.
        lat, exp = 256, 512
    label = f"n={n} layout={layout} {lat=} {exp=}"
    owned = []

    def alloc(size, data=None):
        p = c.c_uint64()
        check(cu.cuMemAlloc_v2(c.byref(p), c.c_size_t(size)))
        owned.append(p)
        if data is not None:
            assert len(data) == size
            check(cu.cuMemcpyHtoD_v2(p, data, c.c_size_t(size)))
        return p

    def read(p, size):
        buf = c.create_string_buffer(size)
        check(cu.cuMemcpyDtoH_v2(buf, p, c.c_size_t(size)))
        return buf.raw

    def matrix(rows, cols, compact=False):
        tiles = (rows // 16) * (cols // 32)
        w = alloc(tiles * 256, rng.randbytes(tiles * 256))
        cc = alloc(tiles * 16, rng.randbytes(tiles * 16))
        lad = alloc(rows * 8, struct.pack("<ff", -8.0, 0.0125) * rows)
        return JOB.pack(w.value, cc.value, lad.value, 0, 0, rows, 0x10000 if compact else 0,
                        0, 0, 0, 0, 0.0, cols if compact else 0, 0)

    # Two experts shared by all tokens (split at four), others interleaved.
    picks = []
    for r in range(n):
        row = [0, E - 1] + [1 + (r * 5 + j) % 20 for j in range(K - 2)]
        if layout == "skew":
            # Almost every pick is local and distinct, forcing many grid passes.
            row = [E - 1] + list(range(r * K, r * K + K - 1))
        elif layout == "single":
            # Distinct token picks, only one card's share of the experts resident.
            row = list(range(r * K, (r + 1) * K))
        elif layout == "mixed":
            # Four local experts shared by exactly 1, 2, 3 and 4 tokens.
            row = list(range(r + 1, 5))
            row += list(range(10 + r * K, 10 + (r + 1) * K - len(row)))
        rng.shuffle(row)
        picks.extend(row)
    pidx = alloc(nk * 4, array("i", picks).tobytes())
    x = alloc(n * lat * 4, array("f", (rng.uniform(-1, 1) for _ in range(n * lat))).tobytes())
    t1, t2 = bytearray(E * JOB.size), bytearray(E * JOB.size)
    active = set(picks)
    if layout in ("quarter", "single"):
        active = {e for e in active if e % 4 == 0}
    elif layout == "mixed":
        active = {1, 2, 3, 4}
    elif layout == "empty":
        active.clear()
    elif layout == "skew":
        active.discard(E - 1)
    expected = []
    for e in active:
        count = picks.count(e)
        expected.extend(min(4, count - i) for i in range(0, count, 4))
    expected.sort()
    label += f" jobs(nr=1..4)={[expected.count(i) for i in range(1, 5)]}"
    for e in sorted(active):
        width = exp - (0 if timing else (e % 3) * 32)
        if timing and layout in ("single", "mixed"):
            width = (4352, 5632, 7168)[e % 3]
        start = e * JOB.size
        t1[start:start + JOB.size] = matrix(width, lat)
        t2[start:start + JOB.size] = matrix(lat, width, width != exp)
    tables = [alloc(len(a), bytes(a)) for a in (t1, t2)]
    sizes = dict(j1=JOB.size * nk, j2=JOB.size * nk, pos=nk * 4, src=nk * 4,
                 x0=nk * lat * 2, x1=nk * lat * 2, sc=nk * lat // 8,
                 q0=nk * exp * 2, q1=nk * exp * 2, qsc=nk * exp // 8, y2=nk * lat * 4)
    bufs = {name: alloc(size) for name, size in sizes.items()}
    j1, j2, pos, src, x0, x1, sc, q0, q1, qsc, y2 = bufs.values()
    bpj1, bpj2 = exp // 32, lat // 16
    calls = []
    for new, (mod, per_pick, compact, _) in enumerate(modules):
        def group(scale):
            return bind(cu, mod, "moe_group_relu2", (1, 1), ((nk + 31) // 32) * 32,
                        pidx, nk, K, E, 4, nk, *tables, j1, j2, pos, src,
                        q0, q1, y2, scale, lat, exp, bpj1, bpj2, 4.5)

        def wmma(tb, bpj, jobs, a, b, scale, cols):
            grid = (bpj * nk, 1) if per_pick else (bpj, nk)
            if compact:
                grid = (bpj, min(nk, 4 if tb == 2 else 8))
            return bind(cu, mod, f"q4_wmma_{tb}_4", grid, 128, jobs, src if compact else nk,
                        a, b, scale, cols, 4, cols)

        def reset():
            for name, p in bufs.items():
                check(cu.cuMemsetD8_v2(p, 0, c.c_size_t(sizes[name])))

        reset()
        group(c.c_uint64())()
        result = {"plain." + name: read(bufs[name], sizes[name]) for name in ("j1", "j2", "pos", "src")}
        reset()
        # Preserve peer-written rows (and host misses); require a fresh count even on an idle card.
        check(cu.cuMemsetD8_v2(y2, 0xA5, c.c_size_t(sizes["y2"])))
        check(cu.cuMemsetD8_v2(src, 0xFF, c.c_size_t(4)))
        rows = nk if per_pick else n
        gather = bind(cu, mod, "moe_gather_h2", ((rows * lat + 255) // 256, 1), 256,
                      x, *((src,) if per_pick else ()), x0, x1, sc, rows, lat)
        seq = [group(qsc), gather, wmma(2, bpj1, j1, x0, x1, sc, lat), wmma(1, bpj2, j2, q0, q1, qsc, exp)]
        seq[0]()
        if compact:
            count, = struct.unpack("<i", read(src, 4))
            if count != len(expected):
                raise ValueError(f"{label}: got {count} jobs instead of {len(expected)}")
            for name in ("j1", "j2"):
                jobs = read(bufs[name], JOB.size * count) if count else b""
                if sorted(job[10] for job in JOB.iter_unpack(jobs)) != expected:
                    raise ValueError(f"{label}: wrong {name} job sizes, variant {new}")
        for call in seq[1:]:
            call()
        calls.append(seq)
        result.update({name: read(bufs[name], sizes[name]) for name in ("pos", "q0", "q1", "qsc", "y2")})
        sentinel = b"\xa5" * (lat * 4)
        for j, e in enumerate(sorted(picks)):
            row = result["y2"][j * lat * 4:(j + 1) * lat * 4]
            if (e in active) != (row != sentinel):
                raise ValueError(f"{label}: wrong output ownership, variant {new}, expert {e}, row {j}")
        if not new:
            baseline = result
        else:
            for name, got in result.items():
                want = baseline[name]
                if got != want:
                    at = next(i for i, (a, b) in enumerate(zip(want, got)) if a != b)
                    raise ValueError(f"{label} {name} byte {at}: old {want[at]} new {got[at]}")
    if timing:
        compare(cu, label, calls)
    for p in owned:
        check(cu.cuMemFree_v2(p))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    cu = c.CDLL("libcuda.so.1")
    ctx = c.c_void_p()
    check(cu.cuInit(0))
    check(cu.cuCtxCreate_v2(c.byref(ctx), 0, 0))
    try:
        modules = [module(cu, p) for p in (args.old, args.new)]
        if not modules[1][2]:
            raise ValueError("expected a compact WMMA grid in NEW")
        if not modules[0][2] and modules[1][3]:
            check_replay(cu, modules)
        for n in [*range(1, 9), 16]:
            for layout in ("all", "quarter", "empty", "skew"):
                case(cu, modules, n, layout)
        case(cu, modules, 4, "mixed")
        for n in (4, 8, 16):
            case(cu, modules, n, "tails")
        print("40 small cases bitwise equal: plain jobs, pos, q0/q1, scales, y2", flush=True)
        for n in (2, 3, 4, 8):
            case(cu, modules, n, "quarter", timing=True)
            case(cu, modules, n, "single", timing=True)
        for layout in ("empty", "all", "skew", "mixed"):
            case(cu, modules, 4, layout, timing=True)
        print("12 full-size cases bitwise equal")
    finally:
        check(cu.cuCtxDestroy_v2(ctx))
