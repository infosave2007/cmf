"""Bitwise V100 comparison with the reference kernels: cuda_parity.py OLD.cu NEW.cu.

Run on an idle V100 with Python 3.9+ and CUDA 12 NVRTC + driver (no nvcc).
Use either pre-batching or batched nemochonk.cu as OLD and the tiled argmax version as NEW.
Only use trusted source files: the test compiles and launches both kernels.
"""

import argparse
import ctypes as c
import itertools
import random
import statistics
import struct
from array import array
from pathlib import Path


def kernels(src, tag):
    def end(name):
        return src.index("\n}", src.index(" " + name + "(")) + 2

    router = src[end("nc_span_ladder"):end("nc_router_topk_jobs")]
    pick = src[src.rindex('extern "C"', 0, end("nc_pick_chance")):end("nc_pick_chance")]
    argmax = src[end("nc_pick_chance"):end("nc_argmax_rows")]
    return (router.replace("nc_best_lane", tag + "_lane")
            .replace("nc_router_topk_jobs", tag + "_router") + "\n"
            + pick.replace("nc_pick_chance", tag + "_pick")
            + argmax.replace("nc_argmax_", tag + "_argmax_"))


def check(rc):
    if rc:
        raise RuntimeError(f"CUDA/NVRTC status {rc}")


def compile_kernels(old, new):
    marker = 'extern "C" __global__ void nc_wide_init('
    preamble = old[:old.index(marker)]
    if preamble != new[:new.index(marker)]:
        raise ValueError("kernel preambles differ; check shared helpers")
    start = new.index('extern "C" __global__ void nc_span_ladder(')
    ladder = new[start:new.index("\n}", start) + 2]
    code = "\n".join([preamble, ladder, kernels(old, "old"), kernels(new, "new")])
    rtc = c.CDLL("libnvrtc.so.12")
    prog = c.c_void_p()
    check(rtc.nvrtcCreateProgram(c.byref(prog), code.encode(), b"parity.cu", 0, None, None))
    opts = (c.c_char_p * 2)(b"--gpu-architecture=compute_70", b"-std=c++17")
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
    return buf


def test(cu, ptx, old_batched):
    module = c.c_void_p()
    check(cu.cuModuleLoadData(c.byref(module), ptx))

    def function(name, threads):
        f = c.c_void_p()
        check(cu.cuModuleGetFunction(c.byref(f), module, name.encode()))

        def bind(n, *args):
            grid = n if isinstance(n, tuple) else (n, 1)
            values = [c.c_float(x) if isinstance(x, float) else c.c_int(x) if isinstance(x, int) else x
                      for x in args]
            params = (c.c_void_p * len(values))(*(c.addressof(v) for v in values))
            # Keep the argument storage alive and out of the timed section.
            def launch(stream=None, keep=values):
                check(cu.cuLaunchKernel(f, *grid, 1, threads, 1, 1, 0, stream, params, None))
            return launch

        return bind

    def compare(label, old_calls, new_calls):
        # The router is short enough for ctypes dispatch latency to dominate.
        # Replay all repetitions in one graph so only GPU work is timed.
        stream = c.c_void_p()
        check(cu.cuStreamCreate(c.byref(stream), 1))
        graphs = []
        repeats = 128
        for calls in (old_calls, new_calls):
            graph, executable = c.c_void_p(), c.c_void_p()
            check(cu.cuStreamBeginCapture_v2(stream, 0))
            for _ in range(repeats):
                for call in calls:
                    call(stream)
            check(cu.cuStreamEndCapture(stream, c.byref(graph)))
            check(cu.cuGraphInstantiateWithFlags(c.byref(executable), graph, c.c_uint64(0)))
            check(cu.cuGraphDestroy(graph))
            graphs.append(executable)
        start, end = c.c_void_p(), c.c_void_p()
        for event in (start, end):
            check(cu.cuEventCreate(c.byref(event), 0))
        results = [[], []]
        for step in range(12):
            for i in (step % 2, 1 - step % 2):
                check(cu.cuEventRecord(start, stream))
                check(cu.cuGraphLaunch(graphs[i], stream))
                check(cu.cuEventRecord(end, stream))
                check(cu.cuEventSynchronize(end))
                ms = c.c_float()
                check(cu.cuEventElapsedTime(c.byref(ms), start, end))
                if step >= 2:
                    results[i].append(ms.value * 1000 / repeats)
        for executable in graphs:
            check(cu.cuGraphExecDestroy(executable))
        check(cu.cuStreamDestroy_v2(stream))
        for event in (start, end):
            check(cu.cuEventDestroy_v2(event))
        old, new = map(statistics.median, results)
        print(f"{label}: old {old:.3f} new {new:.3f} us per batch")

    def alloc(size):
        p = c.c_uint64()
        check(cu.cuMemAlloc_v2(c.byref(p), c.c_size_t(size)))
        return p

    def upload(ptr, a):
        b = a.tobytes()
        check(cu.cuMemcpyHtoD_v2(ptr, b, c.c_size_t(len(b))))

    def offset(ptr, n):
        return c.c_uint64(ptr.value + n)

    def read(ptr, n):
        buf = c.create_string_buffer(n)
        check(cu.cuMemcpyDtoH_v2(buf, ptr, c.c_size_t(n)))
        return buf.raw

    rng = random.Random(42)
    vocab = 262144
    x, bias = alloc(8 * (vocab + 1) * 4), alloc(1024 * 4)
    # Background transfers expand the two half-precision row parameters
    # in the slot. Check all finite bit patterns, including subnormals
    # and both zeros, plus a partially occupied final thread block.
    halves = array("H", (h for h in range(65536) if h & 0x7c00 != 0x7c00))
    expected = array("f", (v for v, in struct.iter_unpack("<e", halves.tobytes()))).tobytes()
    upload(x, halves)
    dst = alloc(len(expected) + 8)
    expand = function("nc_span_ladder", 256)
    for rows in (1, 257, len(halves) // 2):
        check(cu.cuMemsetD8_v2(dst, 0xa5, c.c_size_t(rows * 8 + 8)))
        expand((rows + 255) // 256, x, dst, rows)()
        if read(dst, rows * 8 + 8) != expected[:rows * 8] + b"\xa5" * 8:
            raise ValueError(f"expert ladder mismatch or overwrite {rows=}")
    print(f"ladder: {len(halves)} finite f16 values bitwise equal")
    # HyJob in nemochonk.cu: 5 u64 + 8 four-byte fields + u64.
    job = 80
    tab = alloc(1024 * job)
    upload(tab, array("I", (i + 1 for i in range(1024 * job // 4))))
    stride = 128 * (8 + 2 * job)
    out = [alloc(stride), alloc(stride)]
    routers = [function(tag + "_router", 256) for tag in ("old", "new")]
    count = 0
    for e, mode in itertools.product([1, 17, 31, 127, 255, 256, 257, 511, 512, 513, 777, 1024], range(4)):
        def value(i):
            if mode == 0:
                return rng.uniform(-6, 6)
            if mode == 1:
                return 0
            if mode == 2:
                return float("nan") if i % 5 == 0 else i % 3
            return float("-inf")

        upload(x, array("f", map(value, range(8 * e))))
        upload(bias, array("f", (value(i + 1) if mode in (0, 2) else 0 for i in range(e))))
        for n, k, score in itertools.product(range(1, 9), [1, 8, 10, 16], [0, 1]):
            if k > e:
                continue
            calls = []
            for route, p in zip(routers, out):
                check(cu.cuMemsetD8_v2(p, 0, c.c_size_t(stride)))
                launch = route(n, x, bias, tab, tab, p, offset(p, 512),
                      offset(p, 1024) if n == 1 else c.c_uint64(),
                      offset(p, 1024 + 128 * job) if n == 1 else c.c_uint64(),
                      c.c_uint64(1000), c.c_uint64(2000), c.c_uint64(3000),
                      n, e, k, 1.7, score, 1024, 2048, 7, 9, 4.5)
                launch()
                calls.append(launch)
            if read(out[0], stride) != read(out[1], stride):
                raise ValueError(f"router mismatch {e=} {mode=} {n=} {k=} {score=}")
            count += 1
            if e == 512 and mode == 0 and k == 10 and score == 0 and n in (1, 2, 3, 4, 8):
                compare(f"router E=512 k=10 n={n}", calls[:1], calls[1:])
    print(f"router: {count} cases bitwise equal (IDs, weights, both job tables)")
    old_max = function("old_argmax_rows", 1024)
    small = function("new_argmax_rows", 1024)
    parts = function("new_argmax_parts", 256)
    finish = function("new_argmax_finish", 128)
    # Reuse the tail of the output buffer exactly as the engine does.
    scratch = offset(out[1], 16 * 8)
    count = 0
    for v in [1, 997, 4097, 65535, 65536, 65537, vocab, vocab + 1]:
        tiles = (v + 2047) // 2048
        for special in (False, True):
            if special:
                nan, inf = float("nan"), float("inf")
                logits = array("f", [nan]) * (8 * v)
                # All NaNs; sole valid -inf; ties including signed zeros; partial last tile.
                logits[2 * v - 1] = -inf
                for r, a, b in [(2, -0.0, 0.0), (3, inf, inf), (4, -inf, -inf), (5, 7, 7)]:
                    logits[r * v + min(2047, v - 1)] = a
                    logits[r * v + v - 1] = b
                logits[7 * v - 1] = 9
                logits[7 * v] = 3
            else:
                logits = array("f", (rng.uniform(-6, 6) for _ in range(8 * v)))
            upload(x, logits)
            for n in range(1, 9):
                for p in out:
                    check(cu.cuMemsetD8_v2(p, 0, c.c_size_t(32)))
                old_calls = [old_max(n, x, out[0], n, v)]
                new_calls = ([small(n, x, out[1], n, v)] if v < 65536 else
                             [parts((tiles, n), x, scratch, v), finish(n, scratch, out[1], tiles)])
                for call in old_calls + new_calls:
                    call()
                if read(out[0], 32) != read(out[1], 32):
                    raise ValueError(f"argmax mismatch {v=} {n=} {special=}")
                count += 1
                if not special and v == vocab and n in (1, 2, 4, 8):
                    compare(f"argmax vocab={v} n={n}", old_calls, new_calls)
    print(f"argmax: {count} cases bitwise equal")
    ids = alloc(32)
    before, after = (function(tag + "_pick", 1024) for tag in ("old", "new"))
    for v in [1, 997, 1025, 4097, vocab, vocab + 1]:
        picks = array("I", ((r * 319 + v - 1) % v for r in range(8)))
        logits = array("f", (rng.uniform(-6, 6) for _ in range(8 * v)))
        for r, t in enumerate(picks):
            logits[r * v + t] = 7 + r
        upload(x, logits)
        upload(ids, picks)
        for n in range(1, 9):
            for p in out:
                check(cu.cuMemsetD8_v2(p, 0, c.c_size_t(32)))
            old_calls = [before(1, offset(x, r * v * 4), offset(ids, r * 4), offset(out[0], r * 4), v)
                         for r in range(n)]
            if old_batched:
                old_calls = [before(n, x, ids, out[0], v)]
            new_calls = [after(n, x, ids, out[1], v)]
            for call in old_calls + new_calls:
                call()
            if read(out[0], 32) != read(out[1], 32):
                raise ValueError(f"pick mismatch {v=} {n=}")
            if v == vocab and n in (1, 2, 4, 8):
                compare(f"pick vocab={v} n={n}", old_calls, new_calls)
    print("pick: 48 cases bitwise equal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    old = args.old.read_text()
    ptx = compile_kernels(old, args.new.read_text())
    cu = c.CDLL("libcuda.so.1")
    ctx = c.c_void_p()
    check(cu.cuInit(0))
    check(cu.cuCtxCreate_v2(c.byref(ctx), 0, 0))
    try:
        test(cu, ptx, "row[ids[r]]" in kernels(old, "old"))
    finally:
        check(cu.cuCtxDestroy_v2(ctx))
