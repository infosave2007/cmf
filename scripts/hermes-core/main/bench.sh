#!/usr/bin/env bash
# Speed of the 56M's `birth` step on main with the run's flags: a wall-clock stamp on every step line; prints the
# median train-step ms of the log and the median wall ms between steps (steps 9+), and the peak card memory.
#   [E=binary] [LOG=1] [SAVE=1] bash bench.sh TAG BATCH STEPS [ENV=VALUE ...]
# Data: the shards already on main (any four of the mix); SAVE=1 keeps the checkpoint's sha256 (bit-identity gate).
set -u
TAG=$1; B=$2; N=$3; shift 3
D=$HOME/emb56/data; R=$HOME/emb56/bench; mkdir -p "$R"
E=${E:-$HOME/emb56/target/release/cortiq-embryo}
cd "$D"
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
(while :; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i 0; sleep 0.5; done) > "$R/$TAG.mem" &
mp=$!
env CMF_VULKAN_HEAD_TABLE=0 CMF_CUDA_ANCHOR_TC=1 CMF_CUDA_TC_SMALL=1 EMBRYO_LOG_EVERY=${LOG:-1} "$@" \
  "$E" birth --resume keep-final-healed.ckpt \
  --shard b4_toucan_q3_03.u16:0.4 b_lookup19_00.u16:0.2 b_chat_misc.u16:0.3 b_fixexec1.u16:0.1 --val rawval.u16 \
  --batch "$B" --seq 1024 --steps $((15500 + N)) --warmup 4 --lr 1e-4 --lr-restart --eval-every 1000000 --save-every 1000000 \
  --carry --carry-reset-every 16 --carry-eot 32760 --dropless --seed 31 --out "$R/$TAG.ckpt" 2>&1 \
  | python3 -u -c "
import sys,time
for l in sys.stdin: print(f'{time.time():.4f} {l}', end='')" > "$R/$TAG.tlog"
kill $mp
sha=-; [ "${SAVE:-0}" = 1 ] && [ -f "$R/$TAG.ckpt" ] && sha=$(sha256sum "$R/$TAG.ckpt" | cut -c1-16)
rm -f "$R/$TAG.ckpt"
python3 - "$R/$TAG.tlog" "$B" "$R/$TAG.mem" "$sha" <<'PY'
import os, statistics, sys
ts, ms = [], []
for l in open(sys.argv[1], errors="replace"):
    p = l.split()
    if len(p) > 2 and p[1] == "step":
        ts.append(float(p[0])); ms.append(float(p[p.index("ms") - 1]))
lg = int(os.environ.get("LOG", "1"))
d = [(b - a) / lg for a, b in zip(ts, ts[1:])][max(8 // lg, 1):]
b = int(sys.argv[2])
mem = [l.split(",") for l in open(sys.argv[3]) if "," in l]
peak = max((int(m[0]) for m in mem), default=0)
util = [int(m[1]) for m in mem[len(mem) // 3:]] or [0]
if not d:
    print("no steps"); raise SystemExit
w = statistics.median(d) * 1000; m = statistics.median(ms[min(9, len(ms) - 1):])
print(f"B{b}: train_step {m:.0f} ms ({b*1024/m*1000:.0f} tok/s), wall {w:.0f} ms/step ({b*1024/w*1000:.0f} tok/s) "
      f"over {len(d)} steps, peak {peak} MiB, util {statistics.median(util)} %, sha {sys.argv[4]}")
PY
