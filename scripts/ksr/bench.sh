#!/usr/bin/env bash
# bench.sh FILE BACKEND IN_DIR SIDE... : the time of an x4 upscale to a SIDE x SIDE picture.
#
#   CORTIQ=/path/to/cortiq bench.sh model.cmf cuda inputs 1024 2048 4096 8192
#
# IN_DIR holds in_<side/4>.png. BACKEND: cuda | vulkan | metal | cpu. One JSON line a size:
# {"side", "tiles", "total_s" (the second pass in one process), "cold_s" (the first), "load_s", stages, "vram_mb", "rss_mb"}.
# vram_mb is the card's peak above what was in use before (nvidia-smi, 100 ms samples).
set -u
F=$1; be=$2; D=$3; shift 3
B=${CORTIQ:-cortiq}
case $be in cuda) E="CMF_GPU=cuda";; vulkan) E="CMF_GPU=1 XDG_RUNTIME_DIR=/tmp";; metal) E="CMF_GPU=1";; cpu) E="CMF_GPU=0";; *) exit 1;; esac
for s in "$@"; do
  log=$(mktemp); err=$(mktemp); vlog=$(mktemp); vp=""; base=0
  if command -v nvidia-smi >/dev/null && [ $be != cpu ]; then
    base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > $vlog 2>/dev/null & vp=$!
  fi
  if [ "$(uname)" = Darwin ]; then
    env $E /usr/bin/time -l $B upscale --model $F --input $D/in_$((s / 4)).png $D/in_$((s / 4)).png --output /tmp/bench_out --scale 4 --timings > $log 2> $err
    rss=$(awk '/peak memory footprint/ {printf "%d", $1 / 1048576}' $err)
  else
    env $E python3 - "$B" "$F" "$D/in_$((s / 4)).png" $log $err <<'PY'
import resource, subprocess, sys
b, f, i, log, err = sys.argv[1:]
subprocess.run([b, "upscale", "--model", f, "--input", i, i, "--output", "/tmp/bench_out", "--scale", "4", "--timings"], stdout=open(log, "w"), stderr=open(err, "w"))
open(err, "a").write("\nRSS_MB %d\n" % (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024))
PY
    rss=$(awk '/RSS_MB/ {print $2}' $err)
  fi
  [ -n "$vp" ] && { kill $vp 2>/dev/null; wait $vp 2>/dev/null; }
  peak=$(sort -n $vlog | tail -1); [ -n "$peak" ] && peak=$((peak - base))
  python3 -c "
import json, sys
cold, d = [json.loads(l) for l in open('$log') if l.startswith('{')][-2:]
d.update(cold_s=cold['total_s'], side=$s, backend='$be', vram_mb=${peak:-0}, rss_mb=${rss:-0})
print(json.dumps(d))"
  rm -f $log $err $vlog
done
