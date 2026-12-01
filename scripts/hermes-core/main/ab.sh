#!/usr/bin/env bash
# A/B of a trainer setting on main: the same 56M run from the release checkpoint (same seed, same shards) with and
# without it; prints the held-out losses at the end and the wall speed.
#   bash ab.sh TAG STEPS LR [ENV=VALUE ...]
set -u
TAG=$1; N=$2; LR=$3; shift 3
D=$HOME/emb56/data; R=$HOME/emb56/bench; mkdir -p "$R"
E=${E:-$HOME/emb56/target/release/cortiq-embryo}
cd "$D"
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
vals=(); for v in ${VALS_AB:-tools=bv_tools.u16 chat=bv_chat.u16 lookup18=bv_lookup18.u16 fixexec1=bv_fixexec1.u16 toucan=bv4_toucan_q3.u16 fwe=bv4_fwe.u16}; do vals+=(--val-extra "$v"); done
t0=$(date +%s)
env CMF_VULKAN_HEAD_TABLE=0 CMF_CUDA_ANCHOR_TC=1 CMF_CUDA_TC_SMALL=1 "$@" \
  "$E" birth --resume keep-final-healed.ckpt \
  --shard ${SHARDS_AB:-b4_toucan_q3_03.u16:0.4 b_lookup19_00.u16:0.2 b_chat_misc.u16:0.3 b_fixexec1.u16:0.1} --val rawval.u16 "${vals[@]}" \
  --batch ${BATCH:-6} --seq 1024 --steps $((15500 + N)) --warmup ${WARMUP:-300} --lr "$LR" --lr-restart --eval-every "$N" --save-every 1000000 \
  --carry --carry-reset-every 16 --carry-eot 32760 --dropless --seed 41 --out "$R/$TAG.ckpt" > "$R/$TAG.log" 2>&1
code=$?
rm -f "$R/$TAG.ckpt"
echo "$TAG exit $code, $(( $(date +%s) - t0 )) s | $(tr '\r' '\n' < "$R/$TAG.log" | grep -a 'val loss' | tail -1 | sed 's/  */ /g' | cut -c1-400)"
