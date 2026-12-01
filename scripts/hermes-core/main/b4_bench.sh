#!/usr/bin/env bash
# The 340M (base4) trainer on main's RTX 3060: a short resumed birth run with base4's flags (carry, dropless, T1024)
# from a base4 stage checkpoint, on shards already on main; the step times are in the log's step lines (every 10th).
#   [SEQ=1024] [LR=5e-6] [KEEP=1] bash b4_bench.sh TAG BINARY BATCH STEPS [more birth args, e.g. --accum 8]
# env passes through (CMF_CUDA_GEMM_BF16=1, CMF_CUDA_LANES=4, CMF_VULKAN_OP_TS=1, CMF_CUDA_ALLOC_LOG=8000000 ...);
# it detaches itself; the log ~/b4bench/TAG.log ends with "RUN_EXIT <code>"; KEEP=1 keeps the checkpoint (bit gates).
# The checkpoint: ~/b4bench/runs/hermes_core_base4_colab_20261121/ckpt/base4-step4362200.ckpt (from the Hub,
# infosave/cmf-experiments; CK= another).
# The 3060's B8-equivalent setting (1.12): BATCH 8 with --accum 8, CMF_CUDA_GEMM_BF16=1 CMF_CUDA_LANES=4.
set -u
if [ -z "${B4RUN_CHILD:-}" ]; then
  export B4RUN_CHILD=1
  mkdir -p ~/b4bench
  setsid nohup bash "$0" "$@" < /dev/null > /dev/null 2>&1 &
  echo "started $!"; exit 0
fi
TAG=$1; BIN=$2; B=$3; N=$4; shift 4
C=${CK:-$HOME/b4bench/runs/hermes_core_base4_colab_20261121/ckpt/base4-step4362200.ckpt}; D=$HOME/emb56/data
S0=$(grep -ao '"step":[0-9]*' "$C" | head -1 | cut -d: -f2)
export CMF_CUDA_ANCHOR_TC=${CMF_CUDA_ANCHOR_TC:-1} CMF_CUDA_TC_SMALL=${CMF_CUDA_TC_SMALL:-1} CMF_CUDA_BAND_SPLIT=${CMF_CUDA_BAND_SPLIT:-1} \
  CMF_CUDA_DYN_TAIL=${CMF_CUDA_DYN_TAIL:-0} CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu
env | grep -E "^CMF_" | sort > ~/b4bench/$TAG.log
"$BIN" birth --resume "$C" --shard $D/b4_fwe_04.u16:0.5 $D/b4_ruwiki_00.u16:0.1 $D/b4_fw2ru_01.u16:0.2 $D/b_magpie.u16:0.1 \
  $D/b_fixexec5.u16:0.1 --val $D/bv_help1.u16 --batch "$B" --seq "${SEQ:-1024}" --steps $((S0 + N)) --warmup 10 --lr "${LR:-5e-6}" \
  --lr-restart --eval-every 1000000 --save-every 1000000 --carry --carry-reset-every 16 --carry-eot 32760 --dropless \
  --out ~/b4bench/$TAG.ckpt "$@" >> ~/b4bench/$TAG.log 2>&1
echo "RUN_EXIT $?" >> ~/b4bench/$TAG.log
[ "${KEEP:-0}" = 1 ] || rm -f ~/b4bench/$TAG.ckpt
