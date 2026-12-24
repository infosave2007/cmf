# Dory 2.0 4B → CMF, journal

- Vendor: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-{BF16,GGUF}, llama.cpp fork shan18/llama.cpp @ c7a2009584dce855eb7dece379010e89f1ceb521 (built on main, CPU, `~/dory2/llama/build`).
- Loop conditioning is a function of (pass, loop count) only → baked into tables by the packer: 92 M parameters less in the file, same arithmetic.
- File's default loop count 2 (NVIDIA's recommendation; the source config says 4), `--loops 1..4`.

## 24.12 afternoon: the fast paths (RTX 3060 on main unless said otherwise)

- **PPL** (`cortiq ppl FILE -f data/wiki_test.txt --windows 12 --window-len 512`): f16 host 14.718; q8_2f 14.757 CUDA, 14.755 Vulkan; q4tp 16.363 → 15.634 (loop tables, a_proj, b_proj exact) → **15.158** (head q8_2f). Other groups on q8 on top of 15.634: out_proj 15.555, adapter 15.644, embed 15.633, q/k 15.514, down 15.637, v_proj 15.584: not worth the bytes. Final q4tp file 2,357,921,004 bytes; q8_2f 4.09 GB; f16 8.07 GB.
- **CUDA**, compute capability 8: matvec reads one group a lane, no read ahead: 1 row 22.4 → 19.0 ms, 4 rows 23.9 → 21.1 (q8); q4tp 13.6 → 11.8 / 14.6 → 13.8.
- **Vulkan**: prompts by `zi_mm` on the matrix units (weights unpacked in the kernel, 128×128 tiles, chunk 512): 12,000 chars first token q8 4.4 s, q4tp 3.6 s (was 16.1 / 10.7 s on 16,000 chars). 256 tiles, 64 tiles, f32 activations: worse. 16-row tiles for a pass of 5–16 rows: 76 ms against 41: rejected.
- Vulkan few-row kernels: eight rows a dispatch, neighbour lanes read neighbour words, nothing unrolled: 4 rows q8 36.8 → 28, q4tp 61.8 → 23; 8 rows q8 86.5 → 41.5, q4tp 118.6 → 47 ms.
- **The drift of a 1-row pass on Vulkan was the host's clock**: the thread slept in the wait, its core fell to 800 MHz, and recording a list and sampling took five times as long. Now the list of the next step is recorded while the card works on this one, and the host spins as CUDA's wait does: 20.1 → 19.4 ms q8, 15.2–20.6 → 14.6 q4tp; 4 at once 81.9 → 105.5 tok/s.
- Sampled T=1, one by one / 4 at once / 8 at once, tok/s: CUDA q8 53.6 / 159.9 / 229.4; CUDA q4tp 81.7 / 230.9 / 331.4; Vulkan q8 49.6 / 105.5 / 129.3; Vulkan q4tp 63.0 / 123.5 / 124.0.
- Guessed rows, sampled, one by one, 0 / 3 / 7 at most: CUDA q4tp 70.2 / 76.1 / 75.8, Vulkan q4tp 59.0 / 62.3 / 60.5, CUDA q8 47.4 / 51.5, Vulkan q8 45.7 / 47.9. The default stays 3, up to 7 on a text that repeats itself.
- Parity after all of it (`cmp.py`, 24 steps): fact, code, chat, long at 1, 2, 4 loops, both KV modes: KL 4e-7–3.4e-3 to the host, CUDA = Vulkan to 1e-6; q4tp 6e-5 (code), 5e-3 (fact).
- Found in master and mended here: the sealed (turbo) decode of Dory 1.0 on CUDA launched `hy_scores`, `hy_values`, `hy_finish` with fewer arguments than they take.
- **CUDA prompts**: `d2_scan` 2275 → 990 µs a layer (24 blocks instead of 32: one wave on 28 SMs; one load a lane; a row on its way while the one before is worked on; PPL identical), chunk 512 → 1024 rows. First token q4tp: 4,000 tokens 2.31 s, 32,000 29.8 → 23.9 s.
- **Turbo, what carries over from Dory 1.0**: the router does not: the state after pass 1 of 2 cannot be read (PPL 2862, 20911 with its own exit gate; pass 1 of 4: 34473), because every table depends on the loop count. The far field does (HD 128, 3 heads a KV head). New: a prompt read in ONE loop, its last 256 rows in all of them; the later passes' states start from the first's copy. Perplexity after a prompt of 1024 rows 11.479 → 11.546 (tail 256), 11.577 (tail 64), one loop to the end 12.244; after 4096 rows 9.010 → 9.030 (tail 64).
- Turbo settings on CUDA (`CMF_DORY_KV=last_loop CMF_DORY_O1=32,1536,4,8192 CMF_DORY_TAIL=256`), RTX 3060, q4tp, first token / decode / card peak: 4,000: 1.69 s / 76.1 / 3275 MiB; 16,000: 6.91 / 77.7 / 3553; 32,000: 13.11 / 77.6 / 3553. Standard at 32,000: 23.92 s / 61.7 tok/s / 4835 MiB.

## 24.12 evening: turbo files on every card, final figures

- **Turbo**: the far field and the ring of exact rows on Vulkan and Metal too; a turn's mark also copies the sealed K, V and far field, so a turn with reasoning rewinds instead of reading all again. With 512 exact rows a planted code was lost with reasoning on (1–3 of 14; standard file 13); with 2,048: 13 of 14, no reasoning 14 of 14, CUDA and Vulkan alike (`chkfile.sh`, 40,000 characters, the code asked for in the second turn). Final header: `--o1 32,3584,4,8192 --exact-rows 2048 --full-tail 256`, weights `keep2.bin`. A second fit of the weights was started and stopped on the owner's word.
- **Metal, several 4-bit rows**: single-row reads side by side cost 201–265 ms for 4 rows and 505 for 8; the engine's GEMM of eight rows (`q4tp_mul_mm_n8`) 83 and 89 ms. Eight answers at once 29.5 → 76.4 tok/s, 4 greedy ones 31.1 → 54.9 with the same texts.
- **Final figures, RTX 3060, `cortiq bench --core`** (decode tok/s / first token s / peak MiB):
  - turbo CUDA: 1,000 79.4 / 0.49 / 3215; 4,000 76.3 / 1.69 / 3275; 16,000 73.8 / 7.71 / 3537; 32,000 73.2 / 14.72 / 3537; 64,000 73.7 / 28.81 / 3537.
  - turbo Vulkan: 75.7 / 0.59 / 2820; 74.0 / 2.09 / 2930; 71.1 / 9.51 / 3542; 71.1 / 20.95 / 4042; 64,000 56.6 / 50.38 / 5034 (the prompt's rows stay on the card until it is read).
  - q4tp CUDA: 79.5 / 0.57 / 3223; 76.4 / 2.30 / 3287; 69.2 / 10.31 / 4053; 61.3 / 23.92 / 4835. Vulkan: 75.7 / 0.73 / 2818; 73.9 / 2.96 / 2964; 65.4 / 12.89 / 3614; 56.0 / 28.93 / 4250.
  - q8_2f CUDA: 51.9 / 0.57 / 4721; 50.6 / 2.30 / 4785; 47.3 / 10.27 / 5553; 43.8 / 23.82 / 6335. Vulkan: 52.7 / 0.82 / 4284; 51.9 / 3.33 / 4430; 47.4 / 14.32 / 5086; 42.2 / 31.78 / 5727.
- **At once, sampled, 1 / 4 / 8**: turbo CUDA 82 / 223.3 / 309.5, Vulkan 74 / 140.2 / 180.3; q8_2f (earlier build) CUDA 54 / 153.5 / 215.2, Vulkan 53 / 124.0 / 169.7.
- **PPL 12×512**: turbo 15.152 CUDA, 15.171 Vulkan; q4tp 15.158 / 15.157; q8_2f 14.757 / 14.757; f16 on the host 14.718. **GSM8K, 60 questions, direct, greedy, CUDA**: turbo 53, q4tp 54, q8_2f 52.
- **M4, Metal** (decode / first token): turbo 1,000 26.9 / 3.17, 4,000 26.7 / 12.45; q4tp 26.3 / 4.34, 26.6 / 18.34; q8_2f 1,000 17.3 / 4.69.
- Rebased onto master (0.9.67) without conflicts.
