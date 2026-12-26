# M3 Ultra (Apple Gen 15) & Dual-Mac TB5 RDMA Optimizations (`mlx-serve-ultra`)

`mlx-serve-ultra` (`dellathefella/mlx-serve-ultra`, `-ultra` release track) tunes `mlx-serve` specifically around **Apple M3 Ultra (80-core Gen 15 GPU)** silicon, **2-node Thunderbolt 5 RDMA (`TP=2` JACCL)** clusters (`512 GB` combined unified memory, `1,638 GB/s` aggregate memory bandwidth), and **zero-SSD networked prefix caching** backed by Valkey + TieredKV FP4.

---

## 1. Live `2× M3 Ultra` (`512 GB`, `TP=2`) Results

Measured on `2× Mac Studio M3 Ultra` (`2 × 256 GB`, dual-port Thunderbolt 5 RDMA `rdma_en4+rdma_en5`) serving **lossless `DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless` (`~280 GB`, `--no-w8a8`)** with `--prefix-cache-disk off` and Valkey L2 (`valkey://...:6379?ttl=86400`):

| Workload | Earlier Stock Fork Baseline | `mlx-serve-ultra` (`v26.12.6-ultra.1`) | Gain / Silicon Efficiency |
|---|---:|---:|---|
| **`16.3K` Cold Prefill** (`16,328 + 250` tok) | `~1,495 tok/s` (`14.14 s` wall) | **`1,612.7 tok/s`** (`13.01 s` wall) | **`+118 tok/s`** prefill, **`89.2 tok/s`** decode |
| **`71.6K` Cold Prefill** (`71,578 + 250` tok) | `~1,585 tok/s` (`47.79 s` wall) | **`1,638.3 tok/s`** (`46.74 s` wall) | **`97.5%`** of zero-network GPU ceiling, **`84.3 tok/s`** decode |
| **`142.4K` Cold Prefill** (`142,426 + 250` tok) | `~1,599 tok/s` (`91.44 s` wall) | **`1,640.2 tok/s`** (`89.74 s` wall) | **`4.95 s` / 8K chunk = `98.4%` of physical GPU ceiling**, **`88.4 tok/s`** decode |
| **`17.8K` Code Edit / Refactor Decode** (`--pld --dspark`) | `~68–73 tok/s` | **`100.0 tok/s` sustained** (`145 tok/s` bursts) | **`+37% to +100%`** faster agentic patch/refactor generation |
| **Warm Multi-Turn Restore (`142.4K` ctx, Valkey L2)** | N/A *(no remote tier in stock)* | **`35,000–48,000+ tok/s`** (`~3 s`) | **`~25×–30×` faster** than cold prefill with **`0` Mac NVMe writes** |

---

## 2. Apple Gen 15 (M3 Ultra) Silicon Roofline

Unlike M5-class GPUs with dedicated NAX neural matrix accelerators, M3 Ultra (Apple Gen 15, 80 GPU cores) executes `8×8` `simdgroup_matrix` operations on its shared FP32 shader ALU pipeline:

- **Sustained Matrix Compute Ceiling:** On-device GEMM profiling (`[8192, 4096] × [4096, 5120]`) measures **`18.02 TFLOPS` sustained per M3 Ultra (`36.04 TFLOPS` across `2× M3 Ultra`)** identically across `BF16` (`19.07 ms`), `FP16` (`19.18 ms`), and `FP32` (`20.22 ms`).
- **Quantized & Custom Matrix Saturation:** MLX's `MXFP4` `gather_qmm` (`67.98 ms` for `1,159.6 GFLOPs` on `[49152, 5120] -> [2304]`) sustains **`17.05 TFLOPS` (`94.6%` of dense `BF16` GEMM speed)**, and `idx_simd_wide` sustains **`18.27 TFLOPS`**.
- **Zero-Network Single-GPU Floor (`L = 8,192`, 20 CED Encoder Layers):** Summing every isolated per-rank GPU shader stage across 20 CED encoder layers (`q_kv` `9.48 ms` + `wq_b` `19.97 ms` + `wo_a` `15.32 ms` + `wo_b` `20.32 ms` + `shared` `17.63 ms` + `moe gu` `67.98 ms` + `moe dn` `35.57 ms` + `attnGather` `25.99 ms` + `HC` `10.91 ms` + `route/perm/act/combine` `~7 ms` + `compress/indexer` `~12 ms`) yields **`~4,873 ms` per 8K chunk (`~1,681 tok/s`)** with zero network communication.
- **Achieved `TP=2` Efficiency:** Our 2-half overlapped GPU/RDMA pipeline executes live `TP=2` 8K encoder chunks in **`4,950–4,970 ms` (`~1,652 tok/s` per chunk, `1,640.2 tok/s` end-to-end with 40-layer tail replay) — `98.4%` of the bare zero-network silicon floor**.

---

## 3. What Was Optimized

### A. Gen 15 `simdgroup_matrix` Decode & Prefill Metal Kernels
Stock non-NAX fallbacks left Gen 15 SIMD matrix paths underutilized across DeepSeek V4.1's Hyper-Connections (HC), Lightning Indexer (DSA), and MLA decode projections. `mlx-serve-ultra` adds formal 4-gate contract-verified (`worst <= 2e-6 * peak`) Metal kernels:

- **DSA / Lightning Indexer (`idx_simd_wide.metal`, `idx_simd_wide_gather.metal`, `dec_idx_score_simd.metal`):** Replaces scalar non-NAX indexer scoring with tiled `simdgroup_matrix` kernels hitting `18.27 TFLOPS` on wide chunks and low-latency parallel scoring during decode.
- **Hyper-Connections (`hc_mix_simd.metal`, `dec_ffn_in.metal`):** Blockwise `fp32`-accumulated `simdgroup_matrix` HC mixing paired with **asymmetric HC fusion** in `wideLayer`—1-pass `hcMixNormFused` (`5.11 ms/layer`) on attention HC and fused `hcExpandNormLaunch` + `hc_mix_simd` (`5.80 ms/layer`) on FFN HC—plus fused `TP` FFN entry during decode.
- **1-Launch `O(N)` MoE Permutation Invert (`moe_perm.metal`):** Replaces the second `49,152`-element GPU radix `argsort(order)` + `floor_divide` + `2× take` in `moePrefill` (`11` Metal kernel dispatches → `1` `O(N)` scatter/gather launch).
- **MLA Decode & Speculative Verify (`dec_attn_simd.metal`, `attn_qk_simd.metal`, `attn_qk_t_simd.metal`, `attn_pv64_simd.metal`, `gate_gemm_simd.metal`):** `simdgroup_matrix` multi-row attention/gate paths, `MIX_FIRST` staged `in_proj` (`R = 2`), register-pressure-tuned `dec_wq_b`, coalesced `MXFP4` MoE reads, and `g15` SDK dispatch plans.

### B. 2-Half Overlapped `TP=2` GPU/RDMA Pipeline (`wideLayer`)
In MLX, `Link.allSum` runs on `cpuStream()`. Calling `asyncEvalAll` on a downstream *GPU* op (`hcExpand`) encodes an `encodeWaitForEvent` barrier directly into Metal's in-order `MTLCommandQueue`, stalling subsequent GPU GEMMs behind CPU JACCL RDMA transfers.

- **180 → 80 RDMA Collectives per 8K Chunk:** `wideLayer` (`L >= 4,096`) pipelines two `4,096`-row halves instead of 7× `1,280`-row `wo_b` slices, cutting `80` `allSum` barriers per 20-layer encoder chunk.
- **Zero-Stall `cpuStream()` Overlap:** Pure `cpuStream()` `tpSum` outputs (`heads[0]`, `heads[1]`, `moe_sums[0]`, `moe_sums[1]`) are committed via `asyncEvalAll` *before* constructing GPU `hcExpand` consumers, overlapping `3.36 GB` of TB5 RDMA traffic behind `30–62 ms` GPU GEMM blocks.
- **Single-Dequant Shared Expert Reuse (`sharedWithDense`):** Shared-expert weights are dequantized once per layer and reused across both `4,096`-row halves.
- **`TP` CED Encode + Fused `TP` Drafts:** Enables `ced_split = 20` encoder-only bulk prefill under `TP >= 2` (skipping decoder layers `20..39` until the final `sliding_window` tail replay) alongside `--dspark` + `--pld` multi-row verification and non-NAX `spAutoActive`.

### C. Zero-SSD Networked Prefix Cache: Chunked Valkey (`1M`-Token Ready) + TieredKV FP4
To protect soldered Mac Studio NVMe drives from multi-terabyte KV cache write wear while keeping multi-agent contexts persistent across restarts:

- **TieredKV FP4 MLA Compression (`tiered_kv_fp4.metal`):** Compresses DeepSeek V4.1 MLA + indexer KV snapshots to **`62.65 MB` per rank at `142,426` tokens** (`~461 bytes/token` per rank), fitting **`~380` `142K`-token sessions inside `24 GB` of L1 RAM** (~4× denser than unquantized KV).
- **Chunked Valkey L2 (`valkey_tier.zig`):** Splits large snapshots into `256 MB` RESP2 chunks (`up to 32 chunks / 8 GB`), scaling cleanly up to **`1,000,000`-token contexts**. Namespace hashes fold in `layout_key`, `pack_id`, `settings`, quantization config, `wire_id`, and `build_options.version` so incompatible upgrades never collide.
- **Non-Blocking & Fail-Open:** Restores run off the GPU thread under bounded deadlines (`35,000–48,000+ tok/s` effective prefill speed over LAN) and exports run asynchronously in the background. Pairing Valkey with `--prefix-cache-disk off` delivers **zero internal Mac SSD writes**.

### D. Multi-Agent Scheduling & Fork Isolation
- **`--prefill-decode-share` in macOS Settings UI:** Exposes interleaved `1,024`-token prefill chunk sharing in the Swift app Settings so active decode streams keep flowing smoothly while another developer or subagent prefills a cold prompt.
- **Dedicated `-ultra` Release Channel:** Builds carry `-ultra` versioning (e.g. `26.12.6-ultra.1`) and point `UpdateChecker` to `dellathefella/mlx-serve-ultra` so upstream releases never overwrite M3 Ultra optimizations.

---

## 4. Recommended `2× M3 Ultra` Production Configuration

**Worker node (`Studio0`, rank 1 over dual-port TB5 RDMA):**
```bash
/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve worker \
  --coordinator 10.254.77.1:32323 \
  --device rdma_en4+rdma_en5 \
  --model-dir ~/.mlx-serve/models
```

**Coordinator node (`Studio1`, rank 0 + HTTP API):**
```bash
/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve --serve \
  --host 0.0.0.0 --port 11234 --metrics \
  --dist tensor \
  --dist-coordinator 10.254.77.1:32323 \
  --dist-device rdma_en4+rdma_en5 \
  --dist-model ~/.mlx-serve/models/ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless \
  --pld --pld-draft-len 5 --pld-key-len 3 \
  --dspark --no-w8a8 \
  --max-concurrent 4 \
  --prefill-decode-share 0.25 \
  --prefix-cache-entries 128 \
  --prefix-cache-mem 24GB \
  --prefix-cache-disk off \
  --prefix-cache-valkey "valkey://10.0.6.10:6379?ttl=86400" \
  --prefix-cache-valkey-namespace studio-cluster
```
