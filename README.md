# halowire

Hand-written **AMD RDNA 3.5 (`gfx1151` / Strix Halo / Radeon 8060S)** AMDGPU ISA Q4_0 GEMV and LPDDR5X roofline microbenchmark — pushing both raw reads (**244.7 GB/s**, **95.6%** of theoretical 256 GB/s LPDDR5X-8000 pin bandwidth) and single-token quantized Q4_0 GEMV (**243.7 GB/s**, **99.6%** of the 244.7 GB/s silicon ceiling, **95.2%** of 256 GB/s pin bandwidth, `max_abs_err = 1.9e-06`) right onto the physical LPDDR5X refresh limit.

## Measured Silicon Hillclimb (`gfx1151`, Radeon 8060S, 40 CUs, Cold MALL `[8192×8192] × 12 = 432 MiB`)

| Version | Key Change | Min ms / matvec | GB/s | % of 244.7 raw / 256 pin | Max abs err | Result |
|---|---|---:|---:|---:|---:|---|
| `v0_baseline` | 1 row/wave, 4w/WG, `vmcnt(0)` | `0.3016` | `125.2` | `51.2% / 48.9%` | `1.9e-06` | Baseline (`~17.9 tok/s @ 7 GB`) |
| `v2_swpipe3` | 3-slot (2-ahead) software pipeline, `vmcnt(2)` | `0.2810` | `134.5` | `55.0% / 52.5%` | `1.9e-06` | Accepted (`+7.4%`) |
| `v3_lds_x` | 32 KiB XOR-swizzled fp32 LDS `x` + 8w/WG (`ds_load_b128`) | `0.2290` | `165.0` | `67.4% / 64.5%` | `1.9e-06` | Accepted (`+22.7%`) |
| `v4_2blk_lds` | 2 consecutive Q4 blocks/lane (`2× b128` qs + `1× b32` scales) | `0.2087` | `180.9` | `73.9% / 70.7%` | `1.9e-06` | Accepted (`+9.6%`) |
| `v7_r2_lds` | `R=2` sequential contiguous rows/wave reusing LDS `x` | `0.2050` | `184.0` | `75.2% / 71.9%` | `1.9e-06` | Accepted (`+1.7%`) |
| `v8a_slc` | `slc` streaming cache policy on weight/scale loads | `0.1953` | `193.0` | `78.9% / 75.4%` | `1.9e-06` | Accepted (`+4.9%`) |
| `v9b_4w_r2` | 4 waves / 128 threads per WG (`R=2`, 1024 WGs) | `0.1862` | `202.6` | `82.8% / 79.1%` | `1.9e-06` | Accepted (`+5.0%`) |
| `v10d_4w_r2_cu` | CU mode (`WGP_MODE=0`, 2 WGs/CU, local 64 KiB LDS + L0) | `0.1805` | `209.0` | `85.4% / 81.6%` | `1.9e-06` | Accepted (`+3.2%`) |
| `v12a_pipe4` | 4-slot / 3-ahead prefetch (`vmcnt(9)`, 62 VGPRs) | `0.1740` | `216.7` | `88.6% / 84.6%` | `1.9e-06` | Accepted (`+3.7%`) |
| `v15_repack` | Single-stream `1152 B` groups (`[1024 B qs][128 B scales]`) | `0.1626` | `232.2` | `94.9% / 90.7%` | `1.9e-06` | Accepted (`1.85×` vs v0) |
| `v16a_pipe3` / `v16b_pipe5` | 3-slot (`53` VGPRs) / 5-slot (`71` VGPRs) on `v15_repack` | `0.1626` | `232.2` | `94.9% / 90.7%` | `1.9e-06` | Rejected (`v15` 4-slot stayed fastest) |
| `v17b_branchless` (`R=2`) | 4-deep pipelined LDS `x` fill + pre-barrier weight prologue + branchless drain | `0.1622` | `232.7` | `95.1% / 90.9%` | `1.9e-06` | Accepted (`+14.7%` warm `[512×8192]`) |
| `v17b_r1_2048wg` (`R=1`) | `R=1` (2048 WGs, 4 rows/WG): all 4 slots pre-barrier, straight-line drain | `0.1590` | `237.4` | `97.0% / 92.7%` | `1.9e-06` | Accepted (`+4.7 GB/s` vs `R=2`) |
| `v19c_coal_gds` | Coalesced `[512B blk0][512B blk1][128B sc]` + **`glc dlc slc`** full bypass | `0.1577` | `239.4` | `97.8% / 93.5%` | `1.9e-06` | Accepted (`+2.0 GB/s`; eliminates slow-round cliffs) |
| `v20a/b/c` (zero-LDS) | Zero-LDS (`0 B`), zero `s_barrier`, L0-cached `x` (`1w/2w/4w`) | `0.1996` | `189.1` | `77.3% / 73.9%` | `1.9e-06` | Rejected (stride-256B `x` causes 32-way L0 contention) |
| `v22d_4w_fast_cu` | `v19c` + 12+4 deep L2→LDS fill + zero-LDS DPP (`row_shr:4/8` + `readlane 15/31`) | `0.1582` | `238.5` | `97.5% / 93.2%` | `1.9e-06` | Accepted (`+0.5 GB/s` vs `v19c` same-run) |
| `v23a_9xb128_cu` | Row-packed **`9 × global_load_b128`** `[512B all_scales][8×512B qs]` (`4608 B/row`, zero `b32`, `-25%` VMEM ops) | `0.1574` | `239.9` | `98.0% / 93.7%` | `1.9e-06` | Accepted (`+1.5 GB/s` over `v22d`) |
| `v24a_9xb128` | `v23a` + bank-conflict-free VOPD (`v_dual_fmac_f32` + `v_dual_add_f32` + `v_dual_mov_b32`, `67` VGPRs) | `0.1563` | `241.6` | `98.7% / 94.4%` | `1.9e-06` | Accepted (`+1.7 GB/s`: cuts exposed Slot-3 compute tail) |
| `v28a_4w_cu8` | `v24a` + single 16-deep L2 `x` burst (`v[4:67]`), early monotonic `0..4096` 9-weight issue, zero-RAW-stall 4-accum `Q4_V27_WORD`, zero-`lgkm`-stall `V28_SLOT` (`vmcnt(7/6..1/0)`, `72` VGPRs) | `0.1557` | `242.5` | `99.1% / 94.7%` | `1.9e-06` | Accepted (`+0.9 GB/s` over `v24a`) |
| `v29c_16k_4wg` (`16w/CU`) | `16 KiB` half-LDS (`4 WGs/CU = 16 waves/CU`), `t=0` weight issue | `0.1614` | `233.9` | `95.6% / 91.4%` | `1.9e-06` | Rejected (`16w/CU` thrashes DRAM row buffers) |
| `v30g_8w_wgp8` (`8w/CU`) | `8w/WG` (1024 WGs, 8 `x` loads/wave, `t=0` weight issue), `WGP_MODE=1` + `64 KiB` LDS cap (`2 WGs/WGP = 8 waves/CU`) | `0.1554` | `242.9` | `99.3% / 94.9%` | `1.9e-06` | Accepted (`+0.4 GB/s`: 2× less L2 traffic, 2 overlapping WGs/WGP) |
| `v32b..e` (`R=2` rolling) | Zero-bubble rolling `R=2` on `V28_SLOT` (`4/6/8w/CU`) | `0.1583` | `238.4` | `97.4% / 93.1%` | `1.9e-06` | Rejected (`R=1` 2048-WG full 9-load burst wins by `+5.3 GB/s`) |
| `v34a/b` (`2w/3w/CU`) | `2w/WG` (4096 WGs, `64` thr, `WGP_MODE=1`, `2` & `3` waves/CU) | `0.1627` | `232.0` | `94.8% / 90.6%` | `1.9e-06` | Rejected (`2×` L2 `x` fill exposed below `4w/CU`) |
| **`v31b_4w_wgp4` (`4w/CU`)** | **`v28a` (`4w/WG`, 2048 WGs, `9×b128`, `glc dlc slc`, `Q4_V27_WORD`, `V28_SLOT`, cached `y` store) + `WGP_MODE=1` + `64 KiB` LDS occupancy cap → `2 WGs/WGP = 4 waves/CU` (`160` active waves across 40 CUs)** | **`0.1549`** | **`243.7`** | **`99.6% / 95.2%`** | **`1.9e-06`** | **Best (`med 243.2`, `1.95×` vs `v0`, `+11.5 GB/s` vs `v15`, `~34.8 tok/s @ 7 GB`)** |

### Raw LPDDR5X-8000 Read Ceiling & Occupancy Law (`500.0 MiB`, `gfx1151` ASM, `0/10` slow)

Capping occupancy via LDS reservation on contiguous per-WG `glc dlc slc` 8-deep rolling `vmcnt(7)` streams revealed a clean occupancy apex on Strix Halo's 256-bit LPDDR5X-8000 bus (`+8.7 GB/s` over the previous `236.0 GB/s` ceiling):

| Raw Read Kernel | Occupancy / Active Waves (40 CUs) | Policy / Mode | Best ms | Max GB/s | Med GB/s | % of 256 GB/s Pin BW |
|---|---|---|---:|---:|---:|---:|
| `bw_read_f32x4` | 320 WGs × 8w (strided) | cached, WGP | `2.39` | `219.6` | `212.6` | `85.8%` |
| `bw_read_f32x4_slc` | 320 WGs × 8w (strided) | `slc`, WGP | `2.41` | `217.4` | `211.5` | `84.9%` |
| `bw_read_cu_4w` | `32 waves/CU` (`1280` waves, 0 LDS) | `glc dlc slc`, CU | `2.26` | `231.7` | `231.4` | `90.5%` |
| `bw_read_cu_deep` | `16 waves/CU` (`640` waves, strided) | `slc`, CU | `2.22` | `235.9` | `235.7` | `92.1%` |
| `bw_read_cu_8wcu` | `8 waves/CU` (`320` waves, 32K LDS) | `glc dlc slc`, CU | `2.17` | `241.3` | `241.2` | `94.3%` |
| `bw_read_wgp_4wcu` | `4 waves/CU` (`160` waves, 64K LDS) | `glc dlc slc`, WGP | `2.16` | `243.0` | `242.8` | `94.9%` |
| **`bw_read_wgp_2wcu`** | **`2 waves/CU` (`80` waves, 64K LDS)** | **`glc dlc slc`, WGP** | **`2.14`** | **`244.7`** | **`244.5`** | **`95.6%` ← Apex** |
| `bw_read_wgp_1wcu` | `1 wave/CU` (`40` waves, 64K LDS) | `glc dlc slc`, WGP | `2.17` | `241.6` | `241.3` | `94.4%` |

Key architectural takeaways proven on `strix`:
1. **Occupancy throttling beats max occupancy on Strix Halo LPDDR5X:** Reducing concurrent DRAM streams from `32 → 16 → 8 → 4 → 2 waves/CU` monotonically reduces LPDDR5X bank/row-buffer conflicts, lifting raw read bandwidth from `231.7 → 244.7 GB/s` (`95.6%` of wire rate; remaining `4.4%` is DRAM refresh + precharge/activate) and Q4_0 GEMV from `237.6 → 243.7 GB/s` (`4 waves/CU`, `2 WGs/WGP` keeps 2 WGs overlapping `s_barrier` while holding only 40 concurrent row streams open).
2. **`9 × global_load_b128` row-packed layout (`[512B all_scales][8×512B qs]` = `4608 B/row`, exact `4.500 bpw`, zero `b32`) + `glc dlc slc`:** Eliminates all scalar/short `b32` scale loads (`-25%` VMEM ops) and bypasses L0/L1/L2 cleanly with 100% cache-line-aligned 512 B bursts, while keeping `x` reads and `y` writes normal cached in L2/MALL (making the tiny `32 KiB` `y` store `glc dlc slc` cost `-3.7 GB/s` due to DRAM write-turnaround).
3. **Compute tail matters at 240+ GB/s:** Zero-RAW-stall 4-accumulator VOPD (`Q4_V27_WORD`) + zero-`lgkm`-stall `V28_SLOT` (early per-block `vmcnt(7/6..1/0)`, fused `s_waitcnt`, LDS loads hidden behind block epilogues) + zero-LDS DPP wave32 reduction (`row_shr:4/8` + `v_readlane_b32 15/31`) added `+2.7 GB/s` above `v23a` (`239.9 → 243.7 GB/s`).

## Contents

* `kernels.s` — Hand-written **AMD RDNA 3.5 (`gfx1151`)** AMDGPU ISA assembly (Code Object v5, wave32, zero LDS):
  1. `bw_read_f32x4`: 4×-unrolled coalesced `global_load_b128` read ceiling probe (`10 MiB` in `--smoke`, `500 MiB` full).
  2. `gemv_q4_split` (`v0_baseline`): 1 row/wave Q4_0 split-scale GEMV (`4.5 bpw`, synchronous `vmcnt(0)`).
  3. `gemv_q4_split_v2` (`v2_swpipe3`): v0 + 3-slot (2-iterations-ahead) software pipelining + partial `vmcnt(2)`.
  4. `gemv_q4_split_v3` (`v3_lds_x`): v2 + 32 KiB XOR-swizzled LDS staging of `x` (`ds_load_b128` on `lgkmcnt`, weights-only VMEM with `vmcnt(4)`) + 8 waves / 256 threads per WG.
  5. `gemv_q4_split_v4` (`v4_2blk_lds`): v3 + 2 consecutive Q4 blocks/lane/iter (`2× b128` qs + `1× b32` packed scales, 52 VGPRs).
  6. `gemv_q4_split_v5` (`v5_vopd`): v4 + byte-lane `0x0f0f0f0f` / `v_cvt_f32_ubyte0..3` + VOPD `v_dual_fmac_f32`.
  7. `gemv_q4_split_v6` (`v6_contig2`): v4 with lane owning blocks `l` and `l+32`.
  8. `gemv_q4_split_v7` (`v7_r2_lds`): v4 + `R=2` sequential contiguous rows/wave reusing 32 KiB LDS `x` with bubble-free continuous 3-slot cross-row prefetch.
  9. `gemv_q4_split_v8a` (`v8a_slc`): `v7` (`R=2`) + `slc` streaming hint on qs/scales.
 10. `bw_read_f32x4_slc`: `slc` read-ceiling probe (bench reports both cached and `slc` ceilings and takes max).
 11. `gemv_q4_split_v9a` (`v9a_16w_r1`) & `gemv_q4_split_v9b` (`v9b_4w_r2`: 4 waves / 128 threads, `R=2`, WGP mode).
 12. `gemv_q4_split_v10a` & `gemv_q4_split_v10d` (`v10d_4w_r2_cu`: 4 waves / 128 threads, `R=2`, CU mode `WGP_MODE=0`, 2 WGs/CU = 8 waves/CU).
 13. `gemv_q4_split_v11a` (`v11a_8w_r2_cu`) & `v11b_4w_r1_cu`.
 14. `gemv_q4_split_v12a` (`v12a_pipe4`: 4-slot / 3-ahead, `vmcnt(9)`, 62 VGPRs) & `gemv_q4_split_v12b`.
 15. `bw_read_cu_deep` (CU mode + `slc` + 6-deep rolling `vmcnt(5)` read probe) & `gemv_q4_split_v13a`.
 16. `gemv_q4_split_v14` (persistent grid).
 17. `gemv_q4_split_v15` (`v15_repack`: single-stream `1152 B` `[1024 B qs][128 B scales]`, 4-slot / 3-ahead, 62 VGPRs).
 18. `gemv_q4_split_v16a` (`v16a_pipe3`: 3-slot / 2-ahead on `v15`, `vmcnt(6)`, 53 VGPRs) & `gemv_q4_split_v16b` (`v16b_pipe5`: 5-slot / 4-ahead on `v15`, `vmcnt(12)`, 71 VGPRs) — silicon-verified on `strix`: `v15_repack` (4-slot, 62 VGPRs) beat both (`232.4` vs `232.2` / `231.7` GB/s).
 19. `gemv_q4_split_v17a` (`v17a_pipe_lds`: 4-deep pipelined LDS `x` fill + pre-barrier 4-slot weight prologue overlap) & `gemv_q4_split_v17b` (`v17b_branchless`: `v17a` + branchless steady-state `vmcnt(9)` loop + separate 4-slot drain, 62 VGPRs, CU mode, `slc`). Silicon-verified on cold-MALL `[8192×8192] × 12`: `v17b` at `R=2` (1024 WGs) hits `232.7 GB/s` (`98.6%`), while **`v17b_r1_2048wg` (`R=1`, 2048 WGs)** hits **`237.7 GB/s` (`med 237.4 GB/s`, `100.7%` of `bw_read_cu_deep`, `92.9%` of 256 GB/s LPDDR5X-8000 pin BW)** because all 4 slots of a `K=8192` row are issued in flight before `s_barrier` (`s14=4`, `s15=0`) and drained straight-line across 2048 fine-grained WGs.
 20. `gemv_q4_split_v18` (`v18_contig`): persistent contiguous-row-slice kernel on the `1152 B` repacked layout (`80`/`160`/`320` WGs). Verified `1.9e-06` accuracy (`215.6–219.6 GB/s`), proving even contiguous persistent grids trail fine-grained 2048-WG hardware scheduling on `gfx1151`.
 21. `gemv_q4_split_v19..v34` + `bw_read_cu_8wcu` / `bw_read_wgp_4wcu` / `bw_read_wgp_2wcu` / `bw_read_wgp_1wcu`: Full `v19 → v34` hillclimb adding coalesced `9 × global_load_b128` row-packing (`[512B all_scales][8×512B qs]`), `glc dlc slc` bypass, zero-LDS DPP wave32 reduction, 16-deep L2 `x` burst with early monotonic weight issue, 4-accumulator zero-RAW-stall VOPD (`Q4_V27_WORD`), zero-`lgkm`-stall `V28_SLOT`, and LDS-capped WGP occupancy sweeping (`32 → 16 → 12 → 8 → 6 → 4 → 2 → 1 waves/CU`). Peaks at **`bw_read_wgp_2wcu` (`244.7 GB/s`, `95.6%` pin BW)** and **`gemv_q4_split_v31b` (`243.7 GB/s`, `med 243.2 GB/s`, `99.6%` raw ceiling / `95.2%` pin BW, `max_abs_err = 1.907e-06`)**.
* `kernels.hsaco` — Pre-assembled `elf64-amdgpu` GPU binary (`gfx1151`, built with `llvm-mc` + `ld.lld`).
* `bench.c` — Standalone C11 host runner (`dlopen`s `libamdhip64.so` at runtime; no ROCm headers needed to compile).
* `Makefile` — Local build / disassembly / CPU self-test targets.

---

## Safe `strix` Runbook

`strix` has `/dev/kfd` and `gcc` on the host, **no host `/opt/rocm` / `libamdhip64.so`**, and serves the live Qwen endpoint on port `8400` (`llama-swap` / `gufo`). Follow the steps below in order; **do not touch or restart the live service unless you decide to pause it**.

### 1. Copy, Verify, and Unpack on `strix`

```sh
mkdir -p /tmp/gfx1151-asm-bench && cd /tmp/gfx1151-asm-bench
sha256sum gfx1151-asm-bench.tar.gz   # compare against the reported sha256
tar -xzf gfx1151-asm-bench.tar.gz
```

### 2. Pre-Flight Check (Read-Only)

Confirm the GPU is idle (`gpu_busy_percent` ~ `0`) and has >2 GiB free RAM/GTT before dispatching custom ISA. If Qwen traffic is active on port `8400`, either wait for an idle window or pause the service yourself first (recommended for clean bandwidth numbers and zero blast radius).

```sh
# Check GPU busy % and GTT/VRAM usage (read-only)
cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null
free -h

# Check if any active requests are hitting port 8400 (read-only)
ss -tnp 'sport = :8400' 2>/dev/null || true
```

### 3. Locate an Existing Runtime Image Containing `libamdhip64.so`

Do **not** install host ROCm or modify the running `llama-swap`/`gufo` container. Run an **ephemeral, separate** container (`--rm`, no `--network host`, no port binds) using the already-local `gufo-runtime` image (or any local ROCm image that ships `libamdhip64.so`):

```sh
# Check which local container engine and ROCm/gufo images exist (read-only)
podman images 2>/dev/null || docker images 2>/dev/null

# Set your container CLI + image (replace if your local tag differs)
CTR=podman
IMG=ghcr.io/gufo-org/toolboxes/gufo-runtime:latest

# Verify libamdhip64.so is present inside that image without running GPU code
$CTR run --rm --entrypoint sh "$IMG" -c \
  'find /opt /usr -name "libamdhip64.so*" 2>/dev/null | head -n 5'
```

### 4. Build `bench` (Host `gcc`, Zero ROCm Headers) + CPU Self-Test

Build on `strix` (or inside `$IMG` if the container has an older glibc than the host—if `bench` reports a glibc version error inside `$IMG`, compile with `$CTR run --rm -v "$PWD:/work" -w /work --entrypoint gcc "$IMG" -O3 -std=c11 bench.c -o bench -ldl -lm` or link statically against nothing extra).

```sh
gcc -O3 -Wall -Wextra -std=c11 bench.c -o bench -ldl -lm
./bench --cpu-test
```

*(Note: if `libamdhip64.so` lives outside default library paths inside `$IMG`, pass `-e LD_LIBRARY_PATH=/opt/rocm/lib` or whatever directory step 3 printed.)*

### 5. First Run — Tiny Smoke Test (`--smoke`, ~11 MiB, Hard Timeout)

Always run `--smoke` first. It allocates only **10 MiB** (`bw_read_f32x4`) and **0.56 MiB** (`gemv_q4_split`, `[1024×1024]`, 1 pass), verifies exact numerical output against CPU FP32 reference, and exits in milliseconds. Wrap in a hard `timeout` (`SIGTERM` at 20s, `SIGKILL` 5s later).

```sh
timeout --kill-after=5s 20s \
  $CTR run --rm --device /dev/kfd --device /dev/dri \
    -v "$PWD:/work:ro" -w /work \
    --entrypoint /work/bench "$IMG" \
    --smoke /work/kernels.hsaco
```

Only proceed to step 6 if **both** `bw_read_f32x4` and `gemv_q4_split` print `Verification : PASS` cleanly with zero `dmesg` GPU faults (`dmesg -T | tail -n 20`).

### 6. Full Roofline Benchmark (500 MiB + 432 MiB Cold-MALL, Hard Timeout)

Re-check `gpu_busy_percent` is `0` (or pause port `8400` if you want uncontended peak bandwidth numbers):

```sh
timeout --kill-after=5s 60s \
  $CTR run --rm --device /dev/kfd --device /dev/dri \
    -v "$PWD:/work:ro" -w /work \
    --entrypoint /work/bench "$IMG" \
    /work/kernels.hsaco
```

### 7. Cleanup

```sh
rm -rf /tmp/gfx1151-asm-bench
```

---

## Interpreting the Output

* **Test 1 (`bw_read_f32x4`):** Hardware LPDDR5X read ceiling on `strix` (expected **~210–225 GB/s** on 256 GB/s LPDDR5X-8000 when uncontended).
* **Test 2 (`gemv_q4_split`):** Cold-MALL Q4_0 effective bandwidth, % of Test 1 ceiling, and implied non-MTP tok/s for a 7.0 GB-active Q4 MoE (`Qwen3.8-Flash-Next` class).
  * **≥85% of Test 1:** Single-box decode is near physics; next real ASM leverage is **WMMA prefill** or **persistent `TP=2` monokernels**.
  * **<75% of Test 1:** Clear headroom to optimize `kernels.s` (`v_dual_*`, 2-row `x` reuse, `s_delay_alu`).
