# halowire

Hand-written **AMD RDNA 3.5 (`gfx1151` / Strix Halo / Radeon 8060S)** AMDGPU ISA Q4_0 GEMV and LPDDR5X roofline microbenchmark — pushing single-token quantized matvec right onto the LPDDR5X wire (**237.7 GB/s**, **100.7%** of the measured **236.0 GB/s** `bw_read_cu_deep` probe, **92.9%** of theoretical 256 GB/s LPDDR5X-8000 pin bandwidth, `max_abs_err = 1.9e-06`).

## Measured Silicon Hillclimb (`gfx1151`, Radeon 8060S, 40 CUs, Cold MALL `[8192×8192] × 12 = 432 MiB`)

| Version | Key Change | Min ms / matvec | GB/s | % of 236 GB/s | Max abs err | Result |
|---|---|---:|---:|---:|---:|---|
| `v0_baseline` | 1 row/wave, 4w/WG, `vmcnt(0)` | `0.3020` | `124.9` | `52.9%` | `1.9e-06` | Baseline (`~17.8 tok/s @ 7 GB`) |
| `v2_swpipe3` | 3-slot (2-ahead) software pipeline, `vmcnt(2)` | `0.2810` | `134.5` | `57.0%` | `1.9e-06` | Accepted (`+7.7%`) |
| `v3_lds_x` | 32 KiB XOR-swizzled fp32 LDS `x` + 8w/WG (`ds_load_b128`) | `0.2290` | `165.0` | `69.9%` | `1.9e-06` | Accepted (`+22.7%`) |
| `v4_2blk_lds` | 2 consecutive Q4 blocks/lane (`2× b128` qs + `1× b32` scales) | `0.2087` | `180.9` | `76.7%` | `1.9e-06` | Accepted (`+9.6%`) |
| `v7_r2_lds` | `R=2` sequential contiguous rows/wave reusing LDS `x` | `0.2050` | `184.0` | `78.0%` | `1.9e-06` | Accepted (`+1.7%`) |
| `v8a_slc` | `slc` streaming cache policy on weight/scale loads | `0.1953` | `193.0` | `81.8%` | `1.9e-06` | Accepted (`+4.9%`) |
| `v9b_4w_r2` | 4 waves / 128 threads per WG (`R=2`, 1024 WGs) | `0.1862` | `202.6` | `85.8%` | `1.9e-06` | Accepted (`+5.0%`) |
| `v10d_4w_r2_cu` | CU mode (`WGP_MODE=0`, 2 WGs/CU, local 64 KiB LDS + L0) | `0.1805` | `209.0` | `88.6%` | `1.9e-06` | Accepted (`+3.2%`) |
| `v12a_pipe4` | 4-slot / 3-ahead prefetch (`vmcnt(9)`, 62 VGPRs) | `0.1740` | `216.7` | `91.8%` | `1.9e-06` | Accepted (`+3.7%`) |
| `v15_repack` | Single-stream `1152 B` groups (`[1024 B qs][128 B scales]`) | `0.1624` | `232.4` | `98.5%` | `1.9e-06` | Accepted (`1.86×` vs v0) |
| `v16a_pipe3` | 3-slot (`53` VGPRs, `vmcnt(6)`) on `v15_repack` | `0.1626` | `232.2` | `98.4%` | `1.9e-06` | Tied/slight reg (`-0.1 pp`) |
| `v16b_pipe5` | 5-slot (`71` VGPRs, `vmcnt(12)`) on `v15_repack` | `0.1629` | `231.7` | `98.2%` | `1.9e-06` | Rejected (`med 0.2441 ms` VMEM pressure) |
| `v17a_pipe_lds` | 4-deep pipelined LDS `x` fill + pre-barrier 4-slot weight prologue | `0.1624` | `232.4` | `98.5%` | `1.9e-06` | Tied cold MALL; `+3.9%` on warm `[512×8192]` |
| `v17b_branchless` (`R=2`, 1024 WGs) | `v17a` + branchless steady-state `vmcnt(9)` loop + separate 4-slot drain | `0.1622` | `232.7` | `98.6%` | `1.9e-06` | Accepted (`+14.7%` warm `[512×8192]`: `0.0160→0.0139 ms`) |
| `v17b_r4_512wg` (`R=4`, 512 WGs) | `v17b` with `R=4` rows/wave (fewer WGs, 4× LDS `x` reuse) | `0.1695` | `222.7` | `94.4%` | `1.9e-06` | Rejected (`-4.3%`: coarser WG tail imbalance) |
| `v18_contig` (`80/160/320` WGs) | Persistent contiguous row slices on repacked single-stream layout | `0.1719` | `219.6` | `93.1%` | `1.9e-06` | Rejected (`-5.6%`: static grid trails HW WG scheduling) |
| **`v17b_r1_2048wg` (`R=1`, 2048 WGs)** | **`v17b` with `R=1` (4 rows/WG): all 4 weight slots issued pre-barrier, 0 steady-state loop iters, straight-line 4-slot drain + fine-grained 2048-WG HW scheduling** | **`0.1588`** | **`237.7`** | **`100.7%`** | **`1.9e-06`** | **Best (`1.90×` vs v0; `1.023×` vs `v15_repack`; `92.9%` of 256 GB/s pin BW; `~34.0 tok/s @ 7 GB`)** |

Raw read ceiling probes (`500 MiB`, `gfx1151` ASM):
- `bw_read_f32x4` (WGP, cached): `~214 GB/s`
- `bw_read_f32x4_slc` (WGP, `slc`): `~220 GB/s`
- `bw_read_cu_deep` (CU mode, `slc`, 6-deep rolling `vmcnt(5)`): **`236 GB/s`** (`92.2%` of 256 GB/s LPDDR5X-8000)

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
