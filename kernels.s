// Hand-written AMD RDNA 3.5 (gfx1151 / Strix Halo) AMDGPU ISA microbenchmarks
// Code Object v5, Wave32, zero LDS usage.
//
// Kernels:
//   1. bw_read_f32x4    : Raw LPDDR5X read bandwidth ceiling (4x-unrolled b128)
//   2. gemv_q4_split    : v0 baseline (1 row/wave, synchronous vmcnt(0))
//   3. gemv_q4_split_v2 : v2 software-pipelined (1 row/wave, 3-slot prefetch)
//   4. gemv_q4_split_v3 : v3 LDS-staged x + 8 waves/WG + weights-only VMEM
//   5. gemv_q4_split_v4 : v4 = v3 + 2 consecutive Q4 blocks/lane/iter (52 VGPRs)
//   6. gemv_q4_split_v5 : v5 = v4 + byte-lane ubyte0..3 + VOPD (57 VGPRs)
//   7. gemv_q4_split_v6  : v6 = v4 with lane owning blocks l and l+32 (54 VGPRs)
//   8. gemv_q4_split_v7  : v7 = v4 + R sequential rows/wave + cross-row prefetch
//   9. gemv_q4_split_v8a : v7 (R=2) + `slc` streaming hint on qs/scales loads
//  10. gemv_q4_split_v8b : v7 (R=2) + `glc slc dlc` full bypass on qs/scales loads
//  11. bw_read_f32x4_slc : Raw LPDDR5X read ceiling probe with `slc`
//  12. gemv_q4_split_v9a : v8a + 16 waves/512 threads/WG, R=1 (16 rows/WG, 2 WGs/CU = 32 waves/CU)
//  13. gemv_q4_split_v9b : v8a +  4 waves/128 threads/WG, R=2 ( 8 rows/WG, 2 WGs/CU =  8 waves/CU)
//
// Build:
//   llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj kernels.s -o kernels.o
//   ld.lld -shared kernels.o -o kernels.hsaco

	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx1151"
	.amdhsa_code_object_version 5

// ============================================================================
// Kernel 1: bw_read_f32x4
// ============================================================================
	.text
	.protected bw_read_f32x4
	.globl     bw_read_f32x4
	.p2align   8
	.type      bw_read_f32x4,@function
bw_read_f32x4:
	s_load_b128        s[4:7], s[0:1], 0x0
	s_load_b64         s[8:9], s[0:1], 0x10

	v_lshl_add_u32     v1, s2, 8, v0

	v_mov_b32_e32      v4, 0
	v_mov_b32_e32      v5, 0
	v_mov_b32_e32      v6, 0
	v_mov_b32_e32      v7, 0

	v_mov_b32_e32      v2, v1
	v_mov_b32_e32      v3, 0
	v_lshlrev_b64      v[2:3], 4, v[2:3]

	s_waitcnt          lgkmcnt(0)

	v_add_co_u32       v2, vcc_lo, s4, v2
	v_add_co_ci_u32_e64 v3, null, s5, v3, vcc_lo

	s_cmp_eq_u32       s8, 0
	s_cbranch_scc1     .Lbw_epilogue

.Lbw_loop:
	global_load_b128   v[8:11],  v[2:3], off
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[12:15], v[2:3], off
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[16:19], v[2:3], off
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[20:23], v[2:3], off
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	s_waitcnt          vmcnt(2)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15

	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23

	s_sub_u32          s8, s8, 1
	s_cmp_gt_u32       s8, 0
	s_cbranch_scc1     .Lbw_loop

.Lbw_epilogue:
	v_add_f32_e32      v4, v4, v5
	v_add_f32_e32      v6, v6, v7
	v_add_f32_e32      v4, v4, v6

	v_lshlrev_b32_e32  v1, 2, v1
	global_store_b32   v1, v4, s[6:7]
	s_endpgm
.Lbw_end:
	.size bw_read_f32x4, .Lbw_end - bw_read_f32x4

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel bw_read_f32x4
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 24
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 24
		.amdhsa_next_free_sgpr 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel


// ============================================================================
// Shared nibble-unpack macro (used identically in v0 and v2 for clean A/B)
// ============================================================================
.macro Q4_ACCUM_WORD_REGS dot, sumx, tmp, qreg, x0, x1, x2, x3, x4, x5, x6, x7
	v_and_b32_e32      \tmp, 15, \qreg
	v_lshrrev_b32_e32  \qreg, 4, \qreg
	v_cvt_f32_u32_e32  \tmp, \tmp
	v_add_f32_e32      \sumx, \sumx, \x0
	v_fma_f32          \dot, \tmp, \x0, \dot

	v_and_b32_e32      \tmp, 15, \qreg
	v_lshrrev_b32_e32  \qreg, 4, \qreg
	v_cvt_f32_u32_e32  \tmp, \tmp
	v_add_f32_e32      \sumx, \sumx, \x1
	v_fma_f32          \dot, \tmp, \x1, \dot

	v_and_b32_e32      \tmp, 15, \qreg
	v_lshrrev_b32_e32  \qreg, 4, \qreg
	v_cvt_f32_u32_e32  \tmp, \tmp
	v_add_f32_e32      \sumx, \sumx, \x2
	v_fma_f32          \dot, \tmp, \x2, \dot

	v_and_b32_e32      \tmp, 15, \qreg
	v_lshrrev_b32_e32  \qreg, 4, \qreg
	v_cvt_f32_u32_e32  \tmp, \tmp
	v_add_f32_e32      \sumx, \sumx, \x3
	v_fma_f32          \dot, \tmp, \x3, \dot

	v_and_b32_e32      \tmp, 15, \qreg
	v_lshrrev_b32_e32  \qreg, 4, \qreg
	v_cvt_f32_u32_e32  \tmp, \tmp
	v_add_f32_e32      \sumx, \sumx, \x4
	v_fma_f32          \dot, \tmp, \x4, \dot

	v_and_b32_e32      \tmp, 15, \qreg
	v_lshrrev_b32_e32  \qreg, 4, \qreg
	v_cvt_f32_u32_e32  \tmp, \tmp
	v_add_f32_e32      \sumx, \sumx, \x5
	v_fma_f32          \dot, \tmp, \x5, \dot

	v_and_b32_e32      \tmp, 15, \qreg
	v_lshrrev_b32_e32  \qreg, 4, \qreg
	v_cvt_f32_u32_e32  \tmp, \tmp
	v_add_f32_e32      \sumx, \sumx, \x6
	v_fma_f32          \dot, \tmp, \x6, \dot

	v_cvt_f32_u32_e32  \tmp, \qreg
	v_add_f32_e32      \sumx, \sumx, \x7
	v_fma_f32          \dot, \tmp, \x7, \dot
.endm


// ============================================================================
// Kernel 2: gemv_q4_split (v0 baseline, 1 row/wave, Grid=(M/4), Block=128)
// ============================================================================
	.text
	.protected gemv_q4_split
	.globl     gemv_q4_split
	.p2align   8
	.type      gemv_q4_split,@function
gemv_q4_split:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_and_b32_e32      v1, 31, v0
	v_lshrrev_b32_e32  v2, 5, v0
	v_lshl_add_u32     v2, s2, 2, v2
	v_readfirstlane_b32 s3, v2

	v_lshlrev_b32_e32  v3, 4, v1
	v_lshlrev_b32_e32  v2, 1, v1
	v_lshlrev_b32_e32  v9, 7, v1

	v_mov_b32_e32      v20, 0
	s_mov_b32          s16, 0xc1000000

	s_waitcnt          lgkmcnt(0)

	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	s_lshr_b32         s14, s12, 10
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lgemv_reduce

.Lgemv_loop:
	global_load_b128   v[4:7],   v3, s[4:5]
	global_load_u16    v8,       v2, s[6:7]
	global_load_b128   v[10:13], v9, s[8:9]
	global_load_b128   v[14:17], v9, s[8:9] offset:16

	v_mov_b32_e32      v18, 0
	v_mov_b32_e32      v19, 0

	s_waitcnt          vmcnt(0)

	global_load_b128   v[22:25], v9, s[8:9] offset:32
	global_load_b128   v[26:29], v9, s[8:9] offset:48
	Q4_ACCUM_WORD_REGS v18, v19, v21, v4, v10, v11, v12, v13, v14, v15, v16, v17

	s_waitcnt          vmcnt(0)

	global_load_b128   v[10:13], v9, s[8:9] offset:64
	global_load_b128   v[14:17], v9, s[8:9] offset:80
	Q4_ACCUM_WORD_REGS v18, v19, v21, v5, v22, v23, v24, v25, v26, v27, v28, v29

	s_waitcnt          vmcnt(0)

	global_load_b128   v[22:25], v9, s[8:9] offset:96
	global_load_b128   v[26:29], v9, s[8:9] offset:112
	Q4_ACCUM_WORD_REGS v18, v19, v21, v6, v10, v11, v12, v13, v14, v15, v16, v17

	s_waitcnt          vmcnt(0)

	Q4_ACCUM_WORD_REGS v18, v19, v21, v7, v22, v23, v24, v25, v26, v27, v28, v29

	v_cvt_f32_f16_e32  v8, v8.l
	v_fma_f32          v18, s16, v19, v18
	v_fma_f32          v20, v8, v18, v20

	v_add_nc_u32_e32   v3, 512,  v3
	v_add_nc_u32_e32   v2, 64,   v2
	v_add_nc_u32_e32   v9, 4096, v9

	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lgemv_loop

.Lgemv_reduce:
	ds_swizzle_b32     v21, v20 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v20, v20, v21

	ds_swizzle_b32     v21, v20 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v20, v20, v21

	ds_swizzle_b32     v21, v20 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v20, v20, v21

	ds_swizzle_b32     v21, v20 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v20, v20, v21

	ds_swizzle_b32     v21, v20 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v20, v20, v21

	v_cmpx_eq_u32_e32  0, v1
	s_cbranch_execz    .Lgemv_done
	s_lshl_b32         s3, s3, 2
	v_mov_b32_e32      v21, s3
	global_store_b32   v21, v20, s[10:11]

.Lgemv_done:
	s_endpgm
.Lgemv_end:
	.size gemv_q4_split, .Lgemv_end - gemv_q4_split

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 40
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 30
		.amdhsa_next_free_sgpr 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel


// ============================================================================
// Kernel 3: gemv_q4_split_v2
//
// ONE change vs v0: 3-slot (2-iterations-ahead) software pipelining of
// weight + scale loads with partial s_waitcnt vmcnt(2).
//   - Same 1 row/wave mapping, same Grid=(M/4), Block=128, same nibble math.
//   - 39 VGPRs (same 48-VGPR occupancy bucket as v0's 30 VGPRs).
//   - Prologue issues S0, S1, x0_w0, x0_w1, S2 (3 weight streams / 1.5 KiB
//     per wave in flight); each steady-state iteration overlaps future weight
//     fetches and next-iter x_w0/w1 loads behind partial s_waitcnt vmcnt(2).
//   - Safe fallback loop for K < 3072 (num_iters < 3).
//
// Register map:
//   v0      : lane_id (0..31)
//   v1      : qs_off  (advances +512 per prefetch)
//   v2      : sc_off  (advances +64  per prefetch)
//   v3      : x_off   (advances +4096 per compute iter)
//   v[4:7],   v8  : Slot 0 (qs0[4], sc0)
//   v[9:12],  v13 : Slot 1 (qs1[4], sc1)
//   v[34:37], v38 : Slot 2 (qs2[4], sc2)
//   v[14:21]      : x_bufA (8 floats = w0 / w2)
//   v[22:29]      : x_bufB (8 floats = w1 / w3)
//   v30           : acc (row sum)
//   v31, v32, v33 : dot_q, sum_x, tmp
//
//   s[4:5]   = qs_row_ptr
//   s[6:7]   = sc_row_ptr
//   s[8:9]   = x_ptr
//   s[10:11] = y_ptr
//   s14      = compute_rem  (starts num_iters)
//   s15      = prefetch_rem (starts num_iters - 3)
//   s16      = -8.0f (0xc1000000)
//   s17      = has_trailing_weight_prefetch (1 -> vmcnt(2), 0 -> vmcnt(0))
// ============================================================================

.macro V2_SLOT q0, q1, q2, q3, sc, q_lo, q_hi
	// Wait for current slot's qs+sc and x_w0+x_w1; leave trailing S_future(2) in flight if s17==1
	s_cmp_eq_u32       s17, 0
	s_cbranch_scc1     .Lv2_w0_\@
	s_waitcnt          vmcnt(2)
	s_branch           .Lv2_wd_\@
.Lv2_w0_\@:
	s_waitcnt          vmcnt(0)
.Lv2_wd_\@:
	v_mov_b32_e32      v31, 0               // dot_q = 0
	v_mov_b32_e32      v32, 0               // sum_x = 0

	// Word 0 (x_bufA) -> free x_bufA -> issue x_w2 into x_bufA
	Q4_ACCUM_WORD_REGS v31, v32, v33, \q0, v14, v15, v16, v17, v18, v19, v20, v21
	global_load_b128   v[14:17], v3, s[8:9] offset:64
	global_load_b128   v[18:21], v3, s[8:9] offset:80

	// Word 1 (x_bufB) -> wait for trailing S_future + x_w2 -> free x_bufB -> issue x_w3 into x_bufB
	Q4_ACCUM_WORD_REGS v31, v32, v33, \q1, v22, v23, v24, v25, v26, v27, v28, v29
	s_waitcnt          vmcnt(0)
	global_load_b128   v[22:25], v3, s[8:9] offset:96
	global_load_b128   v[26:29], v3, s[8:9] offset:112

	// Word 2 (x_bufA)
	Q4_ACCUM_WORD_REGS v31, v32, v33, \q2, v14, v15, v16, v17, v18, v19, v20, v21

	// Advance x_off for next iteration; overlap next iter's x_w0 behind vmcnt(2) if more iters remain
	v_add_nc_u32_e32   v3, 4096, v3
	s_cmp_gt_u32       s14, 1
	s_cbranch_scc0     .Lv2_last_w3_\@
	global_load_b128   v[14:17], v3, s[8:9]
	global_load_b128   v[18:21], v3, s[8:9] offset:16
	s_waitcnt          vmcnt(2)
	s_branch           .Lv2_do_w3_\@
.Lv2_last_w3_\@:
	s_waitcnt          vmcnt(0)
.Lv2_do_w3_\@:
	// Word 3 (x_bufB) + block scale & zero-point
	Q4_ACCUM_WORD_REGS v31, v32, v33, \q3, v22, v23, v24, v25, v26, v27, v28, v29
	v_cvt_f32_f16_e32  \sc, \sc\().l
	v_fma_f32          v31, s16, v32, v31
	v_fma_f32          v30, \sc, v31, v30

	// Decrement compute_rem; if done, jump straight to wave32 reduction
	s_sub_u32          s14, s14, 1
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv2_reduce

	// Issue next iter's x_w1 into now-free x_bufB
	global_load_b128   v[22:25], v3, s[8:9] offset:32
	global_load_b128   v[26:29], v3, s[8:9] offset:48

	// Refill this now-free slot with S_{t+3} (2 iters ahead of next iter) if prefetch_rem > 0
	s_mov_b32          s17, 0
	s_cmp_gt_u32       s15, 0
	s_cbranch_scc0     .Lv2_nopf_\@
	global_load_b128   v[\q_lo:\q_hi], v1, s[4:5]
	global_load_u16    \sc,            v2, s[6:7]
	v_add_nc_u32_e32   v1, 512, v1
	v_add_nc_u32_e32   v2, 64,  v2
	s_sub_u32          s15, s15, 1
	s_mov_b32          s17, 1
.Lv2_nopf_\@:
.endm

	.text
	.protected gemv_q4_split_v2
	.globl     gemv_q4_split_v2
	.p2align   8
	.type      gemv_q4_split_v2,@function
gemv_q4_split_v2:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_and_b32_e32      v0, 31, v0           // v0 = lane_id
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1              // s3 = row

	v_lshlrev_b32_e32  v1, 4, v0            // qs_off = lane * 16
	v_lshlrev_b32_e32  v2, 1, v0            // sc_off = lane * 2
	v_lshlrev_b32_e32  v3, 7, v0            // x_off  = lane * 128

	v_mov_b32_e32      v30, 0               // acc = 0
	s_mov_b32          s16, 0xc1000000      // -8.0f

	s_waitcnt          lgkmcnt(0)

	// Advance s[4:5] = qs + row * (K/2)
	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	// Advance s[6:7] = scales + row * (K/16)
	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	// num_iters = K >> 10 -> s14
	s_lshr_b32         s14, s12, 10
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv2_reduce

	// Short-K fallback (num_iters < 3): simple non-pipelined loop
	s_cmp_lt_u32       s14, 3
	s_cbranch_scc1     .Lv2_short_loop

	// ---- Pipelined prologue (num_iters >= 3) ----
	// Issue S0 (iter 0), S1 (iter 1), x0_w0, x0_w1, S2 (iter 2)
	global_load_b128   v[4:7],   v1, s[4:5]
	global_load_u16    v8,       v2, s[6:7]
	v_add_nc_u32_e32   v1, 512, v1
	v_add_nc_u32_e32   v2, 64,  v2

	global_load_b128   v[9:12],  v1, s[4:5]
	global_load_u16    v13,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 512, v1
	v_add_nc_u32_e32   v2, 64,  v2

	global_load_b128   v[14:17], v3, s[8:9]
	global_load_b128   v[18:21], v3, s[8:9] offset:16
	global_load_b128   v[22:25], v3, s[8:9] offset:32
	global_load_b128   v[26:29], v3, s[8:9] offset:48

	global_load_b128   v[34:37], v1, s[4:5]
	global_load_u16    v38,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 512, v1
	v_add_nc_u32_e32   v2, 64,  v2

	s_sub_u32          s15, s14, 3          // prefetch_rem = num_iters - 3
	s_mov_b32          s17, 1               // S2(2) is trailing behind x0_w1

.Lv2_loop:
	V2_SLOT v4,  v5,  v6,  v7,  v8,  4,  7
	V2_SLOT v9,  v10, v11, v12, v13, 9,  12
	V2_SLOT v34, v35, v36, v37, v38, 34, 37
	s_branch           .Lv2_loop

.Lv2_short_loop:
	global_load_b128   v[4:7],   v1, s[4:5]
	global_load_u16    v8,       v2, s[6:7]
	global_load_b128   v[14:17], v3, s[8:9]
	global_load_b128   v[18:21], v3, s[8:9] offset:16
	v_mov_b32_e32      v31, 0
	v_mov_b32_e32      v32, 0
	s_waitcnt          vmcnt(0)

	global_load_b128   v[22:25], v3, s[8:9] offset:32
	global_load_b128   v[26:29], v3, s[8:9] offset:48
	Q4_ACCUM_WORD_REGS v31, v32, v33, v4, v14, v15, v16, v17, v18, v19, v20, v21
	s_waitcnt          vmcnt(0)

	global_load_b128   v[14:17], v3, s[8:9] offset:64
	global_load_b128   v[18:21], v3, s[8:9] offset:80
	Q4_ACCUM_WORD_REGS v31, v32, v33, v5, v22, v23, v24, v25, v26, v27, v28, v29
	s_waitcnt          vmcnt(0)

	global_load_b128   v[22:25], v3, s[8:9] offset:96
	global_load_b128   v[26:29], v3, s[8:9] offset:112
	Q4_ACCUM_WORD_REGS v31, v32, v33, v6, v14, v15, v16, v17, v18, v19, v20, v21
	s_waitcnt          vmcnt(0)

	Q4_ACCUM_WORD_REGS v31, v32, v33, v7, v22, v23, v24, v25, v26, v27, v28, v29
	v_cvt_f32_f16_e32  v8, v8.l
	v_fma_f32          v31, s16, v32, v31
	v_fma_f32          v30, v8, v31, v30

	v_add_nc_u32_e32   v1, 512,  v1
	v_add_nc_u32_e32   v2, 64,   v2
	v_add_nc_u32_e32   v3, 4096, v3

	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv2_short_loop

.Lv2_reduce:
	ds_swizzle_b32     v33, v30 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v30, v30, v33

	ds_swizzle_b32     v33, v30 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v30, v30, v33

	ds_swizzle_b32     v33, v30 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v30, v30, v33

	ds_swizzle_b32     v33, v30 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v30, v30, v33

	ds_swizzle_b32     v33, v30 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v30, v30, v33

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv2_done
	s_lshl_b32         s3, s3, 2
	v_mov_b32_e32      v33, s3
	global_store_b32   v33, v30, s[10:11]

.Lv2_done:
	s_endpgm
.Lv2_end:
	.size gemv_q4_split_v2, .Lv2_end - gemv_q4_split_v2

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v2
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 40
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 39
		.amdhsa_next_free_sgpr 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel


// ============================================================================
// Kernel 4: gemv_q4_split_v3
//
// ONE change on top of v2: stage x[0..K-1] into 32 KiB LDS once per workgroup
// (K <= 8192) with bank-conflict-free XOR swizzle + s_barrier, read x via
// ds_load_b128 (lgkmcnt) so loop VMEM (vmcnt) is 100% weights+scales only,
// and bump WG size to 8 waves / 256 threads (8 rows/WG) to amortize LDS fill.
//
// Occupancy on gfx1151 (64 KiB LDS/CU, 128 KiB LDS/WGP):
//   - 32 KiB LDS/WG -> 2 WGs/CU (4 WGs/WGP) = 16 waves/CU (8 waves/SIMD32)
//   - 39 VGPRs (48-VGPR bucket), 20 SGPRs -> zero VGPR/SGPR occupancy limit
//
// Because x reads use lgkmcnt (independent of vmcnt), 2 full future weight+scale
// iterations (4 VMEM loads) stay continuously in flight via s_waitcnt vmcnt(4)
// across steady-state iterations without ever being drained by x loads.
//
// LDS swizzle (eliminates 32-way bank conflict on 128B per-lane stride):
//   byte_addr = iter*4096 + lane*128 + j*16   (j in 0..7)
//   lds_addr  = byte_addr ^ (((byte_addr >> 7) & 7) << 4)
//   Since v3 = (lane*128) | ((lane & 7) << 4), v3 ^ (j*16) gives exact lds_addr!
//
// Grid:  (M / 8, 1, 1)   [M multiple of 8, K multiple of 1024, K <= 8192]
// Block: (256, 1, 1)     [8 wave32s/WG -> 8 rows/WG]
// ============================================================================

.macro V3_LOAD_X_PAIR dstA_lo, dstA_hi, dstB_lo, dstB_hi, j0_off, j1_off
.if \j0_off == 0
	ds_load_b128       v[\dstA_lo:\dstA_hi], v3
.else
	v_xor_b32_e32      v33, \j0_off, v3
	ds_load_b128       v[\dstA_lo:\dstA_hi], v33
.endif
	v_xor_b32_e32      v33, \j1_off, v3
	ds_load_b128       v[\dstB_lo:\dstB_hi], v33
.endm

.macro V3_SLOT q0, q1, q2, q3, sc, q_lo, q_hi
	// Wait ONLY for current slot's VMEM; keep s17 future weight+scale slots in flight
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv3_vw4_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv3_vw2_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv3_vwd_\@
.Lv3_vw4_\@:
	s_waitcnt          vmcnt(4)
	s_branch           .Lv3_vwd_\@
.Lv3_vw2_\@:
	s_waitcnt          vmcnt(2)
.Lv3_vwd_\@:
	// Wait for x_w0 and x_w1 from LDS (lgkmcnt never drains vmcnt!)
	s_waitcnt          lgkmcnt(0)

	v_mov_b32_e32      v31, 0               // dot_q = 0
	v_mov_b32_e32      v32, 0               // sum_x = 0

	// Word 0 (x_bufA) -> free x_bufA -> issue x_w2 from LDS into x_bufA
	Q4_ACCUM_WORD_REGS v31, v32, v33, \q0, v14, v15, v16, v17, v18, v19, v20, v21
	V3_LOAD_X_PAIR     14, 17, 18, 21, 64, 80

	// Word 1 (x_bufB) -> wait LDS for x_w2 -> free x_bufB -> issue x_w3 from LDS
	Q4_ACCUM_WORD_REGS v31, v32, v33, \q1, v22, v23, v24, v25, v26, v27, v28, v29
	s_waitcnt          lgkmcnt(0)
	V3_LOAD_X_PAIR     22, 25, 26, 29, 96, 112

	// Word 2 (x_bufA)
	Q4_ACCUM_WORD_REGS v31, v32, v33, \q2, v14, v15, v16, v17, v18, v19, v20, v21

	// Advance LDS x_off (+4096 preserves swizzle bits [6:4]); prefetch next x_w0 if s14 > 1
	v_add_nc_u32_e32   v3, 4096, v3
	s_cmp_gt_u32       s14, 1
	s_cbranch_scc0     .Lv3_last_w3_\@
	V3_LOAD_X_PAIR     14, 17, 18, 21, 0, 16
	s_waitcnt          lgkmcnt(2)
	s_branch           .Lv3_do_w3_\@
.Lv3_last_w3_\@:
	s_waitcnt          lgkmcnt(0)
.Lv3_do_w3_\@:
	// Word 3 (x_bufB) + block scale & zero-point
	Q4_ACCUM_WORD_REGS v31, v32, v33, \q3, v22, v23, v24, v25, v26, v27, v28, v29
	v_cvt_f32_f16_e32  \sc, \sc\().l
	v_fma_f32          v31, s16, v32, v31
	v_fma_f32          v30, \sc, v31, v30

	// Decrement compute_rem; if done, branch to wave32 reduction
	s_sub_u32          s14, s14, 1
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv3_reduce

	// Issue next iter's x_w1 from LDS into now-free x_bufB
	V3_LOAD_X_PAIR     22, 25, 26, 29, 32, 48

	// Refill now-free weight slot with S_{t+3} (2 iters ahead) if s15 > 0, else decrement s17
	s_cmp_gt_u32       s15, 0
	s_cbranch_scc0     .Lv3_drain_\@
	global_load_b128   v[\q_lo:\q_hi], v1, s[4:5]
	global_load_u16    \sc,            v2, s[6:7]
	v_add_nc_u32_e32   v1, 512, v1
	v_add_nc_u32_e32   v2, 64,  v2
	s_sub_u32          s15, s15, 1
	s_branch           .Lv3_pf_done_\@
.Lv3_drain_\@:
	s_sub_u32          s17, s17, 1
.Lv3_pf_done_\@:
.endm

	.text
	.protected gemv_q4_split_v3
	.globl     gemv_q4_split_v3
	.p2align   8
	.type      gemv_q4_split_v3,@function
gemv_q4_split_v3:
	// Load kernargs: s[4:5]=qs, s[6:7]=scales, s[8:9]=x, s[10:11]=y, s12=K, s13=M
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	// Compute wave_id = v0 >> 5 (0..7), row = wg_id * 8 + wave_id -> s3
	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 3, v1
	v_readfirstlane_b32 s3, v1

	// ---- Stage x[0..K-1] into 32 KiB LDS (256 threads, coalesced b128, XOR-swizzled) ----
	// global_off = tid * 16 -> v1; swizzle_mask = ((tid >> 3) & 7) << 4 -> v2
	v_lshlrev_b32_e32  v1, 4, v0
	v_lshrrev_b32_e32  v2, 3, v0
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2           // lds_off = global_off ^ swizzle_mask

	s_waitcnt          lgkmcnt(0)

	s_lshr_b32         s14, s12, 10         // fill_iters = K / 1024
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv3_done

.Lv3_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 4096, v1
	v_add_nc_u32_e32   v2, 4096, v2
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv3_lds_fill

	// Overlap row-pointer math before waiting on LDS store + barrier
	v_and_b32_e32      v0, 31, v0           // v0 = lane_id (0..31)
	v_lshlrev_b32_e32  v1, 4, v0            // qs_off = lane * 16
	v_lshlrev_b32_e32  v2, 1, v0            // sc_off = lane * 2
	// Swizzled LDS x_off = (lane * 128) | ((lane & 7) << 4) -> v3
	v_lshlrev_b32_e32  v3, 7, v0
	v_and_b32_e32      v33, 7, v0
	v_lshlrev_b32_e32  v33, 4, v33
	v_or_b32_e32       v3, v3, v33

	v_mov_b32_e32      v30, 0               // acc = 0
	s_mov_b32          s16, 0xc1000000      // -8.0f

	// Advance s[4:5] = qs + row * (K/2)
	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	// Advance s[6:7] = scales + row * (K/16)
	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	// Ensure all 8 waves finish staging x into LDS
	s_waitcnt          lgkmcnt(0)
	s_barrier

	// num_iters = K >> 10 -> s14
	s_lshr_b32         s14, s12, 10
	s_cmp_lt_u32       s14, 3
	s_cbranch_scc1     .Lv3_short_loop

	// ---- Pipelined prologue (num_iters >= 3): 3 weight slots + x0_w0/w1 from LDS ----
	global_load_b128   v[4:7],   v1, s[4:5]
	global_load_u16    v8,       v2, s[6:7]
	v_add_nc_u32_e32   v1, 512, v1
	v_add_nc_u32_e32   v2, 64,  v2

	global_load_b128   v[9:12],  v1, s[4:5]
	global_load_u16    v13,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 512, v1
	v_add_nc_u32_e32   v2, 64,  v2

	global_load_b128   v[34:37], v1, s[4:5]
	global_load_u16    v38,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 512, v1
	v_add_nc_u32_e32   v2, 64,  v2

	V3_LOAD_X_PAIR     14, 17, 18, 21, 0, 16
	V3_LOAD_X_PAIR     22, 25, 26, 29, 32, 48

	s_sub_u32          s15, s14, 3          // prefetch_rem = num_iters - 3
	s_mov_b32          s17, 2               // 2 future slots (4 VMEM loads) behind S0

.Lv3_loop:
	V3_SLOT v4,  v5,  v6,  v7,  v8,  4,  7
	V3_SLOT v9,  v10, v11, v12, v13, 9,  12
	V3_SLOT v34, v35, v36, v37, v38, 34, 37
	s_branch           .Lv3_loop

.Lv3_short_loop:
	global_load_b128   v[4:7], v1, s[4:5]
	global_load_u16    v8,     v2, s[6:7]
	V3_LOAD_X_PAIR     14, 17, 18, 21, 0, 16
	v_mov_b32_e32      v31, 0
	v_mov_b32_e32      v32, 0
	s_waitcnt          vmcnt(0) lgkmcnt(0)

	V3_LOAD_X_PAIR     22, 25, 26, 29, 32, 48
	Q4_ACCUM_WORD_REGS v31, v32, v33, v4, v14, v15, v16, v17, v18, v19, v20, v21
	s_waitcnt          lgkmcnt(0)

	V3_LOAD_X_PAIR     14, 17, 18, 21, 64, 80
	Q4_ACCUM_WORD_REGS v31, v32, v33, v5, v22, v23, v24, v25, v26, v27, v28, v29
	s_waitcnt          lgkmcnt(0)

	V3_LOAD_X_PAIR     22, 25, 26, 29, 96, 112
	Q4_ACCUM_WORD_REGS v31, v32, v33, v6, v14, v15, v16, v17, v18, v19, v20, v21
	s_waitcnt          lgkmcnt(0)

	Q4_ACCUM_WORD_REGS v31, v32, v33, v7, v22, v23, v24, v25, v26, v27, v28, v29
	v_cvt_f32_f16_e32  v8, v8.l
	v_fma_f32          v31, s16, v32, v31
	v_fma_f32          v30, v8, v31, v30

	v_add_nc_u32_e32   v1, 512,  v1
	v_add_nc_u32_e32   v2, 64,   v2
	v_add_nc_u32_e32   v3, 4096, v3

	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv3_short_loop

.Lv3_reduce:
	ds_swizzle_b32     v33, v30 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v30, v30, v33

	ds_swizzle_b32     v33, v30 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v30, v30, v33

	ds_swizzle_b32     v33, v30 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v30, v30, v33

	ds_swizzle_b32     v33, v30 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v30, v30, v33

	ds_swizzle_b32     v33, v30 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v30, v30, v33

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv3_done
	s_lshl_b32         s3, s3, 2
	v_mov_b32_e32      v33, s3
	global_store_b32   v33, v30, s[10:11]

.Lv3_done:
	s_endpgm
.Lv3_end:
	.size gemv_q4_split_v3, .Lv3_end - gemv_q4_split_v3

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v3
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 40
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 39
		.amdhsa_next_free_sgpr 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel


// ============================================================================
// Kernel 5: gemv_q4_split_v4
//
// ONE change on top of v3: each lane owns 2 consecutive Q4 blocks per iter:
//   - Two global_load_b128 of qs (32 B/lane -> 1 KiB/wave/iter)
//   - ONE coalesced global_load_b32 for both packed fp16 scales (.l and .h)
//   - Same 32 KiB LDS-staged x (bank-swizzled for 256B lane stride), 8 waves/WG,
//     3-slot (2-iter-ahead) software pipelining with partial vmcnt(6)/vmcnt(3).
//   - 52 VGPRs (72-VGPR bucket -> still >= 2 WGs/CU = 16 waves/CU limited by LDS).
//
// Register map:
//   v0..v3          : lane_id, qs_off (+1024), sc_off (+128), x_lds_off (+8192)
//   v[4:7],v[8:11],v12   : Slot 0 (qa, qb, sc_ab)
//   v[13:16],v[17:20],v21: Slot 1 (qa, qb, sc_ab)
//   v[22:25],v[26:29],v30: Slot 2 (qa, qb, sc_ab)
//   v[31:38]        : x_bufA (8 floats)
//   v[39:46]        : x_bufB (8 floats)
//   v47..v51        : acc, dot_q, sum_x, tmp, sc_f32
//
// Grid:  (M / 8, 1, 1)   [M multiple of 8, K multiple of 2048, K <= 8192]
// Block: (256, 1, 1)     [8 wave32s/WG -> 8 rows/WG]
// ============================================================================

.macro V4_LOAD_X_PAIR dstA_lo, dstA_hi, dstB_lo, dstB_hi, j0_off, j1_off
.if \j0_off == 0
	ds_load_b128       v[\dstA_lo:\dstA_hi], v3
.else
	v_xor_b32_e32      v50, \j0_off, v3
	ds_load_b128       v[\dstA_lo:\dstA_hi], v50
.endif
	v_xor_b32_e32      v50, \j1_off, v3
	ds_load_b128       v[\dstB_lo:\dstB_hi], v50
.endm

.macro V4_SLOT qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc, qa_lo, qa_hi, qb_lo, qb_hi
	// Wait ONLY for current slot's 3 VMEM loads; keep s17 future slots (6 or 3 loads) in flight
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv4_vw6_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv4_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv4_vwd_\@
.Lv4_vw6_\@:
	s_waitcnt          vmcnt(6)
	s_branch           .Lv4_vwd_\@
.Lv4_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv4_vwd_\@:
	s_waitcnt          lgkmcnt(0)

	// ---- Block 0 (2*l): qa0..qa3, scale = sc.l ----
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa0, v31, v32, v33, v34, v35, v36, v37, v38
	V4_LOAD_X_PAIR     31, 34, 35, 38, 64, 80

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa1, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V4_LOAD_X_PAIR     39, 42, 43, 46, 96, 112

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa2, v31, v32, v33, v34, v35, v36, v37, v38

	// Flip v3 from lds_b0 to lds_b1 (v3 ^= 0x90) and prefetch b1 w0 behind lgkmcnt(2)
	v_xor_b32_e32      v3, 0x90, v3
	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa3, v39, v40, v41, v42, v43, v44, v45, v46
	v_cvt_f32_f16_e32  v51, \sc\().l
	v_fma_f32          v48, s16, v49, v48
	v_fma_f32          v47, v51, v48, v47

	// Prefetch b1 w1 into now-free x_bufB and wait for b1 w0+w1
	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48
	s_waitcnt          lgkmcnt(0)

	// ---- Block 1 (2*l + 1): qb0..qb3, scale = sc.h ----
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb0, v31, v32, v33, v34, v35, v36, v37, v38
	V4_LOAD_X_PAIR     31, 34, 35, 38, 64, 80

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb1, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V4_LOAD_X_PAIR     39, 42, 43, 46, 96, 112

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb2, v31, v32, v33, v34, v35, v36, v37, v38

	// Flip v3 back to b0 and advance +8192 bytes (64 blocks) for next iteration
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	s_cmp_gt_u32       s14, 1
	s_cbranch_scc0     .Lv4_last_w3_\@
	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	s_waitcnt          lgkmcnt(2)
	s_branch           .Lv4_do_w3_\@
.Lv4_last_w3_\@:
	s_waitcnt          lgkmcnt(0)
.Lv4_do_w3_\@:
	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb3, v39, v40, v41, v42, v43, v44, v45, v46
	v_cvt_f32_f16_e32  v51, \sc\().h
	v_fma_f32          v48, s16, v49, v48
	v_fma_f32          v47, v51, v48, v47

	s_sub_u32          s14, s14, 1
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv4_reduce

	// Issue next iter's b0 w1 from LDS
	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48

	// Refill now-free slot with 2 consecutive blocks (3 VMEM loads) if s15 > 0, else drain
	s_cmp_gt_u32       s15, 0
	s_cbranch_scc0     .Lv4_drain_\@
	global_load_b128   v[\qa_lo:\qa_hi], v1, s[4:5]
	global_load_b128   v[\qb_lo:\qb_hi], v1, s[4:5] offset:16
	global_load_b32    \sc,              v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2
	s_sub_u32          s15, s15, 1
	s_branch           .Lv4_pf_done_\@
.Lv4_drain_\@:
	s_sub_u32          s17, s17, 1
.Lv4_pf_done_\@:
.endm

	.text
	.protected gemv_q4_split_v4
	.globl     gemv_q4_split_v4
	.p2align   8
	.type      gemv_q4_split_v4,@function
gemv_q4_split_v4:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	// wave_id = v0 >> 5 (0..7), row = wg_id * 8 + wave_id -> s3
	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 3, v1
	v_readfirstlane_b32 s3, v1

	// ---- Stage x[0..K-1] into 32 KiB LDS with 32-bank XOR swizzle ----
	// swizzle(addr) = addr ^ ((((addr >> 7) ^ (addr >> 10)) & 7) << 4)
	v_lshlrev_b32_e32  v1, 4, v0            // global_off = tid * 16

	s_waitcnt          lgkmcnt(0)

	s_lshr_b32         s14, s12, 10         // fill_iters = K / 1024
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv4_done

.Lv4_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v50, 10, v1
	v_xor_b32_e32      v2, v2, v50
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 4096, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv4_lds_fill

	// Per-lane offsets for 2 consecutive blocks per lane
	v_and_b32_e32      v0, 31, v0           // lane_id (0..31)
	v_lshlrev_b32_e32  v1, 5, v0            // qs_off = lane * 32
	v_lshlrev_b32_e32  v2, 2, v0            // sc_off = lane * 4
	// Swizzled LDS base for block 2*lane: base = lane*256; swiz = (((base>>7)^(base>>10))&7)<<4
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v50, 7, v3
	v_lshrrev_b32_e32  v51, 10, v3
	v_xor_b32_e32      v50, v50, v51
	v_and_b32_e32      v50, 7, v50
	v_lshlrev_b32_e32  v50, 4, v50
	v_or_b32_e32       v3, v3, v50

	v_mov_b32_e32      v47, 0               // acc = 0
	s_mov_b32          s16, 0xc1000000      // -8.0f

	// Advance s[4:5] = qs + row * (K/2)
	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	// Advance s[6:7] = scales + row * (K/16)
	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	// num_iters = K >> 11 (each iter covers 64 blocks = 2048 elements)
	s_lshr_b32         s14, s12, 11
	s_cmp_lt_u32       s14, 3
	s_cbranch_scc1     .Lv4_short_loop

	// ---- Pipelined prologue (num_iters >= 3): 3 weight slots (9 VMEM loads) + x0_w0/w1 ----
	global_load_b128   v[4:7],   v1, s[4:5]
	global_load_b128   v[8:11],  v1, s[4:5] offset:16
	global_load_b32    v12,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[13:16], v1, s[4:5]
	global_load_b128   v[17:20], v1, s[4:5] offset:16
	global_load_b32    v21,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[22:25], v1, s[4:5]
	global_load_b128   v[26:29], v1, s[4:5] offset:16
	global_load_b32    v30,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48

	s_sub_u32          s15, s14, 3
	s_mov_b32          s17, 2               // 2 future slots (6 VMEM loads) behind S0

.Lv4_loop:
	V4_SLOT v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11
	V4_SLOT v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20
	V4_SLOT v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29
	s_branch           .Lv4_loop

.Lv4_short_loop:
	global_load_b128   v[4:7],  v1, s[4:5]
	global_load_b128   v[8:11], v1, s[4:5] offset:16
	global_load_b32    v12,     v2, s[6:7]
	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48
	s_waitcnt          vmcnt(0) lgkmcnt(0)

	// Block 0
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0
	Q4_ACCUM_WORD_REGS v48, v49, v50, v4, v31, v32, v33, v34, v35, v36, v37, v38
	V4_LOAD_X_PAIR     31, 34, 35, 38, 64, 80
	Q4_ACCUM_WORD_REGS v48, v49, v50, v5, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V4_LOAD_X_PAIR     39, 42, 43, 46, 96, 112
	Q4_ACCUM_WORD_REGS v48, v49, v50, v6, v31, v32, v33, v34, v35, v36, v37, v38
	s_waitcnt          lgkmcnt(0)
	Q4_ACCUM_WORD_REGS v48, v49, v50, v7, v39, v40, v41, v42, v43, v44, v45, v46
	v_cvt_f32_f16_e32  v51, v12.l
	v_fma_f32          v48, s16, v49, v48
	v_fma_f32          v47, v51, v48, v47

	// Block 1
	v_xor_b32_e32      v3, 0x90, v3
	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48
	s_waitcnt          lgkmcnt(0)
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0
	Q4_ACCUM_WORD_REGS v48, v49, v50, v8, v31, v32, v33, v34, v35, v36, v37, v38
	V4_LOAD_X_PAIR     31, 34, 35, 38, 64, 80
	Q4_ACCUM_WORD_REGS v48, v49, v50, v9, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V4_LOAD_X_PAIR     39, 42, 43, 46, 96, 112
	Q4_ACCUM_WORD_REGS v48, v49, v50, v10, v31, v32, v33, v34, v35, v36, v37, v38
	s_waitcnt          lgkmcnt(0)
	Q4_ACCUM_WORD_REGS v48, v49, v50, v11, v39, v40, v41, v42, v43, v44, v45, v46
	v_cvt_f32_f16_e32  v51, v12.h
	v_fma_f32          v48, s16, v49, v48
	v_fma_f32          v47, v51, v48, v47

	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv4_short_loop

.Lv4_reduce:
	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv4_done
	s_lshl_b32         s3, s3, 2
	v_mov_b32_e32      v50, s3
	global_store_b32   v50, v47, s[10:11]

.Lv4_done:
	s_endpgm
.Lv4_end:
	.size gemv_q4_split_v4, .Lv4_end - gemv_q4_split_v4

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v4
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 40
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 52
		.amdhsa_next_free_sgpr 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel


// ============================================================================
// Kernel 6: gemv_q4_split_v5
//
// ONE change on top of v4: byte-lane nibble unpack (0x0f0f0f0f mask +
// v_cvt_f32_ubyte0..3) paired with RDNA 3.5 VOPD v_dual_fmac_f32 (even/odd
// dot accumulators v48/v49) and v_dual_add_f32 for sum_x.
//   - Identical to v4 in grid (M/8), block (256), 32 KiB XOR-swizzled LDS,
//     2 consecutive blocks/lane, packed b32 scales, and 3-slot vmcnt(6)/vmcnt(3).
//   - 57 VGPRs (same 72-VGPR granule as v4's 52 VGPRs -> still 2 WGs/CU), 22 SGPRs.
//
// Register delta vs v4:
//   v47      : acc
//   v48, v49 : dot_even (even), dot_odd (odd)  [opposite parity for v_dual_fmac_f32]
//   v50      : sum_x
//   v51, v52 : v_lo, v_hi (also scratch for LDS address/scale)
//   v53..v56 : t0..t3 float unpack temps (banks 1,2,3,0)
//   s19      : 0x0f0f0f0f nibble mask
// ============================================================================

.macro V5_LOAD_X_PAIR dstA_lo, dstA_hi, dstB_lo, dstB_hi, j0_off, j1_off
.if \j0_off == 0
	ds_load_b128       v[\dstA_lo:\dstA_hi], v3
.else
	v_xor_b32_e32      v51, \j0_off, v3
	ds_load_b128       v[\dstA_lo:\dstA_hi], v51
.endif
	v_xor_b32_e32      v51, \j1_off, v3
	ds_load_b128       v[\dstB_lo:\dstB_hi], v51
.endm

.macro Q4_V5_WORD qreg, x0, x1, x2, x3, x4, x5, x6, x7
	// Split 8 x 4-bit nibbles into byte lanes of v51 (even) and v52 (odd)
	v_and_b32_e32        v51, s19, \qreg
	v_lshrrev_b32_e32    v52, 4, \qreg
	v_and_b32_e32        v52, s19, v52

	// Nibbles 0..3 -> v48 (even) & v49 (odd) via bank-conflict-free VOPD
	v_cvt_f32_ubyte0_e32 v53, v51
	v_cvt_f32_ubyte0_e32 v54, v52
	v_cvt_f32_ubyte1_e32 v55, v51
	v_cvt_f32_ubyte1_e32 v56, v52
	v_dual_fmac_f32      v48, v53, \x0 :: v_dual_fmac_f32 v49, v54, \x1
	v_dual_fmac_f32      v48, v55, \x2 :: v_dual_fmac_f32 v49, v56, \x3

	// Nibbles 4..7
	v_cvt_f32_ubyte2_e32 v53, v51
	v_cvt_f32_ubyte2_e32 v54, v52
	v_cvt_f32_ubyte3_e32 v55, v51
	v_cvt_f32_ubyte3_e32 v56, v52
	v_dual_fmac_f32      v48, v53, \x4 :: v_dual_fmac_f32 v49, v54, \x5
	v_dual_fmac_f32      v48, v55, \x6 :: v_dual_fmac_f32 v49, v56, \x7

	// Dual-issue sum_x reduction (v50 += sum(x0..x7))
	v_dual_add_f32       v54, \x0, \x1 :: v_dual_add_f32 v53, \x2, \x3
	v_dual_add_f32       v56, \x4, \x5 :: v_dual_add_f32 v55, \x6, \x7
	v_dual_add_f32       v54, v54, v56 :: v_dual_add_f32 v53, v53, v55
	v_add_f32_e32        v50, v50, v54
	v_add_f32_e32        v50, v50, v53
.endm

.macro V5_SLOT qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc, qa_lo, qa_hi, qb_lo, qb_hi
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv5_vw6_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv5_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv5_vwd_\@
.Lv5_vw6_\@:
	s_waitcnt          vmcnt(6)
	s_branch           .Lv5_vwd_\@
.Lv5_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv5_vwd_\@:
	s_waitcnt          lgkmcnt(0)

	// ---- Block 0 (2*l): qa0..qa3, scale = sc.l ----
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0
	v_mov_b32_e32      v50, 0

	Q4_V5_WORD         \qa0, v31, v32, v33, v34, v35, v36, v37, v38
	V5_LOAD_X_PAIR     31, 34, 35, 38, 64, 80

	Q4_V5_WORD         \qa1, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V5_LOAD_X_PAIR     39, 42, 43, 46, 96, 112

	Q4_V5_WORD         \qa2, v31, v32, v33, v34, v35, v36, v37, v38

	v_xor_b32_e32      v3, 0x90, v3
	V5_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_V5_WORD         \qa3, v39, v40, v41, v42, v43, v44, v45, v46
	v_add_f32_e32      v48, v48, v49
	v_cvt_f32_f16_e32  v51, \sc\().l
	v_fma_f32          v48, s16, v50, v48
	v_fma_f32          v47, v51, v48, v47

	V5_LOAD_X_PAIR     39, 42, 43, 46, 32, 48
	s_waitcnt          lgkmcnt(0)

	// ---- Block 1 (2*l + 1): qb0..qb3, scale = sc.h ----
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0
	v_mov_b32_e32      v50, 0

	Q4_V5_WORD         \qb0, v31, v32, v33, v34, v35, v36, v37, v38
	V5_LOAD_X_PAIR     31, 34, 35, 38, 64, 80

	Q4_V5_WORD         \qb1, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V5_LOAD_X_PAIR     39, 42, 43, 46, 96, 112

	Q4_V5_WORD         \qb2, v31, v32, v33, v34, v35, v36, v37, v38

	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	s_cmp_gt_u32       s14, 1
	s_cbranch_scc0     .Lv5_last_w3_\@
	V5_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	s_waitcnt          lgkmcnt(2)
	s_branch           .Lv5_do_w3_\@
.Lv5_last_w3_\@:
	s_waitcnt          lgkmcnt(0)
.Lv5_do_w3_\@:
	Q4_V5_WORD         \qb3, v39, v40, v41, v42, v43, v44, v45, v46
	v_add_f32_e32      v48, v48, v49
	v_cvt_f32_f16_e32  v51, \sc\().h
	v_fma_f32          v48, s16, v50, v48
	v_fma_f32          v47, v51, v48, v47

	s_sub_u32          s14, s14, 1
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv5_reduce

	V5_LOAD_X_PAIR     39, 42, 43, 46, 32, 48

	s_cmp_gt_u32       s15, 0
	s_cbranch_scc0     .Lv5_drain_\@
	global_load_b128   v[\qa_lo:\qa_hi], v1, s[4:5]
	global_load_b128   v[\qb_lo:\qb_hi], v1, s[4:5] offset:16
	global_load_b32    \sc,              v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2
	s_sub_u32          s15, s15, 1
	s_branch           .Lv5_pf_done_\@
.Lv5_drain_\@:
	s_sub_u32          s17, s17, 1
.Lv5_pf_done_\@:
.endm

	.text
	.protected gemv_q4_split_v5
	.globl     gemv_q4_split_v5
	.p2align   8
	.type      gemv_q4_split_v5,@function
gemv_q4_split_v5:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 3, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	s_lshr_b32         s14, s12, 10
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv5_done

.Lv5_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v51, 10, v1
	v_xor_b32_e32      v2, v2, v51
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 4096, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv5_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v51, 7, v3
	v_lshrrev_b32_e32  v52, 10, v3
	v_xor_b32_e32      v51, v51, v52
	v_and_b32_e32      v51, 7, v51
	v_lshlrev_b32_e32  v51, 4, v51
	v_or_b32_e32       v3, v3, v51

	v_mov_b32_e32      v47, 0
	s_mov_b32          s16, 0xc1000000      // -8.0f
	s_mov_b32          s19, 0x0f0f0f0f      // byte-lane nibble mask

	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_lshr_b32         s14, s12, 11
	s_cmp_lt_u32       s14, 3
	s_cbranch_scc1     .Lv5_short_loop

	global_load_b128   v[4:7],   v1, s[4:5]
	global_load_b128   v[8:11],  v1, s[4:5] offset:16
	global_load_b32    v12,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[13:16], v1, s[4:5]
	global_load_b128   v[17:20], v1, s[4:5] offset:16
	global_load_b32    v21,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[22:25], v1, s[4:5]
	global_load_b128   v[26:29], v1, s[4:5] offset:16
	global_load_b32    v30,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	V5_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	V5_LOAD_X_PAIR     39, 42, 43, 46, 32, 48

	s_sub_u32          s15, s14, 3
	s_mov_b32          s17, 2

.Lv5_loop:
	V5_SLOT v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11
	V5_SLOT v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20
	V5_SLOT v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29
	s_branch           .Lv5_loop

.Lv5_short_loop:
	global_load_b128   v[4:7],  v1, s[4:5]
	global_load_b128   v[8:11], v1, s[4:5] offset:16
	global_load_b32    v12,     v2, s[6:7]
	V5_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	V5_LOAD_X_PAIR     39, 42, 43, 46, 32, 48
	s_waitcnt          vmcnt(0) lgkmcnt(0)

	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0
	v_mov_b32_e32      v50, 0
	Q4_V5_WORD         v4, v31, v32, v33, v34, v35, v36, v37, v38
	V5_LOAD_X_PAIR     31, 34, 35, 38, 64, 80
	Q4_V5_WORD         v5, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V5_LOAD_X_PAIR     39, 42, 43, 46, 96, 112
	Q4_V5_WORD         v6, v31, v32, v33, v34, v35, v36, v37, v38
	s_waitcnt          lgkmcnt(0)
	Q4_V5_WORD         v7, v39, v40, v41, v42, v43, v44, v45, v46
	v_add_f32_e32      v48, v48, v49
	v_cvt_f32_f16_e32  v51, v12.l
	v_fma_f32          v48, s16, v50, v48
	v_fma_f32          v47, v51, v48, v47

	v_xor_b32_e32      v3, 0x90, v3
	V5_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	V5_LOAD_X_PAIR     39, 42, 43, 46, 32, 48
	s_waitcnt          lgkmcnt(0)
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0
	v_mov_b32_e32      v50, 0
	Q4_V5_WORD         v8, v31, v32, v33, v34, v35, v36, v37, v38
	V5_LOAD_X_PAIR     31, 34, 35, 38, 64, 80
	Q4_V5_WORD         v9, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V5_LOAD_X_PAIR     39, 42, 43, 46, 96, 112
	Q4_V5_WORD         v10, v31, v32, v33, v34, v35, v36, v37, v38
	s_waitcnt          lgkmcnt(0)
	Q4_V5_WORD         v11, v39, v40, v41, v42, v43, v44, v45, v46
	v_add_f32_e32      v48, v48, v49
	v_cvt_f32_f16_e32  v51, v12.h
	v_fma_f32          v48, s16, v50, v48
	v_fma_f32          v47, v51, v48, v47

	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv5_short_loop

.Lv5_reduce:
	ds_swizzle_b32     v51, v47 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v51

	ds_swizzle_b32     v51, v47 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v51

	ds_swizzle_b32     v51, v47 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v51

	ds_swizzle_b32     v51, v47 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v51

	ds_swizzle_b32     v51, v47 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v51

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv5_done
	s_lshl_b32         s3, s3, 2
	v_mov_b32_e32      v51, s3
	global_store_b32   v51, v47, s[10:11]

.Lv5_done:
	s_endpgm
.Lv5_end:
	.size gemv_q4_split_v5, .Lv5_end - gemv_q4_split_v5

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v5
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 40
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 57
		.amdhsa_next_free_sgpr 22
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel


// ============================================================================
// Kernel 7: gemv_q4_split_v6
//
// ONE change on top of v4 (not v5): each lane owns blocks l and l+32 per iter
// instead of 2*l and 2*l+1, making every single global_load_b128 of qs a 100%
// contiguous 512 B wave-wide read (4 full 128 B cache lines per load) and
// every global_load_u16 of scales a 100% contiguous 64 B wave-wide read
// (both halves of the same 128 B cache line).
//   - Same v4 nibble math (Q4_ACCUM_WORD_REGS), same Grid=(M/8), Block=256,
//     same 32 KiB LDS (simpler v3-style XOR swizzle since +4096 preserves banks),
//     same 3-slot (2-iter-ahead) pipeline with vmcnt(8)/vmcnt(4) (4 loads/slot).
//   - 54 VGPRs (same 72-VGPR / 2-WGs/CU tier as v4's 52 VGPRs), 20 SGPRs.
//
// Register map:
//   v0..v3                : lane_id, qs_off (+1024), sc_off (+128), x_lds_off (+4096/blk)
//   v[4:7],v[8:11],v12,v13: Slot 0 (qa, qb, sc_a, sc_b)
//   v[14:17],v[18:21],v22,v23: Slot 1 (qa, qb, sc_a, sc_b)
//   v[24:27],v[28:31],v32,v33: Slot 2 (qa, qb, sc_a, sc_b)
//   v[34:41]              : x_bufA (8 floats)
//   v[42:49]              : x_bufB (8 floats)
//   v50..v53              : acc, dot_q, sum_x, tmp
// ============================================================================

.macro V6_LOAD_X_PAIR dstA_lo, dstA_hi, dstB_lo, dstB_hi, j0_off, j1_off
.if \j0_off == 0
	ds_load_b128       v[\dstA_lo:\dstA_hi], v3
.else
	v_xor_b32_e32      v53, \j0_off, v3
	ds_load_b128       v[\dstA_lo:\dstA_hi], v53
.endif
	v_xor_b32_e32      v53, \j1_off, v3
	ds_load_b128       v[\dstB_lo:\dstB_hi], v53
.endm

.macro V6_SLOT qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sca, scb, qa_lo, qa_hi, qb_lo, qb_hi
	// Wait ONLY for current slot's 4 VMEM loads; keep s17 future slots (8 or 4 loads) in flight
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv6_vw8_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv6_vw4_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv6_vwd_\@
.Lv6_vw8_\@:
	s_waitcnt          vmcnt(8)
	s_branch           .Lv6_vwd_\@
.Lv6_vw4_\@:
	s_waitcnt          vmcnt(4)
.Lv6_vwd_\@:
	s_waitcnt          lgkmcnt(0)

	// ---- Block 0 (l): qa0..qa3, scale = sca ----
	v_mov_b32_e32      v51, 0
	v_mov_b32_e32      v52, 0

	Q4_ACCUM_WORD_REGS v51, v52, v53, \qa0, v34, v35, v36, v37, v38, v39, v40, v41
	V6_LOAD_X_PAIR     34, 37, 38, 41, 64, 80

	Q4_ACCUM_WORD_REGS v51, v52, v53, \qa1, v42, v43, v44, v45, v46, v47, v48, v49
	s_waitcnt          lgkmcnt(0)
	V6_LOAD_X_PAIR     42, 45, 46, 49, 96, 112

	Q4_ACCUM_WORD_REGS v51, v52, v53, \qa2, v34, v35, v36, v37, v38, v39, v40, v41

	// Advance v3 by +4096 B (32 blocks -> l+32; preserves swizzle bits [6:4]) & prefetch b1 w0
	v_add_nc_u32_e32   v3, 4096, v3
	V6_LOAD_X_PAIR     34, 37, 38, 41, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS v51, v52, v53, \qa3, v42, v43, v44, v45, v46, v47, v48, v49
	v_cvt_f32_f16_e32  \sca, \sca\().l
	v_fma_f32          v51, s16, v52, v51
	v_fma_f32          v50, \sca, v51, v50

	V6_LOAD_X_PAIR     42, 45, 46, 49, 32, 48
	s_waitcnt          lgkmcnt(0)

	// ---- Block 1 (l + 32): qb0..qb3, scale = scb ----
	v_mov_b32_e32      v51, 0
	v_mov_b32_e32      v52, 0

	Q4_ACCUM_WORD_REGS v51, v52, v53, \qb0, v34, v35, v36, v37, v38, v39, v40, v41
	V6_LOAD_X_PAIR     34, 37, 38, 41, 64, 80

	Q4_ACCUM_WORD_REGS v51, v52, v53, \qb1, v42, v43, v44, v45, v46, v47, v48, v49
	s_waitcnt          lgkmcnt(0)
	V6_LOAD_X_PAIR     42, 45, 46, 49, 96, 112

	Q4_ACCUM_WORD_REGS v51, v52, v53, \qb2, v34, v35, v36, v37, v38, v39, v40, v41

	// Advance v3 by +4096 B to next iteration's block 0 (total +8192 B = 64 blocks)
	v_add_nc_u32_e32   v3, 4096, v3
	s_cmp_gt_u32       s14, 1
	s_cbranch_scc0     .Lv6_last_w3_\@
	V6_LOAD_X_PAIR     34, 37, 38, 41, 0, 16
	s_waitcnt          lgkmcnt(2)
	s_branch           .Lv6_do_w3_\@
.Lv6_last_w3_\@:
	s_waitcnt          lgkmcnt(0)
.Lv6_do_w3_\@:
	Q4_ACCUM_WORD_REGS v51, v52, v53, \qb3, v42, v43, v44, v45, v46, v47, v48, v49
	v_cvt_f32_f16_e32  \scb, \scb\().l
	v_fma_f32          v51, s16, v52, v51
	v_fma_f32          v50, \scb, v51, v50

	s_sub_u32          s14, s14, 1
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv6_reduce

	// Issue next iter's b0 w1 from LDS
	V6_LOAD_X_PAIR     42, 45, 46, 49, 32, 48

	// Refill now-free slot with two 512 B contiguous qs loads + two 64 B contiguous scale loads
	s_cmp_gt_u32       s15, 0
	s_cbranch_scc0     .Lv6_drain_\@
	global_load_b128   v[\qa_lo:\qa_hi], v1, s[4:5]
	global_load_b128   v[\qb_lo:\qb_hi], v1, s[4:5] offset:512
	global_load_u16    \sca,             v2, s[6:7]
	global_load_u16    \scb,             v2, s[6:7] offset:64
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2
	s_sub_u32          s15, s15, 1
	s_branch           .Lv6_pf_done_\@
.Lv6_drain_\@:
	s_sub_u32          s17, s17, 1
.Lv6_pf_done_\@:
.endm

	.text
	.protected gemv_q4_split_v6
	.globl     gemv_q4_split_v6
	.p2align   8
	.type      gemv_q4_split_v6,@function
gemv_q4_split_v6:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	// wave_id = v0 >> 5 (0..7), row = wg_id * 8 + wave_id -> s3
	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 3, v1
	v_readfirstlane_b32 s3, v1

	// Stage x[0..K-1] into 32 KiB LDS (v3-style XOR swizzle: constant across +4096 passes)
	v_lshlrev_b32_e32  v1, 4, v0
	v_lshrrev_b32_e32  v2, 3, v0
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2

	s_waitcnt          lgkmcnt(0)

	s_lshr_b32         s14, s12, 10
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv6_done

.Lv6_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 4096, v1
	v_add_nc_u32_e32   v2, 4096, v2
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv6_lds_fill

	// Per-lane offsets for blocks l and l+32 (100% contiguous across wave32)
	v_and_b32_e32      v0, 31, v0           // lane_id (0..31)
	v_lshlrev_b32_e32  v1, 4, v0            // qs_off = lane * 16 (b1 at +512)
	v_lshlrev_b32_e32  v2, 1, v0            // sc_off = lane * 2  (b1 at +64)
	// Swizzled LDS x_off = (lane * 128) | ((lane & 7) << 4)
	v_lshlrev_b32_e32  v3, 7, v0
	v_and_b32_e32      v53, 7, v0
	v_lshlrev_b32_e32  v53, 4, v53
	v_or_b32_e32       v3, v3, v53

	v_mov_b32_e32      v50, 0               // acc = 0
	s_mov_b32          s16, 0xc1000000      // -8.0f

	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_lshr_b32         s14, s12, 11         // num_iters = K / 2048
	s_cmp_lt_u32       s14, 3
	s_cbranch_scc1     .Lv6_short_loop

	// ---- Pipelined prologue (num_iters >= 3): 3 weight slots (12 VMEM loads) + x0_w0/w1 ----
	global_load_b128   v[4:7],   v1, s[4:5]
	global_load_b128   v[8:11],  v1, s[4:5] offset:512
	global_load_u16    v12,      v2, s[6:7]
	global_load_u16    v13,      v2, s[6:7] offset:64
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[14:17], v1, s[4:5]
	global_load_b128   v[18:21], v1, s[4:5] offset:512
	global_load_u16    v22,      v2, s[6:7]
	global_load_u16    v23,      v2, s[6:7] offset:64
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[24:27], v1, s[4:5]
	global_load_b128   v[28:31], v1, s[4:5] offset:512
	global_load_u16    v32,      v2, s[6:7]
	global_load_u16    v33,      v2, s[6:7] offset:64
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	V6_LOAD_X_PAIR     34, 37, 38, 41, 0, 16
	V6_LOAD_X_PAIR     42, 45, 46, 49, 32, 48

	s_sub_u32          s15, s14, 3
	s_mov_b32          s17, 2               // 2 future slots (8 VMEM loads) behind S0

.Lv6_loop:
	V6_SLOT v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, v13, 4,  7,  8,  11
	V6_SLOT v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, 14, 17, 18, 21
	V6_SLOT v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, 24, 27, 28, 31
	s_branch           .Lv6_loop

.Lv6_short_loop:
	global_load_b128   v[4:7],  v1, s[4:5]
	global_load_b128   v[8:11], v1, s[4:5] offset:512
	global_load_u16    v12,     v2, s[6:7]
	global_load_u16    v13,     v2, s[6:7] offset:64
	V6_LOAD_X_PAIR     34, 37, 38, 41, 0, 16
	V6_LOAD_X_PAIR     42, 45, 46, 49, 32, 48
	s_waitcnt          vmcnt(0) lgkmcnt(0)

	// Block 0 (l)
	v_mov_b32_e32      v51, 0
	v_mov_b32_e32      v52, 0
	Q4_ACCUM_WORD_REGS v51, v52, v53, v4, v34, v35, v36, v37, v38, v39, v40, v41
	V6_LOAD_X_PAIR     34, 37, 38, 41, 64, 80
	Q4_ACCUM_WORD_REGS v51, v52, v53, v5, v42, v43, v44, v45, v46, v47, v48, v49
	s_waitcnt          lgkmcnt(0)
	V6_LOAD_X_PAIR     42, 45, 46, 49, 96, 112
	Q4_ACCUM_WORD_REGS v51, v52, v53, v6, v34, v35, v36, v37, v38, v39, v40, v41
	s_waitcnt          lgkmcnt(0)
	Q4_ACCUM_WORD_REGS v51, v52, v53, v7, v42, v43, v44, v45, v46, v47, v48, v49
	v_cvt_f32_f16_e32  v12, v12.l
	v_fma_f32          v51, s16, v52, v51
	v_fma_f32          v50, v12, v51, v50

	// Block 1 (l + 32)
	v_add_nc_u32_e32   v3, 4096, v3
	V6_LOAD_X_PAIR     34, 37, 38, 41, 0, 16
	V6_LOAD_X_PAIR     42, 45, 46, 49, 32, 48
	s_waitcnt          lgkmcnt(0)
	v_mov_b32_e32      v51, 0
	v_mov_b32_e32      v52, 0
	Q4_ACCUM_WORD_REGS v51, v52, v53, v8, v34, v35, v36, v37, v38, v39, v40, v41
	V6_LOAD_X_PAIR     34, 37, 38, 41, 64, 80
	Q4_ACCUM_WORD_REGS v51, v52, v53, v9, v42, v43, v44, v45, v46, v47, v48, v49
	s_waitcnt          lgkmcnt(0)
	V6_LOAD_X_PAIR     42, 45, 46, 49, 96, 112
	Q4_ACCUM_WORD_REGS v51, v52, v53, v10, v34, v35, v36, v37, v38, v39, v40, v41
	s_waitcnt          lgkmcnt(0)
	Q4_ACCUM_WORD_REGS v51, v52, v53, v11, v42, v43, v44, v45, v46, v47, v48, v49
	v_cvt_f32_f16_e32  v13, v13.l
	v_fma_f32          v51, s16, v52, v51
	v_fma_f32          v50, v13, v51, v50

	v_add_nc_u32_e32   v3, 4096, v3
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv6_short_loop

.Lv6_reduce:
	ds_swizzle_b32     v53, v50 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v50, v50, v53

	ds_swizzle_b32     v53, v50 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v50, v50, v53

	ds_swizzle_b32     v53, v50 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v50, v50, v53

	ds_swizzle_b32     v53, v50 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v50, v50, v53

	ds_swizzle_b32     v53, v50 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v50, v50, v53

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv6_done
	s_lshl_b32         s3, s3, 2
	v_mov_b32_e32      v53, s3
	global_store_b32   v53, v50, s[10:11]

.Lv6_done:
	s_endpgm
.Lv6_end:
	.size gemv_q4_split_v6, .Lv6_end - gemv_q4_split_v6

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v6
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 40
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 54
		.amdhsa_next_free_sgpr 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel


// ============================================================================
// Kernel 8: gemv_q4_split_v7
//
// ONE change on top of v4: each wave processes R sequential contiguous rows
// (R passed as kernarg at 0x28: e.g. R=2 -> 16 rows/WG, R=4 -> 32 rows/WG),
// reusing the single 32 KiB LDS fill of x across all R rows.
//   - Because R consecutive rows are contiguous in row-major qs/scales,
//     qs_off (+1024) and sc_off (+128) stream seamlessly across row boundaries:
//     the 3-slot (2-iter-ahead) VMEM pipeline NEVER drains between rows, and
//     the inline ds_swizzle_b32 reduction + global_store_b32 (vscnt) overlap
//     100% with the next row's prefetched weights (vmcnt untouched).
//   - Same v4 nibble math, same 2 consecutive blocks/lane + packed b32 scales,
//     same 32 KiB XOR-swizzled LDS, 53 VGPRs (same 72-VGPR / 2-WGs/CU tier).
//
// Kernargs (44 bytes):
//   0x00: qs, 0x08: scales, 0x10: x, 0x18: y, 0x20: K, 0x24: M, 0x28: R
//
// Extra registers vs v4:
//   v52 : saved initial swizzled LDS base v3_init (reset v3 at row boundaries)
//   s19 : row_iter_rem (counts down iters_per_row -> 0, triggers inline reduce/store)
//   s20 : iters_per_row (K >> 11)
//   s21 : R (rows per wave)
//   s22 : saved exec_lo around lane-0 global_store_b32
//
// Grid:  (M / (8 * R), 1, 1)  [M multiple of 8*R, K multiple of 2048, K <= 8192]
// Block: (256, 1, 1)          [8 wave32s/WG]
// ============================================================================

.macro V7_SLOT qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc, qa_lo, qa_hi, qb_lo, qb_hi
	// Wait ONLY for current slot's 3 VMEM loads; keep s17 future slots (6 or 3 loads) in flight
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv7_vw6_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv7_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv7_vwd_\@
.Lv7_vw6_\@:
	s_waitcnt          vmcnt(6)
	s_branch           .Lv7_vwd_\@
.Lv7_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv7_vwd_\@:
	s_waitcnt          lgkmcnt(0)

	// ---- Block 0 (2*l): qa0..qa3, scale = sc.l ----
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa0, v31, v32, v33, v34, v35, v36, v37, v38
	V4_LOAD_X_PAIR     31, 34, 35, 38, 64, 80

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa1, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V4_LOAD_X_PAIR     39, 42, 43, 46, 96, 112

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa2, v31, v32, v33, v34, v35, v36, v37, v38

	v_xor_b32_e32      v3, 0x90, v3
	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa3, v39, v40, v41, v42, v43, v44, v45, v46
	v_cvt_f32_f16_e32  v51, \sc\().l
	v_fma_f32          v48, s16, v49, v48
	v_fma_f32          v47, v51, v48, v47

	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48
	s_waitcnt          lgkmcnt(0)

	// ---- Block 1 (2*l + 1): qb0..qb3, scale = sc.h ----
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb0, v31, v32, v33, v34, v35, v36, v37, v38
	V4_LOAD_X_PAIR     31, 34, 35, 38, 64, 80

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb1, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V4_LOAD_X_PAIR     39, 42, 43, 46, 96, 112

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb2, v31, v32, v33, v34, v35, v36, v37, v38

	// Advance v3 to next iter's b0, or reset to v52 (b0 of iter 0) at row boundary
	s_cmp_eq_u32       s19, 1
	s_cbranch_scc1     .Lv7_rst_x_\@
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	s_branch           .Lv7_pf_x0_\@
.Lv7_rst_x_\@:
	v_mov_b32_e32      v3, v52
.Lv7_pf_x0_\@:
	s_cmp_gt_u32       s14, 1
	s_cbranch_scc0     .Lv7_last_w3_\@
	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	s_waitcnt          lgkmcnt(2)
	s_branch           .Lv7_do_w3_\@
.Lv7_last_w3_\@:
	s_waitcnt          lgkmcnt(0)
.Lv7_do_w3_\@:
	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb3, v39, v40, v41, v42, v43, v44, v45, v46
	v_cvt_f32_f16_e32  v51, \sc\().h
	v_fma_f32          v48, s16, v49, v48
	v_fma_f32          v47, v51, v48, v47

	s_sub_u32          s14, s14, 1
	s_sub_u32          s19, s19, 1
	s_cmp_eq_u32       s19, 0
	s_cbranch_scc0     .Lv7_no_row_end_\@

	// ---- Inline row-end wave32 reduction + lane-0 store (vmcnt untouched!) ----
	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	s_mov_b32          s22, exec_lo
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv7_skip_st_\@
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v50, s18
	global_store_b32   v50, v47, s[10:11]
.Lv7_skip_st_\@:
	s_mov_b32          exec_lo, s22
	s_add_u32          s3, s3, 1            // cur_row++
	v_mov_b32_e32      v47, 0               // acc = 0 for next row
	s_mov_b32          s19, s20             // row_iter_rem = iters_per_row

.Lv7_no_row_end_\@:
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv7_done

	// Issue next iter's b0 w1 from LDS
	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48

	// Continuous cross-row weight+scale prefetch (never drains between rows)
	s_cmp_gt_u32       s15, 0
	s_cbranch_scc0     .Lv7_drain_\@
	global_load_b128   v[\qa_lo:\qa_hi], v1, s[4:5]
	global_load_b128   v[\qb_lo:\qb_hi], v1, s[4:5] offset:16
	global_load_b32    \sc,              v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2
	s_sub_u32          s15, s15, 1
	s_branch           .Lv7_pf_done_\@
.Lv7_drain_\@:
	s_sub_u32          s17, s17, 1
.Lv7_pf_done_\@:
.endm

	.text
	.protected gemv_q4_split_v7
	.globl     gemv_q4_split_v7
	.p2align   8
	.type      gemv_q4_split_v7,@function
gemv_q4_split_v7:
	// Kernargs: s[4:5]=qs, s[6:7]=scales, s[8:9]=x, s[10:11]=y, s12=K, s13=M, s21=R
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	// wave_global = wg_id * 8 + wave_id -> s3 (multiplied by R after lgkmcnt(0))
	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 3, v1
	v_readfirstlane_b32 s3, v1

	// Stage x[0..K-1] into 32 KiB LDS once for all 8*R rows in this WG
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	s_mul_i32          s3, s3, s21          // row0 = (wg_id * 8 + wave_id) * R

	s_lshr_b32         s14, s12, 10         // fill_iters = K / 1024
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv7_done

.Lv7_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v50, 10, v1
	v_xor_b32_e32      v2, v2, v50
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 4096, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv7_lds_fill

	// Per-lane offsets for 2 consecutive blocks per lane
	v_and_b32_e32      v0, 31, v0           // lane_id (0..31)
	v_lshlrev_b32_e32  v1, 5, v0            // qs_off = lane * 32
	v_lshlrev_b32_e32  v2, 2, v0            // sc_off = lane * 4
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v50, 7, v3
	v_lshrrev_b32_e32  v51, 10, v3
	v_xor_b32_e32      v50, v50, v51
	v_and_b32_e32      v50, 7, v50
	v_lshlrev_b32_e32  v50, 4, v50
	v_or_b32_e32       v3, v3, v50
	v_mov_b32_e32      v52, v3              // save v3_init for row-boundary reset

	v_mov_b32_e32      v47, 0               // acc = 0
	s_mov_b32          s16, 0xc1000000      // -8.0f

	// Advance s[4:5] = qs + row0 * (K/2)
	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	// Advance s[6:7] = scales + row0 * (K/16)
	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	// iters_per_row = K >> 11 -> s20; row_iter_rem -> s19; total_iters = R * s20 -> s14
	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 3
	s_cbranch_scc1     .Lv7_done

	// ---- Continuous 3-slot prologue across all R*iters_per_row iterations ----
	global_load_b128   v[4:7],   v1, s[4:5]
	global_load_b128   v[8:11],  v1, s[4:5] offset:16
	global_load_b32    v12,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[13:16], v1, s[4:5]
	global_load_b128   v[17:20], v1, s[4:5] offset:16
	global_load_b32    v21,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[22:25], v1, s[4:5]
	global_load_b128   v[26:29], v1, s[4:5] offset:16
	global_load_b32    v30,      v2, s[6:7]
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48

	s_sub_u32          s15, s14, 3          // prefetch_rem = total_iters - 3
	s_mov_b32          s17, 2               // 2 future slots (6 VMEM loads) behind S0

.Lv7_loop:
	V7_SLOT v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11
	V7_SLOT v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20
	V7_SLOT v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29
	s_branch           .Lv7_loop

.Lv7_done:
	s_endpgm
.Lv7_end:
	.size gemv_q4_split_v7, .Lv7_end - gemv_q4_split_v7

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v7
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 53
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel


// ============================================================================
// Kernels 9 & 10: gemv_q4_split_v8a (slc) and gemv_q4_split_v8b (glc slc dlc)
//
// ONE change on top of v7 (R=2): non-temporal / streaming cache-policy modifiers
// ONLY on weight (qs) and scale global_load_* instructions so the 432 MiB weight
// stream does not evict x from L2/MALL. x loads in LDS fill remain normal cached.
// ============================================================================

.macro V8_SLOT done_lbl, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc, qa_lo, qa_hi, qb_lo, qb_hi, c0=, c1=, c2=
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv8_vw6_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv8_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv8_vwd_\@
.Lv8_vw6_\@:
	s_waitcnt          vmcnt(6)
	s_branch           .Lv8_vwd_\@
.Lv8_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv8_vwd_\@:
	s_waitcnt          lgkmcnt(0)

	// Block 0 (2*l)
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa0, v31, v32, v33, v34, v35, v36, v37, v38
	V4_LOAD_X_PAIR     31, 34, 35, 38, 64, 80

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa1, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V4_LOAD_X_PAIR     39, 42, 43, 46, 96, 112

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa2, v31, v32, v33, v34, v35, v36, v37, v38

	v_xor_b32_e32      v3, 0x90, v3
	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qa3, v39, v40, v41, v42, v43, v44, v45, v46
	v_cvt_f32_f16_e32  v51, \sc\().l
	v_fma_f32          v48, s16, v49, v48
	v_fma_f32          v47, v51, v48, v47

	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48
	s_waitcnt          lgkmcnt(0)

	// Block 1 (2*l + 1)
	v_mov_b32_e32      v48, 0
	v_mov_b32_e32      v49, 0

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb0, v31, v32, v33, v34, v35, v36, v37, v38
	V4_LOAD_X_PAIR     31, 34, 35, 38, 64, 80

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb1, v39, v40, v41, v42, v43, v44, v45, v46
	s_waitcnt          lgkmcnt(0)
	V4_LOAD_X_PAIR     39, 42, 43, 46, 96, 112

	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb2, v31, v32, v33, v34, v35, v36, v37, v38

	s_cmp_eq_u32       s19, 1
	s_cbranch_scc1     .Lv8_rst_x_\@
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	s_branch           .Lv8_pf_x0_\@
.Lv8_rst_x_\@:
	v_mov_b32_e32      v3, v52
.Lv8_pf_x0_\@:
	s_cmp_gt_u32       s14, 1
	s_cbranch_scc0     .Lv8_last_w3_\@
	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	s_waitcnt          lgkmcnt(2)
	s_branch           .Lv8_do_w3_\@
.Lv8_last_w3_\@:
	s_waitcnt          lgkmcnt(0)
.Lv8_do_w3_\@:
	Q4_ACCUM_WORD_REGS v48, v49, v50, \qb3, v39, v40, v41, v42, v43, v44, v45, v46
	v_cvt_f32_f16_e32  v51, \sc\().h
	v_fma_f32          v48, s16, v49, v48
	v_fma_f32          v47, v51, v48, v47

	s_sub_u32          s14, s14, 1
	s_sub_u32          s19, s19, 1
	s_cmp_eq_u32       s19, 0
	s_cbranch_scc0     .Lv8_no_row_end_\@

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	ds_swizzle_b32     v50, v47 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v47, v47, v50

	s_mov_b32          s22, exec_lo
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv8_skip_st_\@
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v50, s18
	global_store_b32   v50, v47, s[10:11]
.Lv8_skip_st_\@:
	s_mov_b32          exec_lo, s22
	s_add_u32          s3, s3, 1
	v_mov_b32_e32      v47, 0
	s_mov_b32          s19, s20

.Lv8_no_row_end_\@:
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     \done_lbl

	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48

	s_cmp_gt_u32       s15, 0
	s_cbranch_scc0     .Lv8_drain_\@
	global_load_b128   v[\qa_lo:\qa_hi], v1, s[4:5] \c0 \c1 \c2
	global_load_b128   v[\qb_lo:\qb_hi], v1, s[4:5] offset:16 \c0 \c1 \c2
	global_load_b32    \sc,              v2, s[6:7] \c0 \c1 \c2
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2
	s_sub_u32          s15, s15, 1
	s_branch           .Lv8_pf_done_\@
.Lv8_drain_\@:
	s_sub_u32          s17, s17, 1
.Lv8_pf_done_\@:
.endm

.macro DEFINE_V8_KERNEL kname, c0=, c1=, c2=
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 3, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	s_mul_i32          s3, s3, s21

	s_lshr_b32         s14, s12, 10
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .L\kname\()_done

	// Normal cached loads for x (keep x hot in L2/MALL)
.L\kname\()_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v50, 10, v1
	v_xor_b32_e32      v2, v2, v50
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 4096, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .L\kname\()_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v50, 7, v3
	v_lshrrev_b32_e32  v51, 10, v3
	v_xor_b32_e32      v50, v50, v51
	v_and_b32_e32      v50, 7, v50
	v_lshlrev_b32_e32  v50, 4, v50
	v_or_b32_e32       v3, v3, v50
	v_mov_b32_e32      v52, v3

	v_mov_b32_e32      v47, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 3
	s_cbranch_scc1     .L\kname\()_done

	// Streaming / non-temporal weight + scale prologue loads
	global_load_b128   v[4:7],   v1, s[4:5] \c0 \c1 \c2
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 \c0 \c1 \c2
	global_load_b32    v12,      v2, s[6:7] \c0 \c1 \c2
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[13:16], v1, s[4:5] \c0 \c1 \c2
	global_load_b128   v[17:20], v1, s[4:5] offset:16 \c0 \c1 \c2
	global_load_b32    v21,      v2, s[6:7] \c0 \c1 \c2
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[22:25], v1, s[4:5] \c0 \c1 \c2
	global_load_b128   v[26:29], v1, s[4:5] offset:16 \c0 \c1 \c2
	global_load_b32    v30,      v2, s[6:7] \c0 \c1 \c2
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48

	s_sub_u32          s15, s14, 3
	s_mov_b32          s17, 2

.L\kname\()_loop:
	V8_SLOT .L\kname\()_done, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11, \c0, \c1, \c2
	V8_SLOT .L\kname\()_done, v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20, \c0, \c1, \c2
	V8_SLOT .L\kname\()_done, v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29, \c0, \c1, \c2
	s_branch           .L\kname\()_loop

.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 53
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
.endm

DEFINE_V8_KERNEL gemv_q4_split_v8a, slc
DEFINE_V8_KERNEL gemv_q4_split_v8b, glc, slc, dlc


// ============================================================================
// Kernel 11: bw_read_f32x4_slc (Raw LPDDR5X read ceiling probe with `slc`)
// ============================================================================
	.text
	.protected bw_read_f32x4_slc
	.globl     bw_read_f32x4_slc
	.p2align   8
	.type      bw_read_f32x4_slc,@function
bw_read_f32x4_slc:
	s_load_b128        s[4:7], s[0:1], 0x0
	s_load_b64         s[8:9], s[0:1], 0x10

	v_lshl_add_u32     v1, s2, 8, v0

	v_mov_b32_e32      v4, 0
	v_mov_b32_e32      v5, 0
	v_mov_b32_e32      v6, 0
	v_mov_b32_e32      v7, 0

	v_mov_b32_e32      v2, v1
	v_mov_b32_e32      v3, 0
	v_lshlrev_b64      v[2:3], 4, v[2:3]

	s_waitcnt          lgkmcnt(0)

	v_add_co_u32       v2, vcc_lo, s4, v2
	v_add_co_ci_u32_e64 v3, null, s5, v3, vcc_lo

	s_cmp_eq_u32       s8, 0
	s_cbranch_scc1     .Lbw_slc_epilogue

.Lbw_slc_loop:
	global_load_b128   v[8:11],  v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[12:15], v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[16:19], v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[20:23], v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	s_waitcnt          vmcnt(2)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15

	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23

	s_sub_u32          s8, s8, 1
	s_cmp_gt_u32       s8, 0
	s_cbranch_scc1     .Lbw_slc_loop

.Lbw_slc_epilogue:
	v_add_f32_e32      v4, v4, v5
	v_add_f32_e32      v6, v6, v7
	v_add_f32_e32      v4, v4, v6

	v_lshlrev_b32_e32  v1, 2, v1
	global_store_b32   v1, v4, s[6:7]
	s_endpgm
.Lbw_slc_end:
	.size bw_read_f32x4_slc, .Lbw_slc_end - bw_read_f32x4_slc

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel bw_read_f32x4_slc
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 24
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 24
		.amdhsa_next_free_sgpr 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel


// ============================================================================
// Kernels 12 & 13: gemv_q4_split_v9a (16 waves / 512 threads, R=1) and
//                  gemv_q4_split_v9b ( 4 waves / 128 threads, R=2)
//
// ONE change on top of v8a_slc: workgroup shape.
//   - Parameterized by wave_shift (log2(waves_per_wg)), fill_shift (log2(floats/fill)),
//     and fill_stride_bytes (threads_per_wg * 16).
//   - v9a (16 waves = 512 threads, R=1): 16 rows/WG, 32 KiB LDS -> 2 WGs/CU = 32 waves/CU.
//   - v9b ( 4 waves = 128 threads, R=2):  8 rows/WG, 32 KiB LDS -> 2 WGs/CU =  8 waves/CU.
// ============================================================================

.macro DEFINE_V9_KERNEL kname, wave_shift, fill_shift, fill_stride_bytes, wgp_mode=1
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, \wave_shift, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	s_mul_i32          s3, s3, s21

	s_lshr_b32         s14, s12, \fill_shift
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .L\kname\()_done

	// Normal cached loads for x (keep x hot in L2/MALL)
.L\kname\()_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v50, 10, v1
	v_xor_b32_e32      v2, v2, v50
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, \fill_stride_bytes, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .L\kname\()_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v50, 7, v3
	v_lshrrev_b32_e32  v51, 10, v3
	v_xor_b32_e32      v50, v50, v51
	v_and_b32_e32      v50, 7, v50
	v_lshlrev_b32_e32  v50, 4, v50
	v_or_b32_e32       v3, v3, v50
	v_mov_b32_e32      v52, v3

	v_mov_b32_e32      v47, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 3
	s_cbranch_scc1     .L\kname\()_done

	// `slc` streaming weight + scale prologue loads (same as v8a_slc)
	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[22:25], v1, s[4:5] slc
	global_load_b128   v[26:29], v1, s[4:5] offset:16 slc
	global_load_b32    v30,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	V4_LOAD_X_PAIR     31, 34, 35, 38, 0, 16
	V4_LOAD_X_PAIR     39, 42, 43, 46, 32, 48

	s_sub_u32          s15, s14, 3
	s_mov_b32          s17, 2

.L\kname\()_loop:
	V8_SLOT .L\kname\()_done, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11, slc
	V8_SLOT .L\kname\()_done, v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20, slc
	V8_SLOT .L\kname\()_done, v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29, slc
	s_branch           .L\kname\()_loop

.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 53
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode \wgp_mode
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
.endm

DEFINE_V9_KERNEL gemv_q4_split_v9a,  4, 11, 8192, 1
DEFINE_V9_KERNEL gemv_q4_split_v9b,  2,  9, 2048, 1
// Kernels 14 & 15 (v10 WG-shape/occupancy sweep on top of v9b):
//   - gemv_q4_split_v10a: 2 waves / 64 threads, WGP mode (4 WGs/WGP = 2 WGs/CU = 4 waves/CU)
//   - gemv_q4_split_v10d: 4 waves / 128 threads, CU mode (2 WGs/CU = 4 WGs/WGP = 8 waves/CU)
//   - v10b (4w R=1) and v10c (4w R=4) reuse gemv_q4_split_v9b with R=1 and R=4.
DEFINE_V9_KERNEL gemv_q4_split_v10a, 1,  8, 1024, 1
DEFINE_V9_KERNEL gemv_q4_split_v10d, 2,  9, 2048, 0
// Kernel 16 (v11 CU-mode shape check around v10d):
//   - gemv_q4_split_v11a: 8 waves / 256 threads, CU mode (2 WGs/CU = 16 waves/CU)
//   - v11b (4w R=1 CU mode) reuses gemv_q4_split_v10d with R=1.
DEFINE_V9_KERNEL gemv_q4_split_v11a, 3, 10, 4096, 0

// ============================================================================
// Kernels 17 & 18: gemv_q4_split_v12a (4-slot / 3-ahead, 62 VGPRs) and
//                  gemv_q4_split_v12b (2-slot / 1-ahead, 44 VGPRs)
//
// ONE change on top of v10d_4w_r2_cu (4 waves/128 thr, R=2, CU mode WGP_MODE=0,
// slc streaming weights/scales, 32 KiB XOR-swizzled fp32 LDS x):
//   - Pipeline depth sweep: 4-slot (vmcnt(9)) and 2-slot (vmcnt(3)) vs v10d 3-slot (vmcnt(6)).
//   - v12a: 62 VGPRs -> 72-VGPR granule (same tier as v10d), 2 WGs/CU = 8 waves/CU (LDS-capped).
//   - v12b: 44 VGPRs -> 48-VGPR granule,                     2 WGs/CU = 8 waves/CU (LDS-capped).
// ============================================================================

.macro V12_LOAD_X_PAIR tmp, dstA_lo, dstA_hi, dstB_lo, dstB_hi, j0_off, j1_off
.if \j0_off == 0
	ds_load_b128       v[\dstA_lo:\dstA_hi], v3
.else
	v_xor_b32_e32      \tmp, \j0_off, v3
	ds_load_b128       v[\dstA_lo:\dstA_hi], \tmp
.endif
	v_xor_b32_e32      \tmp, \j1_off, v3
	ds_load_b128       v[\dstB_lo:\dstB_hi], \tmp
.endm

.macro V12_SLOT done_lbl, depth, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc, qa_lo, qa_hi, qb_lo, qb_hi, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, xal, xam, xah, xahi, xbl, xbm, xbh, xbhi, acc, dotq, sumx, tmp, scf, xbase
.if \depth == 5
	s_cmp_eq_u32       s17, 4
	s_cbranch_scc1     .Lv12_vw12_\@
	s_cmp_eq_u32       s17, 3
	s_cbranch_scc1     .Lv12_vw9_\@
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv12_vw6_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv12_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv12_vwd_\@
.Lv12_vw12_\@:
	s_waitcnt          vmcnt(12)
	s_branch           .Lv12_vwd_\@
.Lv12_vw9_\@:
	s_waitcnt          vmcnt(9)
	s_branch           .Lv12_vwd_\@
.Lv12_vw6_\@:
	s_waitcnt          vmcnt(6)
	s_branch           .Lv12_vwd_\@
.Lv12_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv12_vwd_\@:
.elseif \depth == 4
	s_cmp_eq_u32       s17, 3
	s_cbranch_scc1     .Lv12_vw9_\@
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv12_vw6_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv12_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv12_vwd_\@
.Lv12_vw9_\@:
	s_waitcnt          vmcnt(9)
	s_branch           .Lv12_vwd_\@
.Lv12_vw6_\@:
	s_waitcnt          vmcnt(6)
	s_branch           .Lv12_vwd_\@
.Lv12_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv12_vwd_\@:
.else
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv12_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv12_vwd_\@
.Lv12_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv12_vwd_\@:
.endif
	s_waitcnt          lgkmcnt(0)

	// Block 0 (2*l)
	v_mov_b32_e32      \dotq, 0
	v_mov_b32_e32      \sumx, 0

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qa0, \xa0, \xa1, \xa2, \xa3, \xa4, \xa5, \xa6, \xa7
	V12_LOAD_X_PAIR    \tmp, \xal, \xam, \xah, \xahi, 64, 80

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qa1, \xb0, \xb1, \xb2, \xb3, \xb4, \xb5, \xb6, \xb7
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    \tmp, \xbl, \xbm, \xbh, \xbhi, 96, 112

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qa2, \xa0, \xa1, \xa2, \xa3, \xa4, \xa5, \xa6, \xa7

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    \tmp, \xal, \xam, \xah, \xahi, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qa3, \xb0, \xb1, \xb2, \xb3, \xb4, \xb5, \xb6, \xb7
	v_cvt_f32_f16_e32  \scf, \sc\().l
	v_fma_f32          \dotq, s16, \sumx, \dotq
	v_fma_f32          \acc, \scf, \dotq, \acc

	V12_LOAD_X_PAIR    \tmp, \xbl, \xbm, \xbh, \xbhi, 32, 48
	s_waitcnt          lgkmcnt(0)

	// Block 1 (2*l + 1)
	v_mov_b32_e32      \dotq, 0
	v_mov_b32_e32      \sumx, 0

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qb0, \xa0, \xa1, \xa2, \xa3, \xa4, \xa5, \xa6, \xa7
	V12_LOAD_X_PAIR    \tmp, \xal, \xam, \xah, \xahi, 64, 80

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qb1, \xb0, \xb1, \xb2, \xb3, \xb4, \xb5, \xb6, \xb7
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    \tmp, \xbl, \xbm, \xbh, \xbhi, 96, 112

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qb2, \xa0, \xa1, \xa2, \xa3, \xa4, \xa5, \xa6, \xa7

	s_cmp_eq_u32       s19, 1
	s_cbranch_scc1     .Lv12_rst_x_\@
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	s_branch           .Lv12_pf_x0_\@
.Lv12_rst_x_\@:
	v_mov_b32_e32      v3, \xbase
.Lv12_pf_x0_\@:
	s_cmp_gt_u32       s14, 1
	s_cbranch_scc0     .Lv12_last_w3_\@
	V12_LOAD_X_PAIR    \tmp, \xal, \xam, \xah, \xahi, 0, 16
	s_waitcnt          lgkmcnt(2)
	s_branch           .Lv12_do_w3_\@
.Lv12_last_w3_\@:
	s_waitcnt          lgkmcnt(0)
.Lv12_do_w3_\@:
	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qb3, \xb0, \xb1, \xb2, \xb3, \xb4, \xb5, \xb6, \xb7
	v_cvt_f32_f16_e32  \scf, \sc\().h
	v_fma_f32          \dotq, s16, \sumx, \dotq
	v_fma_f32          \acc, \scf, \dotq, \acc

	s_sub_u32          s14, s14, 1
	s_sub_u32          s19, s19, 1
	s_cmp_eq_u32       s19, 0
	s_cbranch_scc0     .Lv12_no_row_end_\@

	ds_swizzle_b32     \tmp, \acc offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      \acc, \acc, \tmp

	ds_swizzle_b32     \tmp, \acc offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      \acc, \acc, \tmp

	ds_swizzle_b32     \tmp, \acc offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      \acc, \acc, \tmp

	ds_swizzle_b32     \tmp, \acc offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      \acc, \acc, \tmp

	ds_swizzle_b32     \tmp, \acc offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      \acc, \acc, \tmp

	s_mov_b32          s22, exec_lo
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv12_skip_st_\@
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      \tmp, s18
	global_store_b32   \tmp, \acc, s[10:11]
.Lv12_skip_st_\@:
	s_mov_b32          exec_lo, s22
	s_add_u32          s3, s3, 1
	v_mov_b32_e32      \acc, 0
	s_mov_b32          s19, s20

.Lv12_no_row_end_\@:
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     \done_lbl

	V12_LOAD_X_PAIR    \tmp, \xbl, \xbm, \xbh, \xbhi, 32, 48

	s_cmp_gt_u32       s15, 0
	s_cbranch_scc0     .Lv12_drain_\@
	global_load_b128   v[\qa_lo:\qa_hi], v1, s[4:5] slc
	global_load_b128   v[\qb_lo:\qb_hi], v1, s[4:5] offset:16 slc
	global_load_b32    \sc,              v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2
	s_sub_u32          s15, s15, 1
	s_branch           .Lv12_pf_done_\@
.Lv12_drain_\@:
	s_sub_u32          s17, s17, 1
.Lv12_pf_done_\@:
.endm

// ---- Kernel 17: gemv_q4_split_v12a (4-slot / 3-ahead, 62 VGPRs, CU mode) ----
	.text
	.protected gemv_q4_split_v12a
	.globl     gemv_q4_split_v12a
	.p2align   8
	.type      gemv_q4_split_v12a,@function
gemv_q4_split_v12a:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	s_mul_i32          s3, s3, s21

	s_lshr_b32         s14, s12, 9
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv12a_done

.Lv12a_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v59, 10, v1
	v_xor_b32_e32      v2, v2, v59
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 2048, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv12a_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59
	v_mov_b32_e32      v61, v3

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 4
	s_cbranch_scc1     .Lv12a_done

	// 4-slot prologue (12 VMEM slc loads in flight)
	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[22:25], v1, s[4:5] slc
	global_load_b128   v[26:29], v1, s[4:5] offset:16 slc
	global_load_b32    v30,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[31:34], v1, s[4:5] slc
	global_load_b128   v[35:38], v1, s[4:5] offset:16 slc
	global_load_b32    v39,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	s_sub_u32          s15, s14, 4
	s_mov_b32          s17, 3

.Lv12a_loop:
	V12_SLOT .Lv12a_done, 4, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, 40, 43, 44, 47, 48, 51, 52, 55, v56, v57, v58, v59, v60, v61
	V12_SLOT .Lv12a_done, 4, v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, 40, 43, 44, 47, 48, 51, 52, 55, v56, v57, v58, v59, v60, v61
	V12_SLOT .Lv12a_done, 4, v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, 40, 43, 44, 47, 48, 51, 52, 55, v56, v57, v58, v59, v60, v61
	V12_SLOT .Lv12a_done, 4, v31, v32, v33, v34, v35, v36, v37, v38, v39, 31, 34, 35, 38, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, 40, 43, 44, 47, 48, 51, 52, 55, v56, v57, v58, v59, v60, v61
	s_branch           .Lv12a_loop

.Lv12a_done:
	s_endpgm
.Lv12a_end:
	.size gemv_q4_split_v12a, .Lv12a_end - gemv_q4_split_v12a

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v12a
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 62
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// ---- Kernel 18: gemv_q4_split_v12b (2-slot / 1-ahead, 44 VGPRs, CU mode) ----
	.text
	.protected gemv_q4_split_v12b
	.globl     gemv_q4_split_v12b
	.p2align   8
	.type      gemv_q4_split_v12b,@function
gemv_q4_split_v12b:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	s_mul_i32          s3, s3, s21

	s_lshr_b32         s14, s12, 9
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv12b_done

.Lv12b_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v41, 10, v1
	v_xor_b32_e32      v2, v2, v41
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 2048, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv12b_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v41, 7, v3
	v_lshrrev_b32_e32  v42, 10, v3
	v_xor_b32_e32      v41, v41, v42
	v_and_b32_e32      v41, 7, v41
	v_lshlrev_b32_e32  v41, 4, v41
	v_or_b32_e32       v3, v3, v41
	v_mov_b32_e32      v43, v3

	v_mov_b32_e32      v38, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 2
	s_cbranch_scc1     .Lv12b_done

	// 2-slot prologue (6 VMEM slc loads in flight)
	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	V12_LOAD_X_PAIR    v41, 22, 25, 26, 29, 0, 16
	V12_LOAD_X_PAIR    v41, 30, 33, 34, 37, 32, 48

	s_sub_u32          s15, s14, 2
	s_mov_b32          s17, 1

.Lv12b_loop:
	V12_SLOT .Lv12b_done, 2, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, 22, 25, 26, 29, 30, 33, 34, 37, v38, v39, v40, v41, v42, v43
	V12_SLOT .Lv12b_done, 2, v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, 22, 25, 26, 29, 30, 33, 34, 37, v38, v39, v40, v41, v42, v43
	s_branch           .Lv12b_loop

.Lv12b_done:
	s_endpgm
.Lv12b_end:
	.size gemv_q4_split_v12b, .Lv12b_end - gemv_q4_split_v12b

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v12b
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 44
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// ============================================================================
// Kernel 19: bw_read_cu_deep
//   Raw LPDDR5X read ceiling probe with CU mode (WGP_MODE=0) + slc +
//   continuous 6-deep rolling b128 pipeline (vmcnt(5), zero vmcnt(0) bubbles
//   in steady state). 32 VGPRs (48-VGPR granule), 12 SGPRs, 0 LDS.
// ============================================================================
.macro BW_DEEP_STEP r0, r1, r2, r3
	s_waitcnt          vmcnt(5)
	v_add_f32_e32      v4, v4, v\r0
	v_add_f32_e32      v5, v5, v\r1
	v_add_f32_e32      v6, v6, v\r2
	v_add_f32_e32      v7, v7, v\r3
	global_load_b128   v[\r0:\r3], v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo
.endm

	.text
	.protected bw_read_cu_deep
	.globl     bw_read_cu_deep
	.p2align   8
	.type      bw_read_cu_deep,@function
bw_read_cu_deep:
	s_load_b128        s[4:7], s[0:1], 0x0
	s_load_b64         s[8:9], s[0:1], 0x10

	v_lshl_add_u32     v1, s2, 8, v0

	v_mov_b32_e32      v4, 0
	v_mov_b32_e32      v5, 0
	v_mov_b32_e32      v6, 0
	v_mov_b32_e32      v7, 0

	v_mov_b32_e32      v2, v1
	v_mov_b32_e32      v3, 0
	v_lshlrev_b64      v[2:3], 4, v[2:3]

	s_waitcnt          lgkmcnt(0)

	v_add_co_u32       v2, vcc_lo, s4, v2
	v_add_co_ci_u32_e64 v3, null, s5, v3, vcc_lo

	// total_steps = iters * 4 -> s10
	s_lshl_b32         s10, s8, 2
	s_cmp_lt_u32       s10, 6
	s_cbranch_scc1     .Lbwd_rem_check

	// Prologue: 6 b128 slc loads in flight (v[8:11] .. v[28:31])
	global_load_b128   v[8:11],  v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[12:15], v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[16:19], v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[20:23], v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[24:27], v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	global_load_b128   v[28:31], v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	s_sub_u32          s10, s10, 6
	s_cmp_lt_u32       s10, 6
	s_cbranch_scc1     .Lbwd_drain6

.Lbwd_loop:
	BW_DEEP_STEP       8,  9,  10, 11
	BW_DEEP_STEP       12, 13, 14, 15
	BW_DEEP_STEP       16, 17, 18, 19
	BW_DEEP_STEP       20, 21, 22, 23
	BW_DEEP_STEP       24, 25, 26, 27
	BW_DEEP_STEP       28, 29, 30, 31
	s_sub_u32          s10, s10, 6
	s_cmp_ge_u32       s10, 6
	s_cbranch_scc1     .Lbwd_loop

.Lbwd_drain6:
	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31

.Lbwd_rem_check:
	s_cmp_eq_u32       s10, 0
	s_cbranch_scc1     .Lbwd_epilogue
.Lbwd_rem_loop:
	global_load_b128   v[8:11], v[2:3], off slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo
	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	s_sub_u32          s10, s10, 1
	s_cmp_gt_u32       s10, 0
	s_cbranch_scc1     .Lbwd_rem_loop

.Lbwd_epilogue:
	v_add_f32_e32      v4, v4, v5
	v_add_f32_e32      v6, v6, v7
	v_add_f32_e32      v4, v4, v6
	v_lshlrev_b32_e32  v1, 2, v1
	global_store_b32   v1, v4, s[6:7]
	s_endpgm
.Lbwd_end:
	.size bw_read_cu_deep, .Lbwd_end - bw_read_cu_deep

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel bw_read_cu_deep
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 24
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 32
		.amdhsa_next_free_sgpr 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// ============================================================================
// Kernel 20: gemv_q4_split_v13a (5-slot / 4-ahead on v12a, 71 VGPRs)
//   4 waves / 128 thr, R=2, CU mode (WGP_MODE=0), slc weights/scales,
//   32 KiB XOR-swizzled fp32 LDS x.
//   VGPRs: 4 (idx) + 5*9 (slots v4..v48) + 16 (x v49..v64) + 6 (acc/tmp v65..v70)
//        = 71 VGPRs -> fits in the 72-VGPR granule (same tier as v10d/v12a),
//          2 WGs/CU = 8 waves/CU (LDS-capped).
// ============================================================================
	.text
	.protected gemv_q4_split_v13a
	.globl     gemv_q4_split_v13a
	.p2align   8
	.type      gemv_q4_split_v13a,@function
gemv_q4_split_v13a:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	s_mul_i32          s3, s3, s21

	s_lshr_b32         s14, s12, 9
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv13a_done

.Lv13a_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v68, 10, v1
	v_xor_b32_e32      v2, v2, v68
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 2048, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv13a_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v68, 7, v3
	v_lshrrev_b32_e32  v69, 10, v3
	v_xor_b32_e32      v68, v68, v69
	v_and_b32_e32      v68, 7, v68
	v_lshlrev_b32_e32  v68, 4, v68
	v_or_b32_e32       v3, v3, v68
	v_mov_b32_e32      v70, v3

	v_mov_b32_e32      v65, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 5
	s_cbranch_scc1     .Lv13a_done

	// 5-slot prologue (15 VMEM slc loads in flight: row 0 chunks 0..3 + row 1 chunk 0)
	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[22:25], v1, s[4:5] slc
	global_load_b128   v[26:29], v1, s[4:5] offset:16 slc
	global_load_b32    v30,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[31:34], v1, s[4:5] slc
	global_load_b128   v[35:38], v1, s[4:5] offset:16 slc
	global_load_b32    v39,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[40:43], v1, s[4:5] slc
	global_load_b128   v[44:47], v1, s[4:5] offset:16 slc
	global_load_b32    v48,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	V12_LOAD_X_PAIR    v68, 49, 52, 53, 56, 0, 16
	V12_LOAD_X_PAIR    v68, 57, 60, 61, 64, 32, 48

	s_sub_u32          s15, s14, 5
	s_mov_b32          s17, 4

.Lv13a_loop:
	V12_SLOT .Lv13a_done, 5, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, 49, 52, 53, 56, 57, 60, 61, 64, v65, v66, v67, v68, v69, v70
	V12_SLOT .Lv13a_done, 5, v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, 49, 52, 53, 56, 57, 60, 61, 64, v65, v66, v67, v68, v69, v70
	V12_SLOT .Lv13a_done, 5, v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, 49, 52, 53, 56, 57, 60, 61, 64, v65, v66, v67, v68, v69, v70
	V12_SLOT .Lv13a_done, 5, v31, v32, v33, v34, v35, v36, v37, v38, v39, 31, 34, 35, 38, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, 49, 52, 53, 56, 57, 60, 61, 64, v65, v66, v67, v68, v69, v70
	V12_SLOT .Lv13a_done, 5, v40, v41, v42, v43, v44, v45, v46, v47, v48, 40, 43, 44, 47, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, 49, 52, 53, 56, 57, 60, 61, 64, v65, v66, v67, v68, v69, v70
	s_branch           .Lv13a_loop

.Lv13a_done:
	s_endpgm
.Lv13a_end:
	.size gemv_q4_split_v13a, .Lv13a_end - gemv_q4_split_v13a

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v13a
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 71
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// ============================================================================
// Kernel 21: gemv_q4_split_v14 (persistent grid on top of v12a_pipe4)
//
// ONE change on top of v12a_pipe4 (4w/128 thr, CU mode WGP_MODE=0, slc,
// 4-slot / 3-ahead vmcnt(9), 32 KiB XOR-swizzled fp32 LDS x, 62 VGPRs, 24 SGPRs):
//   - Persistent grid: fill LDS x ONCE per WG, then each wave walks rows
//     row = global_wave_id + k * total_waves (total_waves passed in kernarg R)
//     while keeping the 4-slot slc pipeline running continuously across rows
//     with zero bubbles until the wave's final row.
//   - Launched at 80 WGs (2 WGs/CU x 40 CUs, 320 waves) and 160 WGs (640 waves).
//   - 62 VGPRs -> 72-VGPR granule, 2 WGs/CU = 8 waves/CU (LDS-capped).
// ============================================================================
.macro V14_SLOT done_lbl, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc, qa_lo, qa_hi, qb_lo, qb_hi
	s_cmp_eq_u32       s17, 3
	s_cbranch_scc1     .Lv14_vw9_\@
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv14_vw6_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv14_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv14_vwd_\@
.Lv14_vw9_\@:
	s_waitcnt          vmcnt(9)
	s_branch           .Lv14_vwd_\@
.Lv14_vw6_\@:
	s_waitcnt          vmcnt(6)
	s_branch           .Lv14_vwd_\@
.Lv14_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv14_vwd_\@:
	s_waitcnt          lgkmcnt(0)

	// Block 0 (2*l)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 64, 80

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 96, 112

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa2, v40, v41, v42, v43, v44, v45, v46, v47

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().l
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48
	s_waitcnt          lgkmcnt(0)

	// Block 1 (2*l + 1)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 64, 80

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 96, 112

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb2, v40, v41, v42, v43, v44, v45, v46, v47

	s_cmp_eq_u32       s19, 1
	s_cbranch_scc1     .Lv14_rst_x_\@
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	s_branch           .Lv14_pf_x0_\@
.Lv14_rst_x_\@:
	v_mov_b32_e32      v3, v61
.Lv14_pf_x0_\@:
	s_cmp_gt_u32       s17, 0
	s_cbranch_scc0     .Lv14_last_w3_\@
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)
	s_branch           .Lv14_do_w3_\@
.Lv14_last_w3_\@:
	s_waitcnt          lgkmcnt(0)
.Lv14_do_w3_\@:
	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().h
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

	s_sub_u32          s19, s19, 1
	s_cmp_eq_u32       s19, 0
	s_cbranch_scc0     .Lv14_no_row_end_\@

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	s_mov_b32          s22, exec_lo
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv14_skip_st_\@
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.Lv14_skip_st_\@:
	s_mov_b32          exec_lo, s22
	s_add_u32          s3, s3, s21
	v_mov_b32_e32      v56, 0
	s_mov_b32          s19, s20

.Lv14_no_row_end_\@:
	s_cmp_eq_u32       s17, 0
	s_cbranch_scc1     \done_lbl

	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	s_cmp_lt_u32       s14, s13
	s_cbranch_scc0     .Lv14_drain_\@
	global_load_b128   v[\qa_lo:\qa_hi], v1, s[4:5] slc
	global_load_b128   v[\qb_lo:\qb_hi], v1, s[4:5] offset:16 slc
	global_load_b32    \sc,              v2, s[6:7] slc
	s_sub_u32          s15, s15, 1
	s_cmp_eq_u32       s15, 0
	s_cbranch_scc1     .Lv14_wrap_pf_\@
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2
	s_branch           .Lv14_pf_done_\@
.Lv14_wrap_pf_\@:
	v_and_b32_e32      v1, 1023, v1
	v_and_b32_e32      v2, 127,  v2
	s_add_u32          s4, s4, s8
	s_addc_u32         s5, s5, 0
	s_add_u32          s6, s6, s9
	s_addc_u32         s7, s7, 0
	s_add_u32          s14, s14, s21
	s_mov_b32          s15, s20
	s_branch           .Lv14_pf_done_\@
.Lv14_drain_\@:
	s_sub_u32          s17, s17, 1
.Lv14_pf_done_\@:
.endm

	.text
	.protected gemv_q4_split_v14
	.globl     gemv_q4_split_v14
	.p2align   8
	.type      gemv_q4_split_v14,@function
gemv_q4_split_v14:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	// row0 = global_wave_id = wg_id * 4 + wave_in_wg
	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	// Fill 32 KiB LDS x ONCE per workgroup (all waves participate before barrier)
	s_lshr_b32         s14, s12, 9
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv14_done

.Lv14_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v59, 10, v1
	v_xor_b32_e32      v2, v2, v59
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 2048, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv14_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59
	v_mov_b32_e32      v61, v3

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	// Advance qs/scales base pointers to row0, and reuse s8/s9 for grid-stride row step
	s_lshr_b32         s14, s12, 1
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18
	s_mul_i32          s8, s21, s14

	s_lshr_b32         s14, s12, 4
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s6, s6, s17
	s_addc_u32         s7, s7, s18
	s_mul_i32          s9, s21, s14

	s_waitcnt          lgkmcnt(0)
	s_barrier

	// Early exit for idle waves when total_waves > M (e.g. 160 WGs in smoke M=512)
	s_cmp_ge_u32       s3, s13
	s_cbranch_scc1     .Lv14_done

	s_lshr_b32         s20, s12, 11
	s_cmp_lt_u32       s20, 4
	s_cbranch_scc1     .Lv14_done

	s_mov_b32          s19, s20
	s_mov_b32          s14, s3
	s_mov_b32          s15, s20

	// 4-slot prologue (chunks 0..3 of row0; 12 VMEM slc loads in flight)
	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[22:25], v1, s[4:5] slc
	global_load_b128   v[26:29], v1, s[4:5] offset:16 slc
	global_load_b32    v30,      v2, s[6:7] slc
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2

	global_load_b128   v[31:34], v1, s[4:5] slc
	global_load_b128   v[35:38], v1, s[4:5] offset:16 slc
	global_load_b32    v39,      v2, s[6:7] slc
	s_sub_u32          s15, s15, 4
	s_cmp_eq_u32       s15, 0
	s_cbranch_scc1     .Lv14_pro_wrap
	v_add_nc_u32_e32   v1, 1024, v1
	v_add_nc_u32_e32   v2, 128,  v2
	s_branch           .Lv14_pro_done
.Lv14_pro_wrap:
	v_and_b32_e32      v1, 1023, v1
	v_and_b32_e32      v2, 127,  v2
	s_add_u32          s4, s4, s8
	s_addc_u32         s5, s5, 0
	s_add_u32          s6, s6, s9
	s_addc_u32         s7, s7, 0
	s_add_u32          s14, s14, s21
	s_mov_b32          s15, s20
.Lv14_pro_done:

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	s_mov_b32          s17, 3

.Lv14_loop:
	V14_SLOT .Lv14_done, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11
	V14_SLOT .Lv14_done, v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20
	V14_SLOT .Lv14_done, v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29
	V14_SLOT .Lv14_done, v31, v32, v33, v34, v35, v36, v37, v38, v39, 31, 34, 35, 38
	s_branch           .Lv14_loop

.Lv14_done:
	s_endpgm
.Lv14_end:
	.size gemv_q4_split_v14, .Lv14_end - gemv_q4_split_v14

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v14
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 62
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// ============================================================================
// Kernel 22: gemv_q4_split_v15 (repacked single-stream layout on top of v12a)
//
// ONE change on top of v12a_pipe4 (4w/128 thr, R=2, CU mode WGP_MODE=0, slc,
// 4-slot / 3-ahead vmcnt(9), 32 KiB XOR-swizzled fp32 LDS x, 62 VGPRs, 24 SGPRs):
//   - Repacked weight layout: per row, per 64-block group (2048 elements),
//     [1024 B qs][128 B fp16 scales] stored contiguously (1152 B = 9 x 128 B,
//     exact 4.5 bpw, zero padding).
//   - Single base pointer s[4:5] (packed buffer); scales load at offset:1024
//     from the same group; v1 and v2 both stride by 1152 B/iter across rows.
// ============================================================================
.macro V15_SLOT done_lbl, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc, qa_lo, qa_hi, qb_lo, qb_hi
	s_cmp_eq_u32       s17, 3
	s_cbranch_scc1     .Lv15_vw9_\@
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv15_vw6_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv15_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv15_vwd_\@
.Lv15_vw9_\@:
	s_waitcnt          vmcnt(9)
	s_branch           .Lv15_vwd_\@
.Lv15_vw6_\@:
	s_waitcnt          vmcnt(6)
	s_branch           .Lv15_vwd_\@
.Lv15_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv15_vwd_\@:
	s_waitcnt          lgkmcnt(0)

	// Block 0 (2*l)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 64, 80

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 96, 112

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa2, v40, v41, v42, v43, v44, v45, v46, v47

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().l
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48
	s_waitcnt          lgkmcnt(0)

	// Block 1 (2*l + 1)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 64, 80

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 96, 112

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb2, v40, v41, v42, v43, v44, v45, v46, v47

	s_cmp_eq_u32       s19, 1
	s_cbranch_scc1     .Lv15_rst_x_\@
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	s_branch           .Lv15_pf_x0_\@
.Lv15_rst_x_\@:
	v_mov_b32_e32      v3, v61
.Lv15_pf_x0_\@:
	s_cmp_gt_u32       s14, 1
	s_cbranch_scc0     .Lv15_last_w3_\@
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)
	s_branch           .Lv15_do_w3_\@
.Lv15_last_w3_\@:
	s_waitcnt          lgkmcnt(0)
.Lv15_do_w3_\@:
	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().h
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

	s_sub_u32          s14, s14, 1
	s_sub_u32          s19, s19, 1
	s_cmp_eq_u32       s19, 0
	s_cbranch_scc0     .Lv15_no_row_end_\@

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	s_mov_b32          s22, exec_lo
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv15_skip_st_\@
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.Lv15_skip_st_\@:
	s_mov_b32          exec_lo, s22
	s_add_u32          s3, s3, 1
	v_mov_b32_e32      v56, 0
	s_mov_b32          s19, s20

.Lv15_no_row_end_\@:
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     \done_lbl

	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	s_cmp_gt_u32       s15, 0
	s_cbranch_scc0     .Lv15_drain_\@
	global_load_b128   v[\qa_lo:\qa_hi], v1, s[4:5] slc
	global_load_b128   v[\qb_lo:\qb_hi], v1, s[4:5] offset:16 slc
	global_load_b32    \sc,              v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2
	s_sub_u32          s15, s15, 1
	s_branch           .Lv15_pf_done_\@
.Lv15_drain_\@:
	s_sub_u32          s17, s17, 1
.Lv15_pf_done_\@:
.endm

	.text
	.protected gemv_q4_split_v15
	.globl     gemv_q4_split_v15
	.p2align   8
	.type      gemv_q4_split_v15,@function
gemv_q4_split_v15:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	s_mul_i32          s3, s3, s21

	s_lshr_b32         s14, s12, 9
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv15_done

.Lv15_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v59, 10, v1
	v_xor_b32_e32      v2, v2, v59
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 2048, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv15_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59
	v_mov_b32_e32      v61, v3

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	// Single packed stream: row_bytes = (K >> 1) + (K >> 4) = K * 9 / 16
	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 4
	s_cbranch_scc1     .Lv15_done

	// 4-slot prologue: each group is [1024 B qs][128 B scales] = 1152 B contiguous
	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[22:25], v1, s[4:5] slc
	global_load_b128   v[26:29], v1, s[4:5] offset:16 slc
	global_load_b32    v30,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[31:34], v1, s[4:5] slc
	global_load_b128   v[35:38], v1, s[4:5] offset:16 slc
	global_load_b32    v39,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	s_sub_u32          s15, s14, 4
	s_mov_b32          s17, 3

.Lv15_loop:
	V15_SLOT .Lv15_done, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11
	V15_SLOT .Lv15_done, v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20
	V15_SLOT .Lv15_done, v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29
	V15_SLOT .Lv15_done, v31, v32, v33, v34, v35, v36, v37, v38, v39, 31, 34, 35, 38
	s_branch           .Lv15_loop

.Lv15_done:
	s_endpgm
.Lv15_end:
	.size gemv_q4_split_v15, .Lv15_end - gemv_q4_split_v15

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v15
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 62
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// ============================================================================
// Kernels 23 & 24: gemv_q4_split_v16a (3-slot / 2-ahead, 53 VGPRs) and
//                  gemv_q4_split_v16b (5-slot / 4-ahead, 71 VGPRs)
//
// ONE change on top of v15_repack (single-stream 1152 B [1024 B qs][128 B scales],
// 4w/128 thr, R=2, CU mode WGP_MODE=0, slc, 32 KiB XOR-swizzled fp32 LDS x):
//   - Pipeline depth re-tune on single-stream layout:
//     v16a: 3-slot (vmcnt(6)), 53 VGPRs -> 72-VGPR granule, 2 WGs/CU = 8 waves/CU
//     v16b: 5-slot (vmcnt(12)), 71 VGPRs -> 72-VGPR granule, 2 WGs/CU = 8 waves/CU
// ============================================================================
.macro V16_SLOT done_lbl, depth, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc, qa_lo, qa_hi, qb_lo, qb_hi, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, xal, xam, xah, xahi, xbl, xbm, xbh, xbhi, acc, dotq, sumx, tmp, scf, xbase
.if \depth == 5
	s_cmp_eq_u32       s17, 4
	s_cbranch_scc1     .Lv16_vw12_\@
	s_cmp_eq_u32       s17, 3
	s_cbranch_scc1     .Lv16_vw9_\@
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv16_vw6_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv16_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv16_vwd_\@
.Lv16_vw12_\@:
	s_waitcnt          vmcnt(12)
	s_branch           .Lv16_vwd_\@
.Lv16_vw9_\@:
	s_waitcnt          vmcnt(9)
	s_branch           .Lv16_vwd_\@
.Lv16_vw6_\@:
	s_waitcnt          vmcnt(6)
	s_branch           .Lv16_vwd_\@
.Lv16_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv16_vwd_\@:
.else
	s_cmp_eq_u32       s17, 2
	s_cbranch_scc1     .Lv16_vw6_\@
	s_cmp_eq_u32       s17, 1
	s_cbranch_scc1     .Lv16_vw3_\@
	s_waitcnt          vmcnt(0)
	s_branch           .Lv16_vwd_\@
.Lv16_vw6_\@:
	s_waitcnt          vmcnt(6)
	s_branch           .Lv16_vwd_\@
.Lv16_vw3_\@:
	s_waitcnt          vmcnt(3)
.Lv16_vwd_\@:
.endif
	s_waitcnt          lgkmcnt(0)

	// Block 0 (2*l)
	v_mov_b32_e32      \dotq, 0
	v_mov_b32_e32      \sumx, 0

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qa0, \xa0, \xa1, \xa2, \xa3, \xa4, \xa5, \xa6, \xa7
	V12_LOAD_X_PAIR    \tmp, \xal, \xam, \xah, \xahi, 64, 80

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qa1, \xb0, \xb1, \xb2, \xb3, \xb4, \xb5, \xb6, \xb7
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    \tmp, \xbl, \xbm, \xbh, \xbhi, 96, 112

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qa2, \xa0, \xa1, \xa2, \xa3, \xa4, \xa5, \xa6, \xa7

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    \tmp, \xal, \xam, \xah, \xahi, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qa3, \xb0, \xb1, \xb2, \xb3, \xb4, \xb5, \xb6, \xb7
	v_cvt_f32_f16_e32  \scf, \sc\().l
	v_fma_f32          \dotq, s16, \sumx, \dotq
	v_fma_f32          \acc, \scf, \dotq, \acc

	V12_LOAD_X_PAIR    \tmp, \xbl, \xbm, \xbh, \xbhi, 32, 48
	s_waitcnt          lgkmcnt(0)

	// Block 1 (2*l + 1)
	v_mov_b32_e32      \dotq, 0
	v_mov_b32_e32      \sumx, 0

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qb0, \xa0, \xa1, \xa2, \xa3, \xa4, \xa5, \xa6, \xa7
	V12_LOAD_X_PAIR    \tmp, \xal, \xam, \xah, \xahi, 64, 80

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qb1, \xb0, \xb1, \xb2, \xb3, \xb4, \xb5, \xb6, \xb7
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    \tmp, \xbl, \xbm, \xbh, \xbhi, 96, 112

	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qb2, \xa0, \xa1, \xa2, \xa3, \xa4, \xa5, \xa6, \xa7

	s_cmp_eq_u32       s19, 1
	s_cbranch_scc1     .Lv16_rst_x_\@
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	s_branch           .Lv16_pf_x0_\@
.Lv16_rst_x_\@:
	v_mov_b32_e32      v3, \xbase
.Lv16_pf_x0_\@:
	s_cmp_gt_u32       s14, 1
	s_cbranch_scc0     .Lv16_last_w3_\@
	V12_LOAD_X_PAIR    \tmp, \xal, \xam, \xah, \xahi, 0, 16
	s_waitcnt          lgkmcnt(2)
	s_branch           .Lv16_do_w3_\@
.Lv16_last_w3_\@:
	s_waitcnt          lgkmcnt(0)
.Lv16_do_w3_\@:
	Q4_ACCUM_WORD_REGS \dotq, \sumx, \tmp, \qb3, \xb0, \xb1, \xb2, \xb3, \xb4, \xb5, \xb6, \xb7
	v_cvt_f32_f16_e32  \scf, \sc\().h
	v_fma_f32          \dotq, s16, \sumx, \dotq
	v_fma_f32          \acc, \scf, \dotq, \acc

	s_sub_u32          s14, s14, 1
	s_sub_u32          s19, s19, 1
	s_cmp_eq_u32       s19, 0
	s_cbranch_scc0     .Lv16_no_row_end_\@

	ds_swizzle_b32     \tmp, \acc offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      \acc, \acc, \tmp

	ds_swizzle_b32     \tmp, \acc offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      \acc, \acc, \tmp

	ds_swizzle_b32     \tmp, \acc offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      \acc, \acc, \tmp

	ds_swizzle_b32     \tmp, \acc offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      \acc, \acc, \tmp

	ds_swizzle_b32     \tmp, \acc offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      \acc, \acc, \tmp

	s_mov_b32          s22, exec_lo
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv16_skip_st_\@
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      \tmp, s18
	global_store_b32   \tmp, \acc, s[10:11]
.Lv16_skip_st_\@:
	s_mov_b32          exec_lo, s22
	s_add_u32          s3, s3, 1
	v_mov_b32_e32      \acc, 0
	s_mov_b32          s19, s20

.Lv16_no_row_end_\@:
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     \done_lbl

	V12_LOAD_X_PAIR    \tmp, \xbl, \xbm, \xbh, \xbhi, 32, 48

	s_cmp_gt_u32       s15, 0
	s_cbranch_scc0     .Lv16_drain_\@
	global_load_b128   v[\qa_lo:\qa_hi], v1, s[4:5] slc
	global_load_b128   v[\qb_lo:\qb_hi], v1, s[4:5] offset:16 slc
	global_load_b32    \sc,              v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2
	s_sub_u32          s15, s15, 1
	s_branch           .Lv16_pf_done_\@
.Lv16_drain_\@:
	s_sub_u32          s17, s17, 1
.Lv16_pf_done_\@:
.endm

// ---- Kernel 23: gemv_q4_split_v16a (3-slot / 2-ahead on v15, 53 VGPRs) ----
	.text
	.protected gemv_q4_split_v16a
	.globl     gemv_q4_split_v16a
	.p2align   8
	.type      gemv_q4_split_v16a,@function
gemv_q4_split_v16a:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	s_mul_i32          s3, s3, s21

	s_lshr_b32         s14, s12, 9
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv16a_done

.Lv16a_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v50, 10, v1
	v_xor_b32_e32      v2, v2, v50
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 2048, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv16a_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v50, 7, v3
	v_lshrrev_b32_e32  v51, 10, v3
	v_xor_b32_e32      v50, v50, v51
	v_and_b32_e32      v50, 7, v50
	v_lshlrev_b32_e32  v50, 4, v50
	v_or_b32_e32       v3, v3, v50
	v_mov_b32_e32      v52, v3

	v_mov_b32_e32      v47, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 3
	s_cbranch_scc1     .Lv16a_done

	// 3-slot prologue (9 VMEM slc loads in flight)
	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[22:25], v1, s[4:5] slc
	global_load_b128   v[26:29], v1, s[4:5] offset:16 slc
	global_load_b32    v30,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	V12_LOAD_X_PAIR    v50, 31, 34, 35, 38, 0, 16
	V12_LOAD_X_PAIR    v50, 39, 42, 43, 46, 32, 48

	s_sub_u32          s15, s14, 3
	s_mov_b32          s17, 2

.Lv16a_loop:
	V16_SLOT .Lv16a_done, 3, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, 31, 34, 35, 38, 39, 42, 43, 46, v47, v48, v49, v50, v51, v52
	V16_SLOT .Lv16a_done, 3, v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, 31, 34, 35, 38, 39, 42, 43, 46, v47, v48, v49, v50, v51, v52
	V16_SLOT .Lv16a_done, 3, v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, 31, 34, 35, 38, 39, 42, 43, 46, v47, v48, v49, v50, v51, v52
	s_branch           .Lv16a_loop

.Lv16a_done:
	s_endpgm
.Lv16a_end:
	.size gemv_q4_split_v16a, .Lv16a_end - gemv_q4_split_v16a

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v16a
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 53
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// ---- Kernel 24: gemv_q4_split_v16b (5-slot / 4-ahead on v15, 71 VGPRs) ----
	.text
	.protected gemv_q4_split_v16b
	.globl     gemv_q4_split_v16b
	.p2align   8
	.type      gemv_q4_split_v16b,@function
gemv_q4_split_v16b:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	s_mul_i32          s3, s3, s21

	s_lshr_b32         s14, s12, 9
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv16b_done

.Lv16b_lds_fill:
	global_load_b128   v[4:7], v1, s[8:9]
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v68, 10, v1
	v_xor_b32_e32      v2, v2, v68
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[4:7]
	v_add_nc_u32_e32   v1, 2048, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv16b_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v68, 7, v3
	v_lshrrev_b32_e32  v69, 10, v3
	v_xor_b32_e32      v68, v68, v69
	v_and_b32_e32      v68, 7, v68
	v_lshlrev_b32_e32  v68, 4, v68
	v_or_b32_e32       v3, v3, v68
	v_mov_b32_e32      v70, v3

	v_mov_b32_e32      v65, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 5
	s_cbranch_scc1     .Lv16b_done

	// 5-slot prologue (15 VMEM slc loads in flight)
	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[22:25], v1, s[4:5] slc
	global_load_b128   v[26:29], v1, s[4:5] offset:16 slc
	global_load_b32    v30,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[31:34], v1, s[4:5] slc
	global_load_b128   v[35:38], v1, s[4:5] offset:16 slc
	global_load_b32    v39,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[40:43], v1, s[4:5] slc
	global_load_b128   v[44:47], v1, s[4:5] offset:16 slc
	global_load_b32    v48,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	V12_LOAD_X_PAIR    v68, 49, 52, 53, 56, 0, 16
	V12_LOAD_X_PAIR    v68, 57, 60, 61, 64, 32, 48

	s_sub_u32          s15, s14, 5
	s_mov_b32          s17, 4

.Lv16b_loop:
	V16_SLOT .Lv16b_done, 5, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, 49, 52, 53, 56, 57, 60, 61, 64, v65, v66, v67, v68, v69, v70
	V16_SLOT .Lv16b_done, 5, v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, 49, 52, 53, 56, 57, 60, 61, 64, v65, v66, v67, v68, v69, v70
	V16_SLOT .Lv16b_done, 5, v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, 49, 52, 53, 56, 57, 60, 61, 64, v65, v66, v67, v68, v69, v70
	V16_SLOT .Lv16b_done, 5, v31, v32, v33, v34, v35, v36, v37, v38, v39, 31, 34, 35, 38, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, 49, 52, 53, 56, 57, 60, 61, 64, v65, v66, v67, v68, v69, v70
	V16_SLOT .Lv16b_done, 5, v40, v41, v42, v43, v44, v45, v46, v47, v48, 40, 43, 44, 47, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, 49, 52, 53, 56, 57, 60, 61, 64, v65, v66, v67, v68, v69, v70
	s_branch           .Lv16b_loop

.Lv16b_done:
	s_endpgm
.Lv16b_end:
	.size gemv_q4_split_v16b, .Lv16b_end - gemv_q4_split_v16b

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v16b
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 71
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// ============================================================================
// Kernels 25 & 26: gemv_q4_split_v17a (4-deep pipelined LDS x fill + pre-barrier
//                  weight prologue overlap) & gemv_q4_split_v17b (+ branchless
//                  steady-state vmcnt(9) loop separated from 4-slot drain)
// ============================================================================
.macro V17_STEADY_SLOT qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc, qa_lo, qa_hi, qb_lo, qb_hi
	s_waitcnt          vmcnt(9)
	s_waitcnt          lgkmcnt(0)

	// Block 0 (2*l)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 64, 80

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 96, 112

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa2, v40, v41, v42, v43, v44, v45, v46, v47

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().l
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48
	s_waitcnt          lgkmcnt(0)

	// Block 1 (2*l + 1)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 64, 80

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 96, 112

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb2, v40, v41, v42, v43, v44, v45, v46, v47

	s_cmp_eq_u32       s19, 1
	s_cbranch_scc1     .Lv17s_rst_x_\@
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	s_branch           .Lv17s_pf_x0_\@
.Lv17s_rst_x_\@:
	v_mov_b32_e32      v3, v61
.Lv17s_pf_x0_\@:
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().h
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

	s_sub_u32          s19, s19, 1
	s_cmp_eq_u32       s19, 0
	s_cbranch_scc0     .Lv17s_no_row_end_\@

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59
	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59
	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59
	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59
	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	s_mov_b32          s22, exec_lo
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv17s_skip_st_\@
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.Lv17s_skip_st_\@:
	s_mov_b32          exec_lo, s22
	s_add_u32          s3, s3, 1
	v_mov_b32_e32      v56, 0
	s_mov_b32          s19, s20

.Lv17s_no_row_end_\@:
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48
	global_load_b128   v[\qa_lo:\qa_hi], v1, s[4:5] slc
	global_load_b128   v[\qb_lo:\qb_hi], v1, s[4:5] offset:16 slc
	global_load_b32    \sc,              v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2
.endm

.macro V17_DRAIN_SLOT vmc, is_last, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc
	s_waitcnt          vmcnt(\vmc)
	s_waitcnt          lgkmcnt(0)

	// Block 0 (2*l)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 64, 80

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 96, 112

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa2, v40, v41, v42, v43, v44, v45, v46, v47

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().l
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48
	s_waitcnt          lgkmcnt(0)

	// Block 1 (2*l + 1)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 64, 80

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 96, 112

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb2, v40, v41, v42, v43, v44, v45, v46, v47

.if \is_last == 0
	s_cmp_eq_u32       s19, 1
	s_cbranch_scc1     .Lv17d_rst_x_\@
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	s_branch           .Lv17d_pf_x0_\@
.Lv17d_rst_x_\@:
	v_mov_b32_e32      v3, v61
.Lv17d_pf_x0_\@:
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)
.else
	s_waitcnt          lgkmcnt(0)
.endif

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().h
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

	s_sub_u32          s19, s19, 1
	s_cmp_eq_u32       s19, 0
	s_cbranch_scc0     .Lv17d_no_row_end_\@

	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,16)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59
	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,8)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59
	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,4)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59
	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,2)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59
	ds_swizzle_b32     v59, v56 offset:swizzle(SWAP,1)
	s_waitcnt          lgkmcnt(0)
	v_add_f32_e32      v56, v56, v59

	s_mov_b32          s22, exec_lo
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv17d_skip_st_\@
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.Lv17d_skip_st_\@:
	s_mov_b32          exec_lo, s22
	s_add_u32          s3, s3, 1
	v_mov_b32_e32      v56, 0
	s_mov_b32          s19, s20

.Lv17d_no_row_end_\@:
.if \is_last == 0
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48
.endif
.endm

// ---- Kernel 25: gemv_q4_split_v17a (4-deep pipelined LDS fill + pre-barrier weight prologue) ----
	.text
	.protected gemv_q4_split_v17a
	.globl     gemv_q4_split_v17a
	.p2align   8
	.type      gemv_q4_split_v17a,@function
gemv_q4_split_v17a:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)
	s_mul_i32          s3, s3, s21

	// 4-deep pipelined LDS x fill: 8192 B per iteration (K must be multiple of 2048)
	s_lshr_b32         s14, s12, 11
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv17a_done

.Lv17a_lds_fill:
	global_load_b128   v[40:43], v1, s[8:9]
	global_load_b128   v[44:47], v1, s[8:9] offset:2048
	v_add_nc_u32_e32   v58, 4096, v1
	global_load_b128   v[48:51], v58, s[8:9]
	global_load_b128   v[52:55], v58, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v59, 10, v1
	v_xor_b32_e32      v2, v2, v59
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	v_xor_b32_e32      v56, 0x20, v2
	v_xor_b32_e32      v57, 0x40, v2
	v_xor_b32_e32      v58, 0x60, v2

	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[40:43]
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[44:47] offset:2048
	s_waitcnt          vmcnt(1)
	ds_store_b128      v57, v[48:51] offset:4096
	s_waitcnt          vmcnt(0)
	ds_store_b128      v58, v[52:55] offset:6144

	v_add_nc_u32_e32   v1, 8192, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv17a_lds_fill

	// Compute weight offsets & issue 4-slot weight prologue BEFORE s_barrier!
	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59
	v_mov_b32_e32      v61, v3

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 4
	s_cbranch_scc1     .Lv17a_done

	// Launch all 12 cold-DRAM slc weight loads while ds_store_b128 + s_barrier finish!
	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[22:25], v1, s[4:5] slc
	global_load_b128   v[26:29], v1, s[4:5] offset:16 slc
	global_load_b32    v30,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[31:34], v1, s[4:5] slc
	global_load_b128   v[35:38], v1, s[4:5] offset:16 slc
	global_load_b32    v39,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	s_sub_u32          s15, s14, 4
	s_mov_b32          s17, 3

.Lv17a_loop:
	V15_SLOT .Lv17a_done, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11
	V15_SLOT .Lv17a_done, v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20
	V15_SLOT .Lv17a_done, v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29
	V15_SLOT .Lv17a_done, v31, v32, v33, v34, v35, v36, v37, v38, v39, 31, 34, 35, 38
	s_branch           .Lv17a_loop

.Lv17a_done:
	s_endpgm
.Lv17a_end:
	.size gemv_q4_split_v17a, .Lv17a_end - gemv_q4_split_v17a

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v17a
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 62
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// ---- Kernel 26: gemv_q4_split_v17b (v17a + branchless steady-state vmcnt(9) loop & drain) ----
	.text
	.protected gemv_q4_split_v17b
	.globl     gemv_q4_split_v17b
	.p2align   8
	.type      gemv_q4_split_v17b,@function
gemv_q4_split_v17b:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)
	s_mul_i32          s3, s3, s21

	s_lshr_b32         s14, s12, 11
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv17b_done

.Lv17b_lds_fill:
	global_load_b128   v[40:43], v1, s[8:9]
	global_load_b128   v[44:47], v1, s[8:9] offset:2048
	v_add_nc_u32_e32   v58, 4096, v1
	global_load_b128   v[48:51], v58, s[8:9]
	global_load_b128   v[52:55], v58, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v59, 10, v1
	v_xor_b32_e32      v2, v2, v59
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	v_xor_b32_e32      v56, 0x20, v2
	v_xor_b32_e32      v57, 0x40, v2
	v_xor_b32_e32      v58, 0x60, v2

	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[40:43]
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[44:47] offset:2048
	s_waitcnt          vmcnt(1)
	ds_store_b128      v57, v[48:51] offset:4096
	s_waitcnt          vmcnt(0)
	ds_store_b128      v58, v[52:55] offset:6144

	v_add_nc_u32_e32   v1, 8192, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv17b_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59
	v_mov_b32_e32      v61, v3

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 4
	s_cbranch_scc1     .Lv17b_done

	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[22:25], v1, s[4:5] slc
	global_load_b128   v[26:29], v1, s[4:5] offset:16 slc
	global_load_b32    v30,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[31:34], v1, s[4:5] slc
	global_load_b128   v[35:38], v1, s[4:5] offset:16 slc
	global_load_b32    v39,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	// Steady-state quads (s14 must be a multiple of 4, >= 4; e.g. K=8192 R=2 -> 8 slots -> 1 steady quad + 4 drain)
	s_sub_u32          s15, s14, 4
	s_cmp_eq_u32       s15, 0
	s_cbranch_scc1     .Lv17b_drain

.Lv17b_steady:
	V17_STEADY_SLOT v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11
	V17_STEADY_SLOT v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20
	V17_STEADY_SLOT v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29
	V17_STEADY_SLOT v31, v32, v33, v34, v35, v36, v37, v38, v39, 31, 34, 35, 38
	s_sub_u32          s15, s15, 4
	s_cmp_gt_u32       s15, 0
	s_cbranch_scc1     .Lv17b_steady

.Lv17b_drain:
	V17_DRAIN_SLOT 9, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12
	V17_DRAIN_SLOT 6, 0, v13, v14, v15, v16, v17, v18, v19, v20, v21
	V17_DRAIN_SLOT 3, 0, v22, v23, v24, v25, v26, v27, v28, v29, v30
	V17_DRAIN_SLOT 0, 1, v31, v32, v33, v34, v35, v36, v37, v38, v39

.Lv17b_done:
	s_endpgm
.Lv17b_end:
	.size gemv_q4_split_v17b, .Lv17b_end - gemv_q4_split_v17b

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v17b
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 62
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// ---- Kernel 27: gemv_q4_split_v18 (contiguous persistent v17b: 80/160 WGs, 1x LDS x fill, 0.10% CU tail) ----
	.text
	.protected gemv_q4_split_v18
	.globl     gemv_q4_split_v18
	.p2align   8
	.type      gemv_q4_split_v18,@function
gemv_q4_split_v18:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20
	s_load_b32         s21,      s[0:1], 0x28

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	// Decode s21 = base | (rem << 16) -> contiguous [row_start=s3, row_count=s21)
	s_and_b32          s22, s21, 0xffff
	s_lshr_b32         s23, s21, 16
	s_cmp_lt_u32       s3, s23
	s_cbranch_scc0     .Lv18_no_rem
	s_add_u32          s21, s22, 1
	s_mul_i32          s3, s3, s21
	s_branch           .Lv18_row_ready
.Lv18_no_rem:
	s_mov_b32          s21, s22
	s_mul_i32          s3, s3, s22
	s_add_u32          s3, s3, s23
.Lv18_row_ready:

	s_lshr_b32         s14, s12, 11
	s_cmp_eq_u32       s14, 0
	s_cbranch_scc1     .Lv18_done

.Lv18_lds_fill:
	global_load_b128   v[40:43], v1, s[8:9]
	global_load_b128   v[44:47], v1, s[8:9] offset:2048
	v_add_nc_u32_e32   v58, 4096, v1
	global_load_b128   v[48:51], v58, s[8:9]
	global_load_b128   v[52:55], v58, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v59, 10, v1
	v_xor_b32_e32      v2, v2, v59
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	v_xor_b32_e32      v56, 0x20, v2
	v_xor_b32_e32      v57, 0x40, v2
	v_xor_b32_e32      v58, 0x60, v2

	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[40:43]
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[44:47] offset:2048
	s_waitcnt          vmcnt(1)
	ds_store_b128      v57, v[48:51] offset:4096
	s_waitcnt          vmcnt(0)
	ds_store_b128      v58, v[52:55] offset:6144

	v_add_nc_u32_e32   v1, 8192, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .Lv18_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 5, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59
	v_mov_b32_e32      v61, v3

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	s_lshr_b32         s20, s12, 11
	s_mov_b32          s19, s20
	s_mul_i32          s14, s20, s21
	s_cmp_lt_u32       s14, 4
	s_cbranch_scc1     .Lv18_skip_prologue

	global_load_b128   v[4:7],   v1, s[4:5] slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:16 slc
	global_load_b32    v12,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[13:16], v1, s[4:5] slc
	global_load_b128   v[17:20], v1, s[4:5] offset:16 slc
	global_load_b32    v21,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[22:25], v1, s[4:5] slc
	global_load_b128   v[26:29], v1, s[4:5] offset:16 slc
	global_load_b32    v30,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

	global_load_b128   v[31:34], v1, s[4:5] slc
	global_load_b128   v[35:38], v1, s[4:5] offset:16 slc
	global_load_b32    v39,      v2, s[4:5] offset:1024 slc
	v_add_nc_u32_e32   v1, 1152, v1
	v_add_nc_u32_e32   v2, 1152, v2

.Lv18_skip_prologue:
	s_waitcnt          lgkmcnt(0)
	s_barrier

	s_cmp_lt_u32       s14, 4
	s_cbranch_scc1     .Lv18_done

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	s_sub_u32          s15, s14, 4
	s_cmp_eq_u32       s15, 0
	s_cbranch_scc1     .Lv18_drain

.Lv18_steady:
	V17_STEADY_SLOT v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12, 4,  7,  8,  11
	V17_STEADY_SLOT v13, v14, v15, v16, v17, v18, v19, v20, v21, 13, 16, 17, 20
	V17_STEADY_SLOT v22, v23, v24, v25, v26, v27, v28, v29, v30, 22, 25, 26, 29
	V17_STEADY_SLOT v31, v32, v33, v34, v35, v36, v37, v38, v39, 31, 34, 35, 38
	s_sub_u32          s15, s15, 4
	s_cmp_gt_u32       s15, 0
	s_cbranch_scc1     .Lv18_steady

.Lv18_drain:
	V17_DRAIN_SLOT 9, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12
	V17_DRAIN_SLOT 6, 0, v13, v14, v15, v16, v17, v18, v19, v20, v21
	V17_DRAIN_SLOT 3, 0, v22, v23, v24, v25, v26, v27, v28, v29, v30
	V17_DRAIN_SLOT 0, 1, v31, v32, v33, v34, v35, v36, v37, v38, v39

.Lv18_done:
	s_endpgm
.Lv18_end:
	.size gemv_q4_split_v18, .Lv18_end - gemv_q4_split_v18

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v18
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 44
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 62
		.amdhsa_next_free_sgpr 24
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 0
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
// ============================================================================
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .offset:        16
        .size:          4
        .value_kind:    by_value
      - .offset:        20
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   0
    .kernarg_segment_align:      8
    .kernarg_segment_size:       24
    .max_flat_workgroup_size:    256
    .name:                       bw_read_f32x4
    .private_segment_fixed_size: 0
    .sgpr_count:                 12
    .sgpr_spill_count:           0
    .symbol:                     bw_read_f32x4.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 24
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   0
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split
    .private_segment_fixed_size: 0
    .sgpr_count:                 20
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 30
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   0
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v2
    .private_segment_fixed_size: 0
    .sgpr_count:                 20
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v2.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 39
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v3
    .private_segment_fixed_size: 0
    .sgpr_count:                 20
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v3.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 39
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v4
    .private_segment_fixed_size: 0
    .sgpr_count:                 20
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v4.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 52
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v5
    .private_segment_fixed_size: 0
    .sgpr_count:                 22
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v5.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 57
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v6
    .private_segment_fixed_size: 0
    .sgpr_count:                 20
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v6.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 54
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v7
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v7.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 53
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v8a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v8a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 53
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v8b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v8b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 53
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .offset:        16
        .size:          4
        .value_kind:    by_value
      - .offset:        20
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   0
    .kernarg_segment_align:      8
    .kernarg_segment_size:       24
    .max_flat_workgroup_size:    256
    .name:                       bw_read_f32x4_slc
    .private_segment_fixed_size: 0
    .sgpr_count:                 12
    .sgpr_spill_count:           0
    .symbol:                     bw_read_f32x4_slc.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 24
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    512
    .name:                       gemv_q4_split_v9a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v9a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 53
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v9b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v9b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 53
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v10a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v10a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 53
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   1
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v10d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v10d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 53
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v11a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v11a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 53
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v12a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v12a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 62
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v12b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v12b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 44
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .offset:        16
        .size:          4
        .value_kind:    by_value
      - .offset:        20
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   0
    .kernarg_segment_align:      8
    .kernarg_segment_size:       24
    .max_flat_workgroup_size:    256
    .name:                       bw_read_cu_deep
    .private_segment_fixed_size: 0
    .sgpr_count:                 12
    .sgpr_spill_count:           0
    .symbol:                     bw_read_cu_deep.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 32
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v13a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v13a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 71
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v14
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v14.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 62
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v15
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v15.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 62
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v16a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v16a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 53
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v16b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v16b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 71
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v17a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v17a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 62
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v17b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v17b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 62
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
  - .args:
      - .address_space: global
        .is_const:      true
        .offset:        0
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        8
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .is_const:      true
        .offset:        16
        .size:          8
        .value_kind:    global_buffer
      - .address_space: global
        .offset:        24
        .size:          8
        .value_kind:    global_buffer
      - .offset:        32
        .size:          4
        .value_kind:    by_value
      - .offset:        36
        .size:          4
        .value_kind:    by_value
      - .offset:        40
        .size:          4
        .value_kind:    by_value
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       44
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v18
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v18.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 62
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
amdhsa.target: amdgcn-amd-amdhsa-unknown-gfx1151
amdhsa.version:
  - 1
  - 2
...
	.end_amdgpu_metadata
