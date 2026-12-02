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
		.amdhsa_next_free_vgpr 72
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
		.amdhsa_next_free_vgpr 72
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
// Kernels 28-30 (v19a/b/c): Coalesced [512B blk0][512B blk1][128B scales]
//   Specialized R=1 (K=8192, 4 slots/row), 4w/128 thr, 2048 WGs, 32 KiB LDS x,
//   CU mode (WGP_MODE=0), zero R-loop / row-end branches, cache policy sweep
//   (v19a=slc, v19b=glc slc, v19c=glc dlc slc).
// ============================================================================
.macro V19_DRAIN_SLOT vmc, is_last, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc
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
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)
.else
	s_waitcnt          lgkmcnt(0)
.endif

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().h
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

.if \is_last == 0
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48
.endif
.endm

.macro DEFINE_V19_COAL_LDS kname, cpol
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)
	s_lshr_b32         s14, s12, 11

.L\kname\()_lds_fill:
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
	s_cbranch_scc1     .L\kname\()_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	// row_bytes = (K>>1) + (K>>4) = 4608 for K=8192
	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	// Issue ALL 4 slots (12 full-cache-line coalesced loads) BEFORE s_barrier
	global_load_b128   v[4:7],   v1, s[4:5] \cpol
	global_load_b128   v[8:11],  v1, s[4:5] offset:512 \cpol
	global_load_b32    v12,      v2, s[4:5] offset:1024 \cpol

	global_load_b128   v[13:16], v1, s[4:5] offset:1152 \cpol
	global_load_b128   v[17:20], v1, s[4:5] offset:1664 \cpol
	global_load_b32    v21,      v2, s[4:5] offset:2176 \cpol

	global_load_b128   v[22:25], v1, s[4:5] offset:2304 \cpol
	global_load_b128   v[26:29], v1, s[4:5] offset:2816 \cpol
	global_load_b32    v30,      v2, s[4:5] offset:3328 \cpol

	v_add_nc_u32_e32   v1, 3456, v1
	v_add_nc_u32_e32   v2, 3456, v2
	global_load_b128   v[31:34], v1, s[4:5] \cpol
	global_load_b128   v[35:38], v1, s[4:5] offset:512 \cpol
	global_load_b32    v39,      v2, s[4:5] offset:1024 \cpol

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	V19_DRAIN_SLOT 9, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12
	V19_DRAIN_SLOT 6, 0, v13, v14, v15, v16, v17, v18, v19, v20, v21
	V19_DRAIN_SLOT 3, 0, v22, v23, v24, v25, v26, v27, v28, v29, v30
	V19_DRAIN_SLOT 0, 1, v31, v32, v33, v34, v35, v36, v37, v38, v39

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

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 61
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
.endm

DEFINE_V19_COAL_LDS gemv_q4_split_v19a, "slc"
DEFINE_V19_COAL_LDS gemv_q4_split_v19b, "glc slc"
DEFINE_V19_COAL_LDS gemv_q4_split_v19c, "glc dlc slc"

// ============================================================================
// Kernels 31-33 (v20a/b/c): ZERO-LDS, ZERO-BARRIER, CU-mode, coalesced
//   [512B blk0][512B blk1][128B scales], glc slc weights (L0 kept 100% pure
//   for 32 KiB x), 61 VGPRs -> up to 24+ waves/CU hiding DRAM latency across
//   independent waves (v20a=4w/2048wg, v20b=1w/8192wg, v20c=2w/4096wg).
// ============================================================================
.macro V20_SLOT_NOLDS is_last, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc
	// Entry: v[40:47] = x[0..7], v[48:55] = x[8..15] in flight (vmcnt <= 4)
	s_waitcnt          vmcnt(2)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0
	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa0, v40, v41, v42, v43, v44, v45, v46, v47
	global_load_b128   v[40:43], v3, s[8:9] offset:64
	global_load_b128   v[44:47], v3, s[8:9] offset:80

	s_waitcnt          vmcnt(2)
	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa1, v48, v49, v50, v51, v52, v53, v54, v55
	global_load_b128   v[48:51], v3, s[8:9] offset:96
	global_load_b128   v[52:55], v3, s[8:9] offset:112

	s_waitcnt          vmcnt(2)
	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa2, v40, v41, v42, v43, v44, v45, v46, v47
	global_load_b128   v[40:43], v3, s[8:9] offset:128
	global_load_b128   v[44:47], v3, s[8:9] offset:144

	s_waitcnt          vmcnt(2)
	Q4_ACCUM_WORD_REGS v57, v58, v59, \qa3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().l
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56
	global_load_b128   v[48:51], v3, s[8:9] offset:160
	global_load_b128   v[52:55], v3, s[8:9] offset:176

	// Block 1 (2*l + 1)
	s_waitcnt          vmcnt(2)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0
	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb0, v40, v41, v42, v43, v44, v45, v46, v47
	global_load_b128   v[40:43], v3, s[8:9] offset:192
	global_load_b128   v[44:47], v3, s[8:9] offset:208

	s_waitcnt          vmcnt(2)
	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb1, v48, v49, v50, v51, v52, v53, v54, v55
	global_load_b128   v[48:51], v3, s[8:9] offset:224
	global_load_b128   v[52:55], v3, s[8:9] offset:240

	s_waitcnt          vmcnt(2)
	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb2, v40, v41, v42, v43, v44, v45, v46, v47

.if \is_last == 0
	v_add_nc_u32_e32   v3, 8192, v3
	global_load_b128   v[40:43], v3, s[8:9]
	global_load_b128   v[44:47], v3, s[8:9] offset:16
	s_waitcnt          vmcnt(2)
.else
	s_waitcnt          vmcnt(0)
.endif

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().h
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

.if \is_last == 0
	global_load_b128   v[48:51], v3, s[8:9] offset:32
	global_load_b128   v[52:55], v3, s[8:9] offset:48
.endif
.endm

.macro DEFINE_V20_NOLDS kname, wave_shift, cpol
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

.if \wave_shift == 0
	s_mov_b32          s3, s2
.else
	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, \wave_shift, v1
	v_readfirstlane_b32 s3, v1
	v_and_b32_e32      v0, 31, v0
.endif

	v_lshlrev_b32_e32  v1, 4, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	s_waitcnt          lgkmcnt(0)
	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	// Fire ALL 12 coalesced weight+scale loads IMMEDIATELY (zero LDS fill, zero barrier!)
	global_load_b128   v[4:7],   v1, s[4:5] \cpol
	global_load_b128   v[8:11],  v1, s[4:5] offset:512 \cpol
	global_load_b32    v12,      v2, s[4:5] offset:1024 \cpol

	global_load_b128   v[13:16], v1, s[4:5] offset:1152 \cpol
	global_load_b128   v[17:20], v1, s[4:5] offset:1664 \cpol
	global_load_b32    v21,      v2, s[4:5] offset:2176 \cpol

	global_load_b128   v[22:25], v1, s[4:5] offset:2304 \cpol
	global_load_b128   v[26:29], v1, s[4:5] offset:2816 \cpol
	global_load_b32    v30,      v2, s[4:5] offset:3328 \cpol

	v_add_nc_u32_e32   v1, 3456, v1
	v_add_nc_u32_e32   v2, 3456, v2
	global_load_b128   v[31:34], v1, s[4:5] \cpol
	global_load_b128   v[35:38], v1, s[4:5] offset:512 \cpol
	global_load_b32    v39,      v2, s[4:5] offset:1024 \cpol

	s_waitcnt          vmcnt(0)

	// Prefetch slot 0 x[0..15] from L0/L1/L2 (cached!)
	global_load_b128   v[40:43], v3, s[8:9]
	global_load_b128   v[44:47], v3, s[8:9] offset:16
	global_load_b128   v[48:51], v3, s[8:9] offset:32
	global_load_b128   v[52:55], v3, s[8:9] offset:48

	V20_SLOT_NOLDS 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12
	V20_SLOT_NOLDS 0, v13, v14, v15, v16, v17, v18, v19, v20, v21
	V20_SLOT_NOLDS 0, v22, v23, v24, v25, v26, v27, v28, v29, v30
	V20_SLOT_NOLDS 1, v31, v32, v33, v34, v35, v36, v37, v38, v39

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

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 61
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
.endm

DEFINE_V20_NOLDS gemv_q4_split_v20a, 2, "glc slc"
DEFINE_V20_NOLDS gemv_q4_split_v20b, 0, "glc slc"
DEFINE_V20_NOLDS gemv_q4_split_v20c, 1, "glc slc"

// ============================================================================
// Kernel 34: bw_read_cu_gds (True LPDDR5X ceiling probe: CU mode + glc dlc slc
//   + 6-deep rolling vmcnt(5) + contiguous per-WG read slices, zero row-buffer thrash)
// ============================================================================
.macro BW_GDS_STEP r0, r1, r2, r3
	s_waitcnt          vmcnt(5)
	v_add_f32_e32      v4, v4, v\r0
	v_add_f32_e32      v5, v5, v\r1
	v_add_f32_e32      v6, v6, v\r2
	v_add_f32_e32      v7, v7, v\r3
	global_load_b128   v[\r0:\r3], v[2:3], off glc dlc slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo
.endm

	.text
	.protected bw_read_cu_gds
	.globl     bw_read_cu_gds
	.p2align   8
	.type      bw_read_cu_gds,@function
bw_read_cu_gds:
	s_load_b128        s[4:7], s[0:1], 0x0
	s_load_b64         s[8:9], s[0:1], 0x10

	v_lshl_add_u32     v1, s2, 8, v0
	v_mov_b32_e32      v4, 0
	v_mov_b32_e32      v5, 0
	v_mov_b32_e32      v6, 0
	v_mov_b32_e32      v7, 0

	s_waitcnt          lgkmcnt(0)
	// Contiguous per-WG slice: wg_base = s2 * (iters * 4 * 4096) + v0 * 16
	// s8 = iters, s9 = 4096 (passed as stride_bytes = 256*16 for contig mode!)
	s_lshl_b32         s10, s8, 2
	s_mul_i32          s11, s10, s9
	s_mul_i32          s12, s2, s11
	s_mul_hi_u32       s13, s2, s11
	s_add_u32          s4, s4, s12
	s_addc_u32         s5, s5, s13

	v_lshlrev_b32_e32  v2, 4, v0
	v_mov_b32_e32      v3, 0
	v_add_co_u32       v2, vcc_lo, s4, v2
	v_add_co_ci_u32_e64 v3, null, s5, v3, vcc_lo

	s_cmp_lt_u32       s10, 6
	s_cbranch_scc1     .Lbwg_rem_check

	global_load_b128   v[8:11],  v[2:3], off glc dlc slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo
	global_load_b128   v[12:15], v[2:3], off glc dlc slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo
	global_load_b128   v[16:19], v[2:3], off glc dlc slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo
	global_load_b128   v[20:23], v[2:3], off glc dlc slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo
	global_load_b128   v[24:27], v[2:3], off glc dlc slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo
	global_load_b128   v[28:31], v[2:3], off glc dlc slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo

	s_sub_u32          s10, s10, 6
	s_cmp_lt_u32       s10, 6
	s_cbranch_scc1     .Lbwg_drain6

.Lbwg_loop:
	BW_GDS_STEP        8,  9,  10, 11
	BW_GDS_STEP        12, 13, 14, 15
	BW_GDS_STEP        16, 17, 18, 19
	BW_GDS_STEP        20, 21, 22, 23
	BW_GDS_STEP        24, 25, 26, 27
	BW_GDS_STEP        28, 29, 30, 31
	s_sub_u32          s10, s10, 6
	s_cmp_ge_u32       s10, 6
	s_cbranch_scc1     .Lbwg_loop

.Lbwg_drain6:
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

.Lbwg_rem_check:
	s_cmp_eq_u32       s10, 0
	s_cbranch_scc1     .Lbwg_epilogue
.Lbwg_rem_loop:
	global_load_b128   v[8:11], v[2:3], off glc dlc slc
	v_add_co_u32       v2, vcc_lo, s9, v2
	v_add_co_ci_u32_e64 v3, null, 0, v3, vcc_lo
	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	s_sub_u32          s10, s10, 1
	s_cmp_gt_u32       s10, 0
	s_cbranch_scc1     .Lbwg_rem_loop

.Lbwg_epilogue:
	v_add_f32_e32      v4, v4, v5
	v_add_f32_e32      v6, v6, v7
	v_add_f32_e32      v4, v4, v6
	v_lshlrev_b32_e32  v1, 2, v1
	global_store_b32   v1, v4, s[6:7]
	s_endpgm
.Lbwg_end:
	.size bw_read_cu_gds, .Lbwg_end - bw_read_cu_gds

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel bw_read_cu_gds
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
		.amdhsa_next_free_sgpr 16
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
// Kernels 35-39 (v21a/d/e/f/g): Occupancy + LDS-traffic sweep on v19c_coal_gds
//   v21a_lds16k_4w : 4w/128 thr, 16 KiB LDS (4 WGs/CU = 16 w/CU!), glc dlc slc, CU
//   v21d_8w_cu_gds : 8w/256 thr, 32 KiB LDS (2 WGs/CU = 16 w/CU!), 2-pass fill, glc dlc slc, CU
//   v21e_16w_cu_gds: 16w/512 thr, 32 KiB LDS (2 WGs/CU = 32 w/CU!), 1-pass fill, glc dlc slc, CU
//   v21f_8w_cu_glc : 8w/256 thr, 32 KiB LDS, glc slc, CU
//   v21g_8w_wgp_gds: 8w/256 thr, 32 KiB LDS, glc dlc slc, WGP_MODE=1
// ============================================================================
	.text
	.protected gemv_q4_split_v21a
	.globl     gemv_q4_split_v21a
	.p2align   8
	.type      gemv_q4_split_v21a,@function
gemv_q4_split_v21a:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0
	v_mov_b32_e32      v62, v1

	s_waitcnt          lgkmcnt(0)

	// Fill first 16 KiB of x (slots 0 & 1) into LDS[0..16383] (2 unrolled passes)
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
	v_mov_b32_e32      v63, v2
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
	global_load_b128   v[40:43], v1, s[8:9]
	global_load_b128   v[44:47], v1, s[8:9] offset:2048
	v_add_nc_u32_e32   v59, 4096, v1
	global_load_b128   v[48:51], v59, s[8:9]
	global_load_b128   v[52:55], v59, s[8:9] offset:2048

	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[40:43] offset:8192
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[44:47] offset:10240
	s_waitcnt          vmcnt(1)
	ds_store_b128      v57, v[48:51] offset:12288
	s_waitcnt          vmcnt(0)
	ds_store_b128      v58, v[52:55] offset:14336

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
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

	// Fire ALL 12 weight+scale loads before s_barrier!
	global_load_b128   v[4:7],   v1, s[4:5] glc dlc slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:512 glc dlc slc
	global_load_b32    v12,      v2, s[4:5] offset:1024 glc dlc slc

	global_load_b128   v[13:16], v1, s[4:5] offset:1152 glc dlc slc
	global_load_b128   v[17:20], v1, s[4:5] offset:1664 glc dlc slc
	global_load_b32    v21,      v2, s[4:5] offset:2176 glc dlc slc

	global_load_b128   v[22:25], v1, s[4:5] offset:2304 glc dlc slc
	global_load_b128   v[26:29], v1, s[4:5] offset:2816 glc dlc slc
	global_load_b32    v30,      v2, s[4:5] offset:3328 glc dlc slc

	v_add_nc_u32_e32   v1, 3456, v1
	v_add_nc_u32_e32   v2, 3456, v2
	global_load_b128   v[31:34], v1, s[4:5] glc dlc slc
	global_load_b128   v[35:38], v1, s[4:5] offset:512 glc dlc slc
	global_load_b32    v39,      v2, s[4:5] offset:1024 glc dlc slc

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	// Drain slots 0 & 1 using LDS[0..16383]
	V19_DRAIN_SLOT 9, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12
	V19_DRAIN_SLOT 6, 1, v13, v14, v15, v16, v17, v18, v19, v20, v21

	// Ensure all waves finished reading LDS[0..16383], then load x[16384..32767]
	s_barrier
	v_add_nc_u32_e32   v1, 16384, v62
	global_load_b128   v[40:43], v1, s[8:9]
	global_load_b128   v[44:47], v1, s[8:9] offset:2048
	v_add_nc_u32_e32   v59, 4096, v1
	global_load_b128   v[48:51], v59, s[8:9]
	global_load_b128   v[52:55], v59, s[8:9] offset:2048

	v_xor_b32_e32      v57, 0x20, v63
	v_xor_b32_e32      v58, 0x40, v63
	v_xor_b32_e32      v60, 0x60, v63

	s_waitcnt          vmcnt(3)
	ds_store_b128      v63, v[40:43]
	s_waitcnt          vmcnt(2)
	ds_store_b128      v57, v[44:47] offset:2048
	s_waitcnt          vmcnt(1)
	ds_store_b128      v58, v[48:51] offset:4096
	s_waitcnt          vmcnt(0)
	ds_store_b128      v60, v[52:55] offset:6144

	v_add_nc_u32_e32   v1, 8192, v1
	global_load_b128   v[40:43], v1, s[8:9]
	global_load_b128   v[44:47], v1, s[8:9] offset:2048
	v_add_nc_u32_e32   v59, 4096, v1
	global_load_b128   v[48:51], v59, s[8:9]
	global_load_b128   v[52:55], v59, s[8:9] offset:2048

	s_waitcnt          vmcnt(3)
	ds_store_b128      v63, v[40:43] offset:8192
	s_waitcnt          vmcnt(2)
	ds_store_b128      v57, v[44:47] offset:10240
	s_waitcnt          vmcnt(1)
	ds_store_b128      v58, v[48:51] offset:12288
	s_waitcnt          vmcnt(0)
	ds_store_b128      v60, v[52:55] offset:14336

	s_waitcnt          lgkmcnt(0)
	s_barrier

	v_mov_b32_e32      v3, v61
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	// Drain slots 2 & 3 (weights already in registers!)
	V19_DRAIN_SLOT 0, 0, v22, v23, v24, v25, v26, v27, v28, v29, v30
	V19_DRAIN_SLOT 0, 1, v31, v32, v33, v34, v35, v36, v37, v38, v39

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

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv21a_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.Lv21a_done:
	s_endpgm
.Lv21a_end:
	.size gemv_q4_split_v21a, .Lv21a_end - gemv_q4_split_v21a

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v21a
		.amdhsa_group_segment_fixed_size 16384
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
		.amdhsa_next_free_vgpr 64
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

// ---- Macro for 8w (256 thr, 2-pass fill) and 16w (512 thr, 1-pass fill) ----
.macro DEFINE_V21_WIDE kname, wave_shift, wgp_mode, cpol
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, \wave_shift, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	// Compute swizzled LDS address for v1
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v59, 10, v1
	v_xor_b32_e32      v2, v2, v59
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2

.if \wave_shift == 3
	// 8 waves (256 thr): 4096 B/load, 16384 B/pass x 2 unrolled passes = 32 KiB
	v_xor_b32_e32      v56, 0x40, v2
	v_add_nc_u32_e32   v57, 4096, v1
	v_add_nc_u32_e32   v58, 8192, v1
	v_add_nc_u32_e32   v59, 12288, v1
	global_load_b128   v[40:43], v1,  s[8:9]
	global_load_b128   v[44:47], v57, s[8:9]
	global_load_b128   v[48:51], v58, s[8:9]
	global_load_b128   v[52:55], v59, s[8:9]
	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[40:43]
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[44:47] offset:4096
	s_waitcnt          vmcnt(1)
	ds_store_b128      v2,  v[48:51] offset:8192
	s_waitcnt          vmcnt(0)
	ds_store_b128      v56, v[52:55] offset:12288

	v_add_nc_u32_e32   v1,  16384, v1
	v_add_nc_u32_e32   v57, 16384, v57
	v_add_nc_u32_e32   v58, 16384, v58
	v_add_nc_u32_e32   v59, 16384, v59
	global_load_b128   v[40:43], v1,  s[8:9]
	global_load_b128   v[44:47], v57, s[8:9]
	global_load_b128   v[48:51], v58, s[8:9]
	global_load_b128   v[52:55], v59, s[8:9]
	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[40:43] offset:16384
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[44:47] offset:20480
	s_waitcnt          vmcnt(1)
	ds_store_b128      v2,  v[48:51] offset:24576
	s_waitcnt          vmcnt(0)
	ds_store_b128      v56, v[52:55] offset:28672
.else
	// 16 waves (512 thr): 8192 B/load, 1 single unrolled pass = 32 KiB!
	v_add_nc_u32_e32   v57, 8192,  v1
	v_add_nc_u32_e32   v58, 16384, v1
	v_add_nc_u32_e32   v59, 24576, v1
	global_load_b128   v[40:43], v1,  s[8:9]
	global_load_b128   v[44:47], v57, s[8:9]
	global_load_b128   v[48:51], v58, s[8:9]
	global_load_b128   v[52:55], v59, s[8:9]
	s_waitcnt          vmcnt(3)
	ds_store_b128      v2, v[40:43]
	s_waitcnt          vmcnt(2)
	ds_store_b128      v2, v[44:47] offset:8192
	s_waitcnt          vmcnt(1)
	ds_store_b128      v2, v[48:51] offset:16384
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[52:55] offset:24576
.endif

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	// Issue ALL 4 slots (12 full-cache-line coalesced loads) BEFORE s_barrier
	global_load_b128   v[4:7],   v1, s[4:5] \cpol
	global_load_b128   v[8:11],  v1, s[4:5] offset:512 \cpol
	global_load_b32    v12,      v2, s[4:5] offset:1024 \cpol

	global_load_b128   v[13:16], v1, s[4:5] offset:1152 \cpol
	global_load_b128   v[17:20], v1, s[4:5] offset:1664 \cpol
	global_load_b32    v21,      v2, s[4:5] offset:2176 \cpol

	global_load_b128   v[22:25], v1, s[4:5] offset:2304 \cpol
	global_load_b128   v[26:29], v1, s[4:5] offset:2816 \cpol
	global_load_b32    v30,      v2, s[4:5] offset:3328 \cpol

	v_add_nc_u32_e32   v1, 3456, v1
	v_add_nc_u32_e32   v2, 3456, v2
	global_load_b128   v[31:34], v1, s[4:5] \cpol
	global_load_b128   v[35:38], v1, s[4:5] offset:512 \cpol
	global_load_b32    v39,      v2, s[4:5] offset:1024 \cpol

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	V19_DRAIN_SLOT 9, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12
	V19_DRAIN_SLOT 6, 0, v13, v14, v15, v16, v17, v18, v19, v20, v21
	V19_DRAIN_SLOT 3, 0, v22, v23, v24, v25, v26, v27, v28, v29, v30
	V19_DRAIN_SLOT 0, 1, v31, v32, v33, v34, v35, v36, v37, v38, v39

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

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 61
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

DEFINE_V21_WIDE gemv_q4_split_v21d, 3, 0, "glc dlc slc"
DEFINE_V21_WIDE gemv_q4_split_v21e, 4, 0, "glc dlc slc"
DEFINE_V21_WIDE gemv_q4_split_v21f, 3, 0, "glc slc"
DEFINE_V21_WIDE gemv_q4_split_v21g, 3, 1, "glc dlc slc"

// ============================================================================
// Kernels 40-45 (v22a..v22f): Round 3 push past 240 GB/s!
//   - Zero-LDS DPP wave32 reduction (quad_perm + row_half_mirror + row_mirror + readlane 0/16)
//   - Unrolled 12+4 deep L2->LDS fill (eliminates 4x swizzle recompute & 3x vmcnt(0) stalls)
//   - WGP_MODE=1 vs WGP_MODE=0 at 4w (2048 WGs) & 2w (4096 WGs)
// ============================================================================
.macro DPP_WAVE32_REDUCE acc, tmp, s_a, s_b
	v_add_f32_dpp      \acc, \acc, \acc quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1
	v_add_f32_dpp      \acc, \acc, \acc quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1
	v_add_f32_dpp      \acc, \acc, \acc row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
	v_add_f32_dpp      \acc, \acc, \acc row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
	v_readlane_b32     \s_a, \acc, 15
	v_readlane_b32     \s_b, \acc, 31
	v_mov_b32_e32      \tmp, \s_a
	v_add_f32_e32      \acc, \s_b, \tmp
.endm

// v22a: v19c_coal_gds in WGP_MODE=1 (4w, 2048 WGs, 32 KiB LDS, glc dlc slc)
.macro DEFINE_V22_4W_FAST kname, wgp_mode, fast_lds, use_dpp, set_prio
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
.if \set_prio == 1
	s_setprio          1
.endif
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

.if \fast_lds == 1
	// Unrolled 12+4 deep L2->LDS fill (using free v[4:35] + v[40:55]);
	// swizzle computed ONCE because +8192/+16384/+24576 leave swiz(addr) invariant!
	v_add_nc_u32_e32   v36, 4096,  v1
	v_add_nc_u32_e32   v37, 8192,  v1
	v_add_nc_u32_e32   v38, 12288, v1
	v_add_nc_u32_e32   v39, 16384, v1
	v_add_nc_u32_e32   v59, 20480, v1

	// Batch 1: 12 global_load_b128s in flight (24 KiB of x)
	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v36, s[8:9]
	global_load_b128   v[16:19], v36, s[8:9] offset:2048

	global_load_b128   v[20:23], v37, s[8:9]
	global_load_b128   v[24:27], v37, s[8:9] offset:2048
	global_load_b128   v[28:31], v38, s[8:9]
	global_load_b128   v[32:35], v38, s[8:9] offset:2048

	global_load_b128   v[40:43], v39, s[8:9]
	global_load_b128   v[44:47], v39, s[8:9] offset:2048
	global_load_b128   v[48:51], v59, s[8:9]
	global_load_b128   v[52:55], v59, s[8:9] offset:2048

	// Compute swizzle addresses ONCE while all 12 L2 loads are in flight!
	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v60, 10, v1
	v_xor_b32_e32      v2, v2, v60
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	v_xor_b32_e32      v56, 0x20, v2
	v_xor_b32_e32      v57, 0x40, v2
	v_xor_b32_e32      v58, 0x60, v2

	// Also compute row weight base pointer while L2 loads return!
	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_add_nc_u32_e32   v36, 24576, v1
	v_add_nc_u32_e32   v37, 28672, v1

	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(10)
	ds_store_b128      v56, v[8:11]  offset:2048
	s_waitcnt          vmcnt(9)
	ds_store_b128      v57, v[12:15] offset:4096
	s_waitcnt          vmcnt(8)
	ds_store_b128      v58, v[16:19] offset:6144

	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(6)
	ds_store_b128      v56, v[24:27] offset:10240
	s_waitcnt          vmcnt(5)
	ds_store_b128      v57, v[28:31] offset:12288
	s_waitcnt          vmcnt(4)
	ds_store_b128      v58, v[32:35] offset:14336

	// Batch 2: fire last 4 loads (8 KiB of x) into v[4:19] while draining v[40:55]!
	global_load_b128   v[4:7],   v36, s[8:9]
	global_load_b128   v[8:11],  v36, s[8:9] offset:2048
	global_load_b128   v[12:15], v37, s[8:9]
	global_load_b128   v[16:19], v37, s[8:9] offset:2048

	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[40:43] offset:16384
	s_waitcnt          vmcnt(6)
	ds_store_b128      v56, v[44:47] offset:18432
	s_waitcnt          vmcnt(5)
	ds_store_b128      v57, v[48:51] offset:20480
	s_waitcnt          vmcnt(4)
	ds_store_b128      v58, v[52:55] offset:22528

	// Compute lane x-LDS read offset v3 while last 4 loads return
	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[4:7]   offset:24576
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[8:11]  offset:26624
	s_waitcnt          vmcnt(1)
	ds_store_b128      v57, v[12:15] offset:28672
	s_waitcnt          vmcnt(0)
	ds_store_b128      v58, v[16:19] offset:30720

	v_lshlrev_b32_e32  v1, 4, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
.else
	s_lshr_b32         s14, s12, 11
.L\kname\()_lds_fill:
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
	s_cbranch_scc1     .L\kname\()_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18
.endif

	// Fire ALL 12 coalesced glc dlc slc weight+scale loads BEFORE s_barrier
	global_load_b128   v[4:7],   v1, s[4:5] glc dlc slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:512 glc dlc slc
	global_load_b32    v12,      v2, s[4:5] offset:1024 glc dlc slc

	global_load_b128   v[13:16], v1, s[4:5] offset:1152 glc dlc slc
	global_load_b128   v[17:20], v1, s[4:5] offset:1664 glc dlc slc
	global_load_b32    v21,      v2, s[4:5] offset:2176 glc dlc slc

	global_load_b128   v[22:25], v1, s[4:5] offset:2304 glc dlc slc
	global_load_b128   v[26:29], v1, s[4:5] offset:2816 glc dlc slc
	global_load_b32    v30,      v2, s[4:5] offset:3328 glc dlc slc

	v_add_nc_u32_e32   v1, 3456, v1
	v_add_nc_u32_e32   v2, 3456, v2
	global_load_b128   v[31:34], v1, s[4:5] glc dlc slc
	global_load_b128   v[35:38], v1, s[4:5] offset:512 glc dlc slc
	global_load_b32    v39,      v2, s[4:5] offset:1024 glc dlc slc

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	V19_DRAIN_SLOT 9, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12
	V19_DRAIN_SLOT 6, 0, v13, v14, v15, v16, v17, v18, v19, v20, v21
	V19_DRAIN_SLOT 3, 0, v22, v23, v24, v25, v26, v27, v28, v29, v30
	V19_DRAIN_SLOT 0, 1, v31, v32, v33, v34, v35, v36, v37, v38, v39

.if \use_dpp == 1
	DPP_WAVE32_REDUCE  v56, v59, s17, s18
.else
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
.endif

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 61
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

// 2w (64 thr, 4096 WGs, 32 KiB LDS) macro
.macro DEFINE_V22_2W kname, wgp_mode
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 1, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)
	// 64 threads * 16 B = 1024 B/load, 4096 B/iter x 8 iters = 32 KiB
	s_mov_b32          s14, 8
.L\kname\()_lds_fill:
	global_load_b128   v[40:43], v1, s[8:9]
	global_load_b128   v[44:47], v1, s[8:9] offset:1024
	global_load_b128   v[48:51], v1, s[8:9] offset:2048
	global_load_b128   v[52:55], v1, s[8:9] offset:3072

	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v59, 10, v1
	v_xor_b32_e32      v2, v2, v59
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	v_xor_b32_e32      v56, 0x10, v2
	v_xor_b32_e32      v57, 0x20, v2
	v_xor_b32_e32      v58, 0x30, v2

	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[40:43]
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[44:47] offset:1024
	s_waitcnt          vmcnt(1)
	ds_store_b128      v57, v[48:51] offset:2048
	s_waitcnt          vmcnt(0)
	ds_store_b128      v58, v[52:55] offset:3072

	v_add_nc_u32_e32   v1, 4096, v1
	s_sub_u32          s14, s14, 1
	s_cmp_gt_u32       s14, 0
	s_cbranch_scc1     .L\kname\()_lds_fill

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_lshlrev_b32_e32  v2, 2, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	global_load_b128   v[4:7],   v1, s[4:5] glc dlc slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:512 glc dlc slc
	global_load_b32    v12,      v2, s[4:5] offset:1024 glc dlc slc

	global_load_b128   v[13:16], v1, s[4:5] offset:1152 glc dlc slc
	global_load_b128   v[17:20], v1, s[4:5] offset:1664 glc dlc slc
	global_load_b32    v21,      v2, s[4:5] offset:2176 glc dlc slc

	global_load_b128   v[22:25], v1, s[4:5] offset:2304 glc dlc slc
	global_load_b128   v[26:29], v1, s[4:5] offset:2816 glc dlc slc
	global_load_b32    v30,      v2, s[4:5] offset:3328 glc dlc slc

	v_add_nc_u32_e32   v1, 3456, v1
	v_add_nc_u32_e32   v2, 3456, v2
	global_load_b128   v[31:34], v1, s[4:5] glc dlc slc
	global_load_b128   v[35:38], v1, s[4:5] offset:512 glc dlc slc
	global_load_b32    v39,      v2, s[4:5] offset:1024 glc dlc slc

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

	V19_DRAIN_SLOT 9, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v12
	V19_DRAIN_SLOT 6, 0, v13, v14, v15, v16, v17, v18, v19, v20, v21
	V19_DRAIN_SLOT 3, 0, v22, v23, v24, v25, v26, v27, v28, v29, v30
	V19_DRAIN_SLOT 0, 1, v31, v32, v33, v34, v35, v36, v37, v38, v39

	DPP_WAVE32_REDUCE  v56, v59, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 61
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

DEFINE_V22_4W_FAST gemv_q4_split_v22a, 1, 0, 0, 0
DEFINE_V22_2W      gemv_q4_split_v22b, 0
DEFINE_V22_2W      gemv_q4_split_v22c, 1
DEFINE_V22_4W_FAST gemv_q4_split_v22d, 0, 1, 1, 0
DEFINE_V22_4W_FAST gemv_q4_split_v22e, 1, 1, 1, 0
DEFINE_V22_4W_FAST gemv_q4_split_v22f, 0, 1, 1, 1

// ============================================================================
// Kernels 46-51 (v23a..v23f): 9 x global_load_b128 row-packed [512B all_scales]
//   [8 x 512B qs] = 4608 B/row (exact 4.500 bpw, ZERO global_load_b32, -25% VMEM
//   ops!) + unrolled 12+4 LDS fill + zero-LDS DPP reduction + VOPD dual-issue +
//   early-start vmcnt(7/5/3/1) + strided-bank row mapping!
// ============================================================================
.macro Q4_V23_WORD qreg, x0, x1, x2, x3, x4, x5, x6, x7
	// v57 (odd) = dot_even, v58 (even) = dot_odd, v59 = sum_x
	// v60 = nib_even, v61 = nib_odd, v62..v65 = tmp (0 bank conflicts!)
	v_and_b32_e32        v60, s19, \qreg
	v_lshrrev_b32_e32    v61, 4, \qreg
	v_and_b32_e32        v61, s19, v61

	v_cvt_f32_ubyte0_e32 v62, v60
	v_cvt_f32_ubyte0_e32 v63, v61
	v_cvt_f32_ubyte1_e32 v64, v60
	v_cvt_f32_ubyte1_e32 v65, v61
	v_dual_fmac_f32      v57, v62, \x0 :: v_dual_fmac_f32 v58, v63, \x1
	v_dual_fmac_f32      v57, v64, \x2 :: v_dual_fmac_f32 v58, v65, \x3

	v_cvt_f32_ubyte2_e32 v62, v60
	v_cvt_f32_ubyte2_e32 v63, v61
	v_cvt_f32_ubyte3_e32 v64, v60
	v_cvt_f32_ubyte3_e32 v65, v61
	v_dual_fmac_f32      v57, v62, \x4 :: v_dual_fmac_f32 v58, v63, \x5
	v_dual_fmac_f32      v57, v64, \x6 :: v_dual_fmac_f32 v58, v65, \x7

	v_dual_add_f32       v63, \x0, \x1 :: v_dual_add_f32 v62, \x2, \x3
	v_dual_add_f32       v65, \x4, \x5 :: v_dual_add_f32 v64, \x6, \x7
	v_dual_add_f32       v63, v63, v65 :: v_dual_add_f32 v62, v62, v64
	v_add_f32_e32        v59, v59, v63
	v_add_f32_e32        v59, v59, v62
.endm

.macro V23_DRAIN_SLOT vmc_a, vmc_b, is_last, use_vopd, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc
	s_waitcnt          vmcnt(\vmc_a)
	s_waitcnt          lgkmcnt(0)

	// Block 0 (2*l)
.if \use_vopd == 1
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0
	v_mov_b32_e32      v59, 0

	Q4_V23_WORD        \qa0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 64, 80

	Q4_V23_WORD        \qa1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 96, 112

	Q4_V23_WORD        \qa2, v40, v41, v42, v43, v44, v45, v46, v47

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_V23_WORD        \qa3, v48, v49, v50, v51, v52, v53, v54, v55
	v_add_f32_e32      v57, v57, v58
	v_cvt_f32_f16_e32  v62, \sc\().l
	v_fma_f32          v57, s16, v59, v57
	v_fma_f32          v56, v62, v57, v56

	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48
.if \vmc_b != \vmc_a
	s_waitcnt          vmcnt(\vmc_b)
.endif
	s_waitcnt          lgkmcnt(0)

	// Block 1 (2*l + 1)
	v_mov_b32_e32      v57, 0
	v_mov_b32_e32      v58, 0
	v_mov_b32_e32      v59, 0

	Q4_V23_WORD        \qb0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 64, 80

	Q4_V23_WORD        \qb1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 96, 112

	Q4_V23_WORD        \qb2, v40, v41, v42, v43, v44, v45, v46, v47

.if \is_last == 0
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)
.else
	s_waitcnt          lgkmcnt(0)
.endif

	Q4_V23_WORD        \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_add_f32_e32      v57, v57, v58
	v_cvt_f32_f16_e32  v62, \sc\().h
	v_fma_f32          v57, s16, v59, v57
	v_fma_f32          v56, v62, v57, v56

.if \is_last == 0
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48
.endif
.else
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
.if \vmc_b != \vmc_a
	s_waitcnt          vmcnt(\vmc_b)
.endif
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
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)
.else
	s_waitcnt          lgkmcnt(0)
.endif

	Q4_ACCUM_WORD_REGS v57, v58, v59, \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_cvt_f32_f16_e32  v60, \sc\().h
	v_fma_f32          v57, s16, v58, v57
	v_fma_f32          v56, v60, v57, v56

.if \is_last == 0
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48
.endif
.endif
.endm

.macro DEFINE_V23_9XB128 kname, wgp_mode, use_vopd, early_vm, strided_rows, vgpr_cnt
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
.if \strided_rows == 1
	// Interleave 4 waves across 4 quarters of M: row = wave * (M/4) + s2
	v_readfirstlane_b32 s3, v1
.else
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
.endif
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)
.if \strided_rows == 1
	s_lshr_b32         s14, s13, 2
	s_mul_i32          s3, s3, s14
	s_add_u32          s3, s3, s2
.endif

	// Unrolled 12+4 deep L2->LDS fill (uses v[4:35] + v[40:55])
	v_add_nc_u32_e32   v36, 4096,  v1
	v_add_nc_u32_e32   v37, 8192,  v1
	v_add_nc_u32_e32   v38, 12288, v1
	v_add_nc_u32_e32   v39, 16384, v1
	v_add_nc_u32_e32   v59, 20480, v1

	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v36, s[8:9]
	global_load_b128   v[16:19], v36, s[8:9] offset:2048

	global_load_b128   v[20:23], v37, s[8:9]
	global_load_b128   v[24:27], v37, s[8:9] offset:2048
	global_load_b128   v[28:31], v38, s[8:9]
	global_load_b128   v[32:35], v38, s[8:9] offset:2048

	global_load_b128   v[40:43], v39, s[8:9]
	global_load_b128   v[44:47], v39, s[8:9] offset:2048
	global_load_b128   v[48:51], v59, s[8:9]
	global_load_b128   v[52:55], v59, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v60, 10, v1
	v_xor_b32_e32      v2, v2, v60
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	v_xor_b32_e32      v56, 0x20, v2
	v_xor_b32_e32      v57, 0x40, v2
	v_xor_b32_e32      v58, 0x60, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_add_nc_u32_e32   v36, 24576, v1
	v_add_nc_u32_e32   v37, 28672, v1

	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(10)
	ds_store_b128      v56, v[8:11]  offset:2048
	s_waitcnt          vmcnt(9)
	ds_store_b128      v57, v[12:15] offset:4096
	s_waitcnt          vmcnt(8)
	ds_store_b128      v58, v[16:19] offset:6144

	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(6)
	ds_store_b128      v56, v[24:27] offset:10240
	s_waitcnt          vmcnt(5)
	ds_store_b128      v57, v[28:31] offset:12288
	s_waitcnt          vmcnt(4)
	ds_store_b128      v58, v[32:35] offset:14336

	global_load_b128   v[4:7],   v36, s[8:9]
	global_load_b128   v[8:11],  v36, s[8:9] offset:2048
	global_load_b128   v[12:15], v37, s[8:9]
	global_load_b128   v[16:19], v37, s[8:9] offset:2048

	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[40:43] offset:16384
	s_waitcnt          vmcnt(6)
	ds_store_b128      v56, v[44:47] offset:18432
	s_waitcnt          vmcnt(5)
	ds_store_b128      v57, v[48:51] offset:20480
	s_waitcnt          vmcnt(4)
	ds_store_b128      v58, v[52:55] offset:22528

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[4:7]   offset:24576
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[8:11]  offset:26624
	s_waitcnt          vmcnt(1)
	ds_store_b128      v57, v[12:15] offset:28672
	s_waitcnt          vmcnt(0)
	ds_store_b128      v58, v[16:19] offset:30720

	v_lshlrev_b32_e32  v1, 4, v0
	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
.if \use_vopd == 1
	s_mov_b32          s19, 0x0f0f0f0f
.endif

	// Fire ONLY 9 pure global_load_b128s (ZERO global_load_b32!) BEFORE s_barrier!
	global_load_b128   v[36:39], v1, s[4:5]             glc dlc slc
	global_load_b128   v[4:7],   v1, s[4:5] offset:512  glc dlc slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[12:15], v1, s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[16:19], v1, s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[20:23], v1, s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[24:27], v1, s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[28:31], v1, s[4:5] offset:3584 glc dlc slc
	v_add_nc_u32_e32   v1, 4096, v1
	global_load_b128   v[32:35], v1, s[4:5]             glc dlc slc

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v59, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v59, 48, 51, 52, 55, 32, 48

.if \early_vm == 1
	V23_DRAIN_SLOT 7, 6, 0, \use_vopd, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v36
	V23_DRAIN_SLOT 5, 4, 0, \use_vopd, v12, v13, v14, v15, v16, v17, v18, v19, v37
	V23_DRAIN_SLOT 3, 2, 0, \use_vopd, v20, v21, v22, v23, v24, v25, v26, v27, v38
	V23_DRAIN_SLOT 1, 0, 1, \use_vopd, v28, v29, v30, v31, v32, v33, v34, v35, v39
.else
	V23_DRAIN_SLOT 6, 6, 0, \use_vopd, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v36
	V23_DRAIN_SLOT 4, 4, 0, \use_vopd, v12, v13, v14, v15, v16, v17, v18, v19, v37
	V23_DRAIN_SLOT 2, 2, 0, \use_vopd, v20, v21, v22, v23, v24, v25, v26, v27, v38
	V23_DRAIN_SLOT 0, 0, 1, \use_vopd, v28, v29, v30, v31, v32, v33, v34, v35, v39
.endif

	DPP_WAVE32_REDUCE  v56, v59, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v59, s18
	global_store_b32   v59, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr \vgpr_cnt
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

DEFINE_V23_9XB128 gemv_q4_split_v23a, 0, 0, 0, 0, 61
DEFINE_V23_9XB128 gemv_q4_split_v23b, 0, 1, 0, 0, 66
DEFINE_V23_9XB128 gemv_q4_split_v23c, 0, 0, 1, 0, 61
DEFINE_V23_9XB128 gemv_q4_split_v23d, 0, 0, 0, 1, 61
DEFINE_V23_9XB128 gemv_q4_split_v23e, 1, 0, 0, 0, 61
DEFINE_V23_9XB128 gemv_q4_split_v23f, 0, 1, 1, 0, 66

// ============================================================================
// Kernels 52-57 (v24a..v24f): Push toward 245 GB/s (95%+ of 256 GB/s pin BW!)
//   - Q4_V24_WORD: tighter VOPD (dual and/lshr + dual sum_x accum into v59/v66)
//   - v24b/c: Straight-line zero-bubble R=2 (1024 WGs, 2x less L2->LDS traffic,
//             18 x global_load_b128 rolling 9-deep, 71 VGPRs <= 72 granule)
//   - v24d/e: 8w/256 thr R=1 (1024 WGs, 16 waves/CU, 2-pass LDS fill, 9xb128+VOPD)
//   - v24f  : v23b with glc slc cache policy check
// ============================================================================
.macro Q4_V24_WORD qreg, x0, x1, x2, x3, x4, x5, x6, x7
	// v57(odd)=dot_even, v58(even)=dot_odd, v59(odd)=sumx_a, v66(even)=sumx_b
	// v60(even)=nib_even, v61(odd)=nib_odd, v62..v65=tmp (0 bank conflicts!)
	v_and_b32_e32        v60, s19, \qreg
	v_lshrrev_b32_e32    v61, 4, \qreg
	v_and_b32_e32        v61, s19, v61

	v_cvt_f32_ubyte0_e32 v62, v60
	v_cvt_f32_ubyte0_e32 v63, v61
	v_cvt_f32_ubyte1_e32 v64, v60
	v_cvt_f32_ubyte1_e32 v65, v61
	v_dual_fmac_f32      v57, v62, \x0 :: v_dual_fmac_f32 v58, v63, \x1
	v_dual_fmac_f32      v57, v64, \x2 :: v_dual_fmac_f32 v58, v65, \x3

	v_cvt_f32_ubyte2_e32 v62, v60
	v_cvt_f32_ubyte2_e32 v63, v61
	v_cvt_f32_ubyte3_e32 v64, v60
	v_cvt_f32_ubyte3_e32 v65, v61
	v_dual_fmac_f32      v57, v62, \x4 :: v_dual_fmac_f32 v58, v63, \x5
	v_dual_fmac_f32      v57, v64, \x6 :: v_dual_fmac_f32 v58, v65, \x7

	v_dual_add_f32       v63, \x0, \x1 :: v_dual_add_f32 v62, \x2, \x3
	v_dual_add_f32       v65, \x4, \x5 :: v_dual_add_f32 v64, \x6, \x7
	v_dual_add_f32       v63, v63, v65 :: v_dual_add_f32 v62, v62, v64
	v_dual_add_f32       v59, v59, v63 :: v_dual_add_f32 v66, v66, v62
.endm

// Tight VOPD slot macro supporting optional Row-0 -> Row-1 reset (reset_x=1)
.macro V24_SLOT vmc, is_last, reset_x, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc
	s_waitcnt          vmcnt(\vmc)
	s_waitcnt          lgkmcnt(0)

	// Block 0 (2*l)
	v_dual_mov_b32     v57, 0 :: v_dual_mov_b32 v58, 0
	v_dual_mov_b32     v59, 0 :: v_dual_mov_b32 v66, 0

	Q4_V24_WORD        \qa0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 64, 80

	Q4_V24_WORD        \qa1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 96, 112

	Q4_V24_WORD        \qa2, v40, v41, v42, v43, v44, v45, v46, v47

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_V24_WORD        \qa3, v48, v49, v50, v51, v52, v53, v54, v55
	v_dual_add_f32     v57, v57, v58 :: v_dual_add_f32 v66, v66, v59
	v_cvt_f32_f16_e32  v62, \sc\().l
	v_fma_f32          v57, s16, v66, v57
	v_fma_f32          v56, v62, v57, v56

	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48
	s_waitcnt          lgkmcnt(0)

	// Block 1 (2*l + 1)
	v_dual_mov_b32     v57, 0 :: v_dual_mov_b32 v58, 0
	v_dual_mov_b32     v59, 0 :: v_dual_mov_b32 v66, 0

	Q4_V24_WORD        \qb0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 64, 80

	Q4_V24_WORD        \qb1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 96, 112

	Q4_V24_WORD        \qb2, v40, v41, v42, v43, v44, v45, v46, v47

.if \is_last == 0
.if \reset_x == 1
	v_mov_b32_e32      v3, v71
.else
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
.endif
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)
.else
	s_waitcnt          lgkmcnt(0)
.endif

	Q4_V24_WORD        \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_dual_add_f32     v57, v57, v58 :: v_dual_add_f32 v66, v66, v59
	v_cvt_f32_f16_e32  v62, \sc\().h
	v_fma_f32          v57, s16, v66, v57
	v_fma_f32          v56, v62, v57, v56

.if \is_last == 0
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48
.endif
.endm

// v24a (4w R=1 tight VOPD + glc dlc slc) & v24f (same + glc slc)
.macro DEFINE_V24_R1 kname, cpol
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	v_add_nc_u32_e32   v36, 4096,  v1
	v_add_nc_u32_e32   v37, 8192,  v1
	v_add_nc_u32_e32   v38, 12288, v1
	v_add_nc_u32_e32   v39, 16384, v1
	v_add_nc_u32_e32   v59, 20480, v1

	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v36, s[8:9]
	global_load_b128   v[16:19], v36, s[8:9] offset:2048

	global_load_b128   v[20:23], v37, s[8:9]
	global_load_b128   v[24:27], v37, s[8:9] offset:2048
	global_load_b128   v[28:31], v38, s[8:9]
	global_load_b128   v[32:35], v38, s[8:9] offset:2048

	global_load_b128   v[40:43], v39, s[8:9]
	global_load_b128   v[44:47], v39, s[8:9] offset:2048
	global_load_b128   v[48:51], v59, s[8:9]
	global_load_b128   v[52:55], v59, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v60, 10, v1
	v_xor_b32_e32      v2, v2, v60
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	v_xor_b32_e32      v56, 0x20, v2
	v_xor_b32_e32      v57, 0x40, v2
	v_xor_b32_e32      v58, 0x60, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_add_nc_u32_e32   v36, 24576, v1
	v_add_nc_u32_e32   v37, 28672, v1

	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(10)
	ds_store_b128      v56, v[8:11]  offset:2048
	s_waitcnt          vmcnt(9)
	ds_store_b128      v57, v[12:15] offset:4096
	s_waitcnt          vmcnt(8)
	ds_store_b128      v58, v[16:19] offset:6144

	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(6)
	ds_store_b128      v56, v[24:27] offset:10240
	s_waitcnt          vmcnt(5)
	ds_store_b128      v57, v[28:31] offset:12288
	s_waitcnt          vmcnt(4)
	ds_store_b128      v58, v[32:35] offset:14336

	global_load_b128   v[4:7],   v36, s[8:9]
	global_load_b128   v[8:11],  v36, s[8:9] offset:2048
	global_load_b128   v[12:15], v37, s[8:9]
	global_load_b128   v[16:19], v37, s[8:9] offset:2048

	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[40:43] offset:16384
	s_waitcnt          vmcnt(6)
	ds_store_b128      v56, v[44:47] offset:18432
	s_waitcnt          vmcnt(5)
	ds_store_b128      v57, v[48:51] offset:20480
	s_waitcnt          vmcnt(4)
	ds_store_b128      v58, v[52:55] offset:22528

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[4:7]   offset:24576
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[8:11]  offset:26624
	s_waitcnt          vmcnt(1)
	ds_store_b128      v57, v[12:15] offset:28672
	s_waitcnt          vmcnt(0)
	ds_store_b128      v58, v[16:19] offset:30720

	v_lshlrev_b32_e32  v1, 4, v0
	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	global_load_b128   v[36:39], v1, s[4:5]             \cpol
	global_load_b128   v[4:7],   v1, s[4:5] offset:512  \cpol
	global_load_b128   v[8:11],  v1, s[4:5] offset:1024 \cpol
	global_load_b128   v[12:15], v1, s[4:5] offset:1536 \cpol
	global_load_b128   v[16:19], v1, s[4:5] offset:2048 \cpol
	global_load_b128   v[20:23], v1, s[4:5] offset:2560 \cpol
	global_load_b128   v[24:27], v1, s[4:5] offset:3072 \cpol
	global_load_b128   v[28:31], v1, s[4:5] offset:3584 \cpol
	v_add_nc_u32_e32   v1, 4096, v1
	global_load_b128   v[32:35], v1, s[4:5]             \cpol

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48

	V24_SLOT 6, 0, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v36
	V24_SLOT 4, 0, 0, v12, v13, v14, v15, v16, v17, v18, v19, v37
	V24_SLOT 2, 0, 0, v20, v21, v22, v23, v24, v25, v26, v27, v38
	V24_SLOT 0, 1, 0, v28, v29, v30, v31, v32, v33, v34, v35, v39

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 67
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
.endm

// v24b/c: Straight-line zero-bubble R=2 (1024 WGs, 8 rows/WG, 71 VGPRs <= 72 granule)
.macro DEFINE_V24_R2 kname, wgp_mode
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	s_lshl_b32         s3, s3, 1          // R=2: row0 = (s2*4 + wave)*2
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	v_add_nc_u32_e32   v36, 4096,  v1
	v_add_nc_u32_e32   v37, 8192,  v1
	v_add_nc_u32_e32   v38, 12288, v1
	v_add_nc_u32_e32   v39, 16384, v1
	v_add_nc_u32_e32   v59, 20480, v1

	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v36, s[8:9]
	global_load_b128   v[16:19], v36, s[8:9] offset:2048

	global_load_b128   v[20:23], v37, s[8:9]
	global_load_b128   v[24:27], v37, s[8:9] offset:2048
	global_load_b128   v[28:31], v38, s[8:9]
	global_load_b128   v[32:35], v38, s[8:9] offset:2048

	global_load_b128   v[40:43], v39, s[8:9]
	global_load_b128   v[44:47], v39, s[8:9] offset:2048
	global_load_b128   v[48:51], v59, s[8:9]
	global_load_b128   v[52:55], v59, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v60, 10, v1
	v_xor_b32_e32      v2, v2, v60
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	v_xor_b32_e32      v56, 0x20, v2
	v_xor_b32_e32      v57, 0x40, v2
	v_xor_b32_e32      v58, 0x60, v2

	// s[4:5] = Row 0 base, s[6:7] = Row 1 base (= s[4:5] + row_bytes)
	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18
	s_add_u32          s6, s4, s14
	s_addc_u32         s7, s5, 0

	v_add_nc_u32_e32   v36, 24576, v1
	v_add_nc_u32_e32   v37, 28672, v1

	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(10)
	ds_store_b128      v56, v[8:11]  offset:2048
	s_waitcnt          vmcnt(9)
	ds_store_b128      v57, v[12:15] offset:4096
	s_waitcnt          vmcnt(8)
	ds_store_b128      v58, v[16:19] offset:6144

	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(6)
	ds_store_b128      v56, v[24:27] offset:10240
	s_waitcnt          vmcnt(5)
	ds_store_b128      v57, v[28:31] offset:12288
	s_waitcnt          vmcnt(4)
	ds_store_b128      v58, v[32:35] offset:14336

	global_load_b128   v[4:7],   v36, s[8:9]
	global_load_b128   v[8:11],  v36, s[8:9] offset:2048
	global_load_b128   v[12:15], v37, s[8:9]
	global_load_b128   v[16:19], v37, s[8:9] offset:2048

	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[40:43] offset:16384
	s_waitcnt          vmcnt(6)
	ds_store_b128      v56, v[44:47] offset:18432
	s_waitcnt          vmcnt(5)
	ds_store_b128      v57, v[48:51] offset:20480
	s_waitcnt          vmcnt(4)
	ds_store_b128      v58, v[52:55] offset:22528

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59
	v_mov_b32_e32      v71, v3

	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[4:7]   offset:24576
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[8:11]  offset:26624
	s_waitcnt          vmcnt(1)
	ds_store_b128      v57, v[12:15] offset:28672
	s_waitcnt          vmcnt(0)
	ds_store_b128      v58, v[16:19] offset:30720

	v_lshlrev_b32_e32  v1, 4, v0
	v_add_nc_u32_e32   v2, 4096, v1
	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	// Fire Row 0 (9 x global_load_b128) BEFORE s_barrier
	global_load_b128   v[36:39], v1, s[4:5]             glc dlc slc
	global_load_b128   v[4:7],   v1, s[4:5] offset:512  glc dlc slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[12:15], v1, s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[16:19], v1, s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[20:23], v1, s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[24:27], v1, s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[28:31], v1, s[4:5] offset:3584 glc dlc slc
	global_load_b128   v[32:35], v2, s[4:5]             glc dlc slc

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48

	// Row 0 Slot 0 -> immediately prefetch Row 1 scales (v[67:70]) + Slot 0 (3 loads)
	V24_SLOT 6, 0, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v36
	global_load_b128   v[67:70], v1, s[6:7]             glc dlc slc
	global_load_b128   v[4:7],   v1, s[6:7] offset:512  glc dlc slc
	global_load_b128   v[8:11],  v1, s[6:7] offset:1024 glc dlc slc

	// Row 0 Slot 1 -> immediately prefetch Row 1 Slot 1 (2 loads)
	V24_SLOT 7, 0, 0, v12, v13, v14, v15, v16, v17, v18, v19, v37
	global_load_b128   v[12:15], v1, s[6:7] offset:1536 glc dlc slc
	global_load_b128   v[16:19], v1, s[6:7] offset:2048 glc dlc slc

	// Row 0 Slot 2 -> immediately prefetch Row 1 Slot 2 (2 loads)
	V24_SLOT 7, 0, 0, v20, v21, v22, v23, v24, v25, v26, v27, v38
	global_load_b128   v[20:23], v1, s[6:7] offset:2560 glc dlc slc
	global_load_b128   v[24:27], v1, s[6:7] offset:3072 glc dlc slc

	// Row 0 Slot 3 (reset_x=1 prefetches Row 1 Slot 0 x!) -> prefetch Row 1 Slot 3 (2 loads)
	V24_SLOT 7, 0, 1, v28, v29, v30, v31, v32, v33, v34, v35, v39
	global_load_b128   v[28:31], v1, s[6:7] offset:3584 glc dlc slc
	global_load_b128   v[32:35], v2, s[6:7]             glc dlc slc

	// Reduce + store Row 0 (zero LDS, preserves exec_lo!)
	DPP_WAVE32_REDUCE  v56, v62, s17, s18
	s_mov_b32          s22, exec_lo
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_skip_r0
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_skip_r0:
	s_mov_b32          exec_lo, s22
	s_add_u32          s3, s3, 1
	v_mov_b32_e32      v56, 0

	// Row 1 Drain (6 -> 4 -> 2 -> 0)
	V24_SLOT 6, 0, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v67
	V24_SLOT 4, 0, 0, v12, v13, v14, v15, v16, v17, v18, v19, v68
	V24_SLOT 2, 0, 0, v20, v21, v22, v23, v24, v25, v26, v27, v69
	V24_SLOT 0, 1, 0, v28, v29, v30, v31, v32, v33, v34, v35, v70

	DPP_WAVE32_REDUCE  v56, v62, s17, s18
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 72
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

// v24d/e: 8w (256 thr, 1024 WGs, 16 waves/CU, 2-pass LDS fill, 9xb128 + VOPD + DPP)
.macro DEFINE_V24_8W kname, wgp_mode
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 3, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	s_waitcnt          lgkmcnt(0)

	// Single 8-deep unrolled 32 KiB L2->LDS fill (256 thr * 16 B * 8 = 32 KiB!)
	v_add_nc_u32_e32   v36, 4096,  v1
	v_add_nc_u32_e32   v37, 8192,  v1
	v_add_nc_u32_e32   v38, 12288, v1
	v_add_nc_u32_e32   v39, 16384, v1
	v_add_nc_u32_e32   v59, 20480, v1
	v_add_nc_u32_e32   v60, 24576, v1
	v_add_nc_u32_e32   v61, 28672, v1

	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v36, s[8:9]
	global_load_b128   v[12:15], v37, s[8:9]
	global_load_b128   v[16:19], v38, s[8:9]
	global_load_b128   v[20:23], v39, s[8:9]
	global_load_b128   v[24:27], v59, s[8:9]
	global_load_b128   v[28:31], v60, s[8:9]
	global_load_b128   v[32:35], v61, s[8:9]

	v_lshrrev_b32_e32  v2, 7, v1
	v_lshrrev_b32_e32  v62, 10, v1
	v_xor_b32_e32      v2, v2, v62
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2
	v_xor_b32_e32      v56, 0x40, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v62, 7, v3
	v_lshrrev_b32_e32  v63, 10, v3
	v_xor_b32_e32      v62, v62, v63
	v_and_b32_e32      v62, 7, v62
	v_lshlrev_b32_e32  v62, 4, v62
	v_or_b32_e32       v3, v3, v62

	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(6)
	ds_store_b128      v56, v[8:11]  offset:4096
	s_waitcnt          vmcnt(5)
	ds_store_b128      v2,  v[12:15] offset:8192
	s_waitcnt          vmcnt(4)
	ds_store_b128      v56, v[16:19] offset:12288
	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[20:23] offset:16384
	s_waitcnt          vmcnt(2)
	ds_store_b128      v56, v[24:27] offset:20480
	s_waitcnt          vmcnt(1)
	ds_store_b128      v2,  v[28:31] offset:24576
	s_waitcnt          vmcnt(0)
	ds_store_b128      v56, v[32:35] offset:28672

	v_lshlrev_b32_e32  v1, 4, v0
	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	global_load_b128   v[36:39], v1, s[4:5]             glc dlc slc
	global_load_b128   v[4:7],   v1, s[4:5] offset:512  glc dlc slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[12:15], v1, s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[16:19], v1, s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[20:23], v1, s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[24:27], v1, s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[28:31], v1, s[4:5] offset:3584 glc dlc slc
	v_add_nc_u32_e32   v1, 4096, v1
	global_load_b128   v[32:35], v1, s[4:5]             glc dlc slc

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48

	V24_SLOT 6, 0, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v36
	V24_SLOT 4, 0, 0, v12, v13, v14, v15, v16, v17, v18, v19, v37
	V24_SLOT 2, 0, 0, v20, v21, v22, v23, v24, v25, v26, v27, v38
	V24_SLOT 0, 1, 0, v28, v29, v30, v31, v32, v33, v34, v35, v39

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 67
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

DEFINE_V24_R1 gemv_q4_split_v24a, "glc dlc slc"
DEFINE_V24_R2 gemv_q4_split_v24b, 0
DEFINE_V24_R2 gemv_q4_split_v24c, 1
DEFINE_V24_8W gemv_q4_split_v24d, 0
DEFINE_V24_8W gemv_q4_split_v24e, 1
DEFINE_V24_R1 gemv_q4_split_v24f, "glc slc"

// ============================================================================
// Kernels 58-62 (v25b..v25f): Single 16-deep L2->LDS burst (ALL 32 KiB of x in
//   v[4:67] at once!) + ALL 9 LPDDR5X weight+scale b128 loads fired EARLY into
//   v[4:39] BEFORE the last 7 x loads (v[40:67]) even finish draining to LDS!
//   72 VGPRs exact (same 72-VGPR granule -> 2 WGs/CU = 8 waves/CU).
// ============================================================================
.macro V24_SLOT_EARLY vmc_a, vmc_b, is_last, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc
	s_waitcnt          vmcnt(\vmc_a)
	s_waitcnt          lgkmcnt(0)

	v_dual_mov_b32     v57, 0 :: v_dual_mov_b32 v58, 0
	v_dual_mov_b32     v59, 0 :: v_dual_mov_b32 v66, 0

	Q4_V24_WORD        \qa0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 64, 80

	Q4_V24_WORD        \qa1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 96, 112

	Q4_V24_WORD        \qa2, v40, v41, v42, v43, v44, v45, v46, v47

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_V24_WORD        \qa3, v48, v49, v50, v51, v52, v53, v54, v55
	v_dual_add_f32     v57, v57, v58 :: v_dual_add_f32 v66, v66, v59
.if \vmc_b != \vmc_a
	s_waitcnt          vmcnt(\vmc_b)
.endif
	v_cvt_f32_f16_e32  v62, \sc\().l
	v_fma_f32          v57, s16, v66, v57
	v_fma_f32          v56, v62, v57, v56

	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48
	s_waitcnt          lgkmcnt(0)

	v_dual_mov_b32     v57, 0 :: v_dual_mov_b32 v58, 0
	v_dual_mov_b32     v59, 0 :: v_dual_mov_b32 v66, 0

	Q4_V24_WORD        \qb0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 64, 80

	Q4_V24_WORD        \qb1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 96, 112

	Q4_V24_WORD        \qb2, v40, v41, v42, v43, v44, v45, v46, v47

.if \is_last == 0
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)
.else
	s_waitcnt          lgkmcnt(0)
.endif

	Q4_V24_WORD        \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_dual_add_f32     v57, v57, v58 :: v_dual_add_f32 v66, v66, v59
	v_cvt_f32_f16_e32  v62, \sc\().h
	v_fma_f32          v57, s16, v66, v57
	v_fma_f32          v56, v62, v57, v56

.if \is_last == 0
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48
.endif
.endm

.macro DEFINE_V25_16BURST kname, wgp_mode, early_vm, cpol
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	// Precompute all 7 base offsets into v68..v71 (reused cleanly)
	v_add_nc_u32_e32   v68, 4096,  v1
	v_add_nc_u32_e32   v69, 8192,  v1
	v_add_nc_u32_e32   v70, 12288, v1
	v_add_nc_u32_e32   v71, 16384, v1

	s_waitcnt          lgkmcnt(0)

	// SINGLE 16-DEEP L2 BURST: ALL 32 KiB of x in flight at once in v[4:67]!
	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v68, s[8:9]
	global_load_b128   v[16:19], v68, s[8:9] offset:2048

	global_load_b128   v[20:23], v69, s[8:9]
	global_load_b128   v[24:27], v69, s[8:9] offset:2048
	global_load_b128   v[28:31], v70, s[8:9]
	global_load_b128   v[32:35], v70, s[8:9] offset:2048

	v_add_nc_u32_e32   v68, 16384, v68
	v_add_nc_u32_e32   v69, 16384, v69
	v_add_nc_u32_e32   v70, 16384, v70

	global_load_b128   v[36:39], v71, s[8:9]
	global_load_b128   v[40:43], v71, s[8:9] offset:2048
	global_load_b128   v[44:47], v68, s[8:9]
	global_load_b128   v[48:51], v68, s[8:9] offset:2048

	global_load_b128   v[52:55], v69, s[8:9]
	global_load_b128   v[56:59], v69, s[8:9] offset:2048
	global_load_b128   v[60:63], v70, s[8:9]
	global_load_b128   v[64:67], v70, s[8:9] offset:2048

	// While all 16 L2 loads are in flight: compute swizzle + row base + lane v1/v3!
	v_lshrrev_b32_e32  v2,  7, v1
	v_lshrrev_b32_e32  v71, 10, v1
	v_xor_b32_e32      v2,  v2, v71
	v_and_b32_e32      v2,  7, v2
	v_lshlrev_b32_e32  v2,  4, v2
	v_xor_b32_e32      v2,  v1, v2
	v_xor_b32_e32      v68, 0x20, v2
	v_xor_b32_e32      v69, 0x40, v2
	v_xor_b32_e32      v70, 0x60, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_lshlrev_b32_e32  v3, 8, v0

	s_waitcnt          vmcnt(15)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(14)
	ds_store_b128      v68, v[8:11]  offset:2048
	s_waitcnt          vmcnt(13)
	ds_store_b128      v69, v[12:15] offset:4096
	s_waitcnt          vmcnt(12)
	ds_store_b128      v70, v[16:19] offset:6144
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(10)
	ds_store_b128      v68, v[24:27] offset:10240
	s_waitcnt          vmcnt(9)
	ds_store_b128      v69, v[28:31] offset:12288
	s_waitcnt          vmcnt(8)
	ds_store_b128      v70, v[32:35] offset:14336
	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[36:39] offset:16384

	// v[4:39] IS NOW 100% FREE! Fire ALL 9 weight+scale loads EARLY while v[40:67] drain!
	// Put v[4:7] first, v[8:11] second, v[36:39] (scales) third (zero WAR hazard with ds_store v[36:39]!)
	global_load_b128   v[4:7],   v1, s[4:5] offset:512  \cpol
	global_load_b128   v[8:11],  v1, s[4:5] offset:1024 \cpol
	global_load_b128   v[36:39], v1, s[4:5]             \cpol
	global_load_b128   v[12:15], v1, s[4:5] offset:1536 \cpol
	global_load_b128   v[16:19], v1, s[4:5] offset:2048 \cpol
	global_load_b128   v[20:23], v1, s[4:5] offset:2560 \cpol
	global_load_b128   v[24:27], v1, s[4:5] offset:3072 \cpol
	global_load_b128   v[28:31], v1, s[4:5] offset:3584 \cpol
	v_add_nc_u32_e32   v1, 4096, v1
	global_load_b128   v[32:35], v1, s[4:5]             \cpol

	// Drain remaining 7 older x loads (v[40:67]) in strict FIFO order (vmcnt 15..9)!
	s_waitcnt          vmcnt(15)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(14)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(13)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(11)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(10)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(9)
	ds_store_b128      v70, v[64:67] offset:30720

	// Finish v3 swizzle cleanly now that v[40:67] are free
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48

.if \early_vm == 1
	// Note load order: #1=slot0_qa, #2=slot0_qb, #3=scales -> slot0 qa ready at vmcnt(8), scales+qb at vmcnt(6)!
	V24_SLOT_EARLY 8, 6, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v36
	V24_SLOT_EARLY 5, 4, 0, v12, v13, v14, v15, v16, v17, v18, v19, v37
	V24_SLOT_EARLY 3, 2, 0, v20, v21, v22, v23, v24, v25, v26, v27, v38
	V24_SLOT_EARLY 1, 0, 1, v28, v29, v30, v31, v32, v33, v34, v35, v39
.else
	V24_SLOT 6, 0, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v36
	V24_SLOT 4, 0, 0, v12, v13, v14, v15, v16, v17, v18, v19, v37
	V24_SLOT 2, 0, 0, v20, v21, v22, v23, v24, v25, v26, v27, v38
	V24_SLOT 0, 1, 0, v28, v29, v30, v31, v32, v33, v34, v35, v39
.endif

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 72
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

DEFINE_V25_16BURST gemv_q4_split_v25b, 0, 0, "glc dlc slc"
DEFINE_V25_16BURST gemv_q4_split_v25c, 0, 0, "glc slc"
DEFINE_V25_16BURST gemv_q4_split_v25d, 0, 0, "slc"
DEFINE_V25_16BURST gemv_q4_split_v25e, 1, 0, "glc dlc slc"
DEFINE_V25_16BURST gemv_q4_split_v25f, 0, 1, "glc dlc slc"

// ============================================================================
// Kernels 63-64 (v26a/v26b): Progressive rolling x-drain / weight-issue!
//   Fires w0 (all 4 slots' scales -> v[4:7]) after ONLY 2 of the 16 x loads
//   return, then keeps vmcnt pinned at 15 while rolling ds_store + weight issue!
//   1-slot lag between ds_store and global_load guarantees zero WAR hazard.
// ============================================================================
.macro DEFINE_V26_PROG kname, wgp_mode, cpol
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	v_add_nc_u32_e32   v68, 4096,  v1
	v_add_nc_u32_e32   v69, 8192,  v1
	v_add_nc_u32_e32   v70, 12288, v1
	v_add_nc_u32_e32   v71, 16384, v1

	s_waitcnt          lgkmcnt(0)

	// Single 16-deep L2 burst: ALL 32 KiB of x in flight in v[4:67]!
	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v68, s[8:9]
	global_load_b128   v[16:19], v68, s[8:9] offset:2048

	global_load_b128   v[20:23], v69, s[8:9]
	global_load_b128   v[24:27], v69, s[8:9] offset:2048
	global_load_b128   v[28:31], v70, s[8:9]
	global_load_b128   v[32:35], v70, s[8:9] offset:2048

	v_add_nc_u32_e32   v68, 16384, v68
	v_add_nc_u32_e32   v69, 16384, v69
	v_add_nc_u32_e32   v70, 16384, v70

	global_load_b128   v[36:39], v71, s[8:9]
	global_load_b128   v[40:43], v71, s[8:9] offset:2048
	global_load_b128   v[44:47], v68, s[8:9]
	global_load_b128   v[48:51], v68, s[8:9] offset:2048

	global_load_b128   v[52:55], v69, s[8:9]
	global_load_b128   v[56:59], v69, s[8:9] offset:2048
	global_load_b128   v[60:63], v70, s[8:9]
	global_load_b128   v[64:67], v70, s[8:9] offset:2048

	// Compute swizzle + row base + lane v1/v3 while L2 serves x
	v_lshrrev_b32_e32  v2,  7, v1
	v_lshrrev_b32_e32  v71, 10, v1
	v_xor_b32_e32      v2,  v2, v71
	v_and_b32_e32      v2,  7, v2
	v_lshlrev_b32_e32  v2,  4, v2
	v_xor_b32_e32      v2,  v1, v2
	v_xor_b32_e32      v68, 0x20, v2
	v_xor_b32_e32      v69, 0x40, v2
	v_xor_b32_e32      v70, 0x60, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_add_nc_u32_e32   v71, 4096, v1
	v_lshlrev_b32_e32  v3, 8, v0

	// Progressive rolling drain of x + immediate weight issue (1-slot lag -> 0 WAR hazard!)
	// Queue starts: [x0..x15] (16)
	s_waitcnt          vmcnt(15)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(14)
	ds_store_b128      v68, v[8:11]  offset:2048
	global_load_b128   v[4:7],   v1, s[4:5]             \cpol   // w0 = all 4 scales! (15)

	s_waitcnt          vmcnt(14)
	ds_store_b128      v69, v[12:15] offset:4096
	global_load_b128   v[8:11],  v1, s[4:5] offset:512  \cpol   // w1 = slot0 qa (15)

	s_waitcnt          vmcnt(14)
	ds_store_b128      v70, v[16:19] offset:6144
	global_load_b128   v[12:15], v1, s[4:5] offset:1024 \cpol   // w2 = slot0 qb (15)

	s_waitcnt          vmcnt(14)
	ds_store_b128      v2,  v[20:23] offset:8192
	global_load_b128   v[16:19], v1, s[4:5] offset:1536 \cpol   // w3 = slot1 qa (15)

	s_waitcnt          vmcnt(14)
	ds_store_b128      v68, v[24:27] offset:10240
	global_load_b128   v[20:23], v1, s[4:5] offset:2048 \cpol   // w4 = slot1 qb (15)

	s_waitcnt          vmcnt(14)
	ds_store_b128      v69, v[28:31] offset:12288
	global_load_b128   v[24:27], v1, s[4:5] offset:2560 \cpol   // w5 = slot2 qa (15)

	s_waitcnt          vmcnt(14)
	ds_store_b128      v70, v[32:35] offset:14336
	global_load_b128   v[28:31], v1, s[4:5] offset:3072 \cpol   // w6 = slot2 qb (15)

	s_waitcnt          vmcnt(14)
	ds_store_b128      v2,  v[36:39] offset:16384
	global_load_b128   v[32:35], v1, s[4:5] offset:3584 \cpol   // w7 = slot3 qa (15)

	s_waitcnt          vmcnt(14)
	ds_store_b128      v68, v[40:43] offset:18432
	global_load_b128   v[36:39], v71, s[4:5]            \cpol   // w8 = slot3 qb (15)

	// Drain last 6 older x loads (x10..x15 -> v[44:67]) while all 9 weights fly!
	s_waitcnt          vmcnt(14)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(13)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(11)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(10)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(9)
	ds_store_b128      v70, v[64:67] offset:30720

	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48

	// w0=v[4:7] scales; w1..w8 = v[8:39] slots 0..3 qa/qb!
	V24_SLOT 6, 0, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	V24_SLOT 4, 0, 0, v16, v17, v18, v19, v20, v21, v22, v23, v5
	V24_SLOT 2, 0, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	V24_SLOT 0, 1, 0, v32, v33, v34, v35, v36, v37, v38, v39, v7

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 72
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

DEFINE_V26_PROG gemv_q4_split_v26a, 0, "glc dlc slc"
DEFINE_V26_PROG gemv_q4_split_v26b, 1, "glc dlc slc"

// ============================================================================
// Kernel 65 (v25b_r6): Exact Round-6 v25b (with the 4 v_lshrrev_b32 before
//   vmcnt(15)) to isolate whether those 4 ops / alignment produced 244.0 GB/s!
// ============================================================================
	.text
	.protected gemv_q4_split_v25b_r6
	.globl     gemv_q4_split_v25b_r6
	.p2align   8
	.type      gemv_q4_split_v25b_r6,@function
gemv_q4_split_v25b_r6:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	v_add_nc_u32_e32   v68, 4096,  v1
	v_add_nc_u32_e32   v69, 8192,  v1
	v_add_nc_u32_e32   v70, 12288, v1
	v_add_nc_u32_e32   v71, 16384, v1

	s_waitcnt          lgkmcnt(0)

	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v68, s[8:9]
	global_load_b128   v[16:19], v68, s[8:9] offset:2048

	global_load_b128   v[20:23], v69, s[8:9]
	global_load_b128   v[24:27], v69, s[8:9] offset:2048
	global_load_b128   v[28:31], v70, s[8:9]
	global_load_b128   v[32:35], v70, s[8:9] offset:2048

	v_add_nc_u32_e32   v68, 16384, v68
	v_add_nc_u32_e32   v69, 16384, v69
	v_add_nc_u32_e32   v70, 16384, v70

	global_load_b128   v[36:39], v71, s[8:9]
	global_load_b128   v[40:43], v71, s[8:9] offset:2048
	global_load_b128   v[44:47], v68, s[8:9]
	global_load_b128   v[48:51], v68, s[8:9] offset:2048

	global_load_b128   v[52:55], v69, s[8:9]
	global_load_b128   v[56:59], v69, s[8:9] offset:2048
	global_load_b128   v[60:63], v70, s[8:9]
	global_load_b128   v[64:67], v70, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2,  7, v1
	v_lshrrev_b32_e32  v71, 10, v1
	v_xor_b32_e32      v2,  v2, v71
	v_and_b32_e32      v2,  7, v2
	v_lshlrev_b32_e32  v2,  4, v2
	v_xor_b32_e32      v2,  v1, v2
	v_xor_b32_e32      v68, 0x20, v2
	v_xor_b32_e32      v69, 0x40, v2
	v_xor_b32_e32      v70, 0x60, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v71, 7, v3
	v_lshrrev_b32_e32  v71, 3, v71
	v_lshrrev_b32_e32  v71, 7, v3
	v_lshrrev_b32_e32  v71, 3, v1

	s_waitcnt          vmcnt(15)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(14)
	ds_store_b128      v68, v[8:11]  offset:2048
	s_waitcnt          vmcnt(13)
	ds_store_b128      v69, v[12:15] offset:4096
	s_waitcnt          vmcnt(12)
	ds_store_b128      v70, v[16:19] offset:6144
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(10)
	ds_store_b128      v68, v[24:27] offset:10240
	s_waitcnt          vmcnt(9)
	ds_store_b128      v69, v[28:31] offset:12288
	s_waitcnt          vmcnt(8)
	ds_store_b128      v70, v[32:35] offset:14336
	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[36:39] offset:16384

	global_load_b128   v[4:7],   v1, s[4:5] offset:512  glc dlc slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[36:39], v1, s[4:5]             glc dlc slc
	global_load_b128   v[12:15], v1, s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[16:19], v1, s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[20:23], v1, s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[24:27], v1, s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[28:31], v1, s[4:5] offset:3584 glc dlc slc
	v_add_nc_u32_e32   v1, 4096, v1
	global_load_b128   v[32:35], v1, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(15)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(14)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(13)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(11)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(10)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(9)
	ds_store_b128      v70, v[64:67] offset:30720

	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48

	V24_SLOT 6, 0, 0, v4,  v5,  v6,  v7,  v8,  v9,  v10, v11, v36
	V24_SLOT 4, 0, 0, v12, v13, v14, v15, v16, v17, v18, v19, v37
	V24_SLOT 2, 0, 0, v20, v21, v22, v23, v24, v25, v26, v27, v38
	V24_SLOT 0, 1, 0, v28, v29, v30, v31, v32, v33, v34, v35, v39

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv25b_r6_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.Lv25b_r6_done:
	s_endpgm
.Lv25b_r6_end:
	.size gemv_q4_split_v25b_r6, .Lv25b_r6_end - gemv_q4_split_v25b_r6

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v25b_r6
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
		.amdhsa_next_free_vgpr 72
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
// Kernels 66-68 (v27a/b/c): Zero-RAW-stall Q4_V27_WORD (uses free v68..v71
//   for 4-accum dot + interleaved sum_x) + strictly monotonic 0..4096 weight
//   issue, sweeping weight-issue point:
//   - v27a: fire 9 monotonic weights after 9 x-loads (v[4:39] free, w0..w8)
//   - v27b: fire 9 monotonic weights after 12 x-loads (zero WAR margin +4)
//   - v27c: fire 9 monotonic weights after all 16 x-loads (pure 16-burst x)
// ============================================================================
.macro Q4_V27_WORD qreg, x0, x1, x2, x3, x4, x5, x6, x7
	// v57(odd)/v58(even)=dotA, v69(odd)/v68(even)=dotB, v59(odd)/v66(even)=sumx
	// v71(odd)/v70(even)=sumx_tmp, v62..v65=cvt_tmp -> 0 RAW stalls, 0 bank conflicts!
	v_and_b32_e32        v60, s19, \qreg
	v_lshrrev_b32_e32    v61, 4, \qreg
	v_dual_add_f32       v71, \x0, \x1 :: v_dual_add_f32 v70, \x2, \x3
	v_and_b32_e32        v61, s19, v61

	v_cvt_f32_ubyte0_e32 v62, v60
	v_cvt_f32_ubyte0_e32 v63, v61
	v_cvt_f32_ubyte1_e32 v64, v60
	v_cvt_f32_ubyte1_e32 v65, v61
	v_dual_fmac_f32      v57, v62, \x0 :: v_dual_fmac_f32 v58, v63, \x1
	v_dual_add_f32       v63, \x4, \x5 :: v_dual_add_f32 v62, \x6, \x7
	v_dual_fmac_f32      v69, v64, \x2 :: v_dual_fmac_f32 v68, v65, \x3

	v_cvt_f32_ubyte2_e32 v64, v60
	v_cvt_f32_ubyte2_e32 v65, v61
	v_dual_add_f32       v71, v71, v63 :: v_dual_add_f32 v70, v70, v62
	v_cvt_f32_ubyte3_e32 v62, v60
	v_cvt_f32_ubyte3_e32 v63, v61
	v_dual_fmac_f32      v57, v64, \x4 :: v_dual_fmac_f32 v58, v65, \x5
	v_dual_add_f32       v59, v59, v71 :: v_dual_add_f32 v66, v66, v70
	v_dual_fmac_f32      v69, v62, \x6 :: v_dual_fmac_f32 v68, v63, \x7
.endm

.macro V27_SLOT vmc, is_last, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc
	s_waitcnt          vmcnt(\vmc)
	s_waitcnt          lgkmcnt(0)

	// Block 0 (2*l)
	v_dual_mov_b32     v57, 0 :: v_dual_mov_b32 v58, 0
	v_dual_mov_b32     v69, 0 :: v_dual_mov_b32 v68, 0
	v_dual_mov_b32     v59, 0 :: v_dual_mov_b32 v66, 0

	Q4_V27_WORD        \qa0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 64, 80

	Q4_V27_WORD        \qa1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 96, 112

	Q4_V27_WORD        \qa2, v40, v41, v42, v43, v44, v45, v46, v47

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_V27_WORD        \qa3, v48, v49, v50, v51, v52, v53, v54, v55
	v_dual_add_f32     v57, v57, v69 :: v_dual_add_f32 v58, v58, v68
	v_cvt_f32_f16_e32  v62, \sc\().l
	v_dual_add_f32     v57, v57, v58 :: v_dual_add_f32 v66, v66, v59
	v_fma_f32          v57, s16, v66, v57
	v_fma_f32          v56, v62, v57, v56

	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48
	s_waitcnt          lgkmcnt(0)

	// Block 1 (2*l + 1)
	v_dual_mov_b32     v57, 0 :: v_dual_mov_b32 v58, 0
	v_dual_mov_b32     v69, 0 :: v_dual_mov_b32 v68, 0
	v_dual_mov_b32     v59, 0 :: v_dual_mov_b32 v66, 0

	Q4_V27_WORD        \qb0, v40, v41, v42, v43, v44, v45, v46, v47
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 64, 80

	Q4_V27_WORD        \qb1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 96, 112

	Q4_V27_WORD        \qb2, v40, v41, v42, v43, v44, v45, v46, v47

.if \is_last == 0
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)
.else
	s_waitcnt          lgkmcnt(0)
.endif

	Q4_V27_WORD        \qb3, v48, v49, v50, v51, v52, v53, v54, v55
	v_dual_add_f32     v57, v57, v69 :: v_dual_add_f32 v58, v58, v68
	v_cvt_f32_f16_e32  v62, \sc\().h
	v_dual_add_f32     v57, v57, v58 :: v_dual_add_f32 v66, v66, v59
	v_fma_f32          v57, s16, v66, v57
	v_fma_f32          v56, v62, v57, v56

.if \is_last == 0
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48
.endif
.endm

.macro DEFINE_V27 kname, issue_after_x, wgp_mode, cpol
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	v_add_nc_u32_e32   v68, 4096,  v1
	v_add_nc_u32_e32   v69, 8192,  v1
	v_add_nc_u32_e32   v70, 12288, v1
	v_add_nc_u32_e32   v71, 16384, v1

	s_waitcnt          lgkmcnt(0)

	// Single 16-deep L2 burst: ALL 32 KiB of x in v[4:67]!
	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v68, s[8:9]
	global_load_b128   v[16:19], v68, s[8:9] offset:2048

	global_load_b128   v[20:23], v69, s[8:9]
	global_load_b128   v[24:27], v69, s[8:9] offset:2048
	global_load_b128   v[28:31], v70, s[8:9]
	global_load_b128   v[32:35], v70, s[8:9] offset:2048

	v_add_nc_u32_e32   v68, 16384, v68
	v_add_nc_u32_e32   v69, 16384, v69
	v_add_nc_u32_e32   v70, 16384, v70

	global_load_b128   v[36:39], v71, s[8:9]
	global_load_b128   v[40:43], v71, s[8:9] offset:2048
	global_load_b128   v[44:47], v68, s[8:9]
	global_load_b128   v[48:51], v68, s[8:9] offset:2048

	global_load_b128   v[52:55], v69, s[8:9]
	global_load_b128   v[56:59], v69, s[8:9] offset:2048
	global_load_b128   v[60:63], v70, s[8:9]
	global_load_b128   v[64:67], v70, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2,  7, v1
	v_lshrrev_b32_e32  v71, 10, v1
	v_xor_b32_e32      v2,  v2, v71
	v_and_b32_e32      v2,  7, v2
	v_lshlrev_b32_e32  v2,  4, v2
	v_xor_b32_e32      v2,  v1, v2
	v_xor_b32_e32      v68, 0x20, v2
	v_xor_b32_e32      v69, 0x40, v2
	v_xor_b32_e32      v70, 0x60, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_add_nc_u32_e32   v71, 4096, v1
	v_lshlrev_b32_e32  v3, 8, v0

	s_waitcnt          vmcnt(15)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(14)
	ds_store_b128      v68, v[8:11]  offset:2048
	s_waitcnt          vmcnt(13)
	ds_store_b128      v69, v[12:15] offset:4096
	s_waitcnt          vmcnt(12)
	ds_store_b128      v70, v[16:19] offset:6144
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(10)
	ds_store_b128      v68, v[24:27] offset:10240
	s_waitcnt          vmcnt(9)
	ds_store_b128      v69, v[28:31] offset:12288
	s_waitcnt          vmcnt(8)
	ds_store_b128      v70, v[32:35] offset:14336
	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[36:39] offset:16384

.if \issue_after_x == 9
	// Strictly monotonic 0 -> 4096 into v[4:39] (v[36:39] written LAST -> 0 WAR hazard!)
	global_load_b128   v[4:7],   v1,  s[4:5]             \cpol
	global_load_b128   v[8:11],  v1,  s[4:5] offset:512  \cpol
	global_load_b128   v[12:15], v1,  s[4:5] offset:1024 \cpol
	global_load_b128   v[16:19], v1,  s[4:5] offset:1536 \cpol
	global_load_b128   v[20:23], v1,  s[4:5] offset:2048 \cpol
	global_load_b128   v[24:27], v1,  s[4:5] offset:2560 \cpol
	global_load_b128   v[28:31], v1,  s[4:5] offset:3072 \cpol
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 \cpol
	global_load_b128   v[36:39], v71, s[4:5]             \cpol

	s_waitcnt          vmcnt(15)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(14)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(13)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(11)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(10)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(9)
	ds_store_b128      v70, v[64:67] offset:30720
.elseif \issue_after_x == 12
	s_waitcnt          vmcnt(6)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(5)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(4)
	ds_store_b128      v70, v[48:51] offset:22528

	global_load_b128   v[4:7],   v1,  s[4:5]             \cpol
	global_load_b128   v[8:11],  v1,  s[4:5] offset:512  \cpol
	global_load_b128   v[12:15], v1,  s[4:5] offset:1024 \cpol
	global_load_b128   v[16:19], v1,  s[4:5] offset:1536 \cpol
	global_load_b128   v[20:23], v1,  s[4:5] offset:2048 \cpol
	global_load_b128   v[24:27], v1,  s[4:5] offset:2560 \cpol
	global_load_b128   v[28:31], v1,  s[4:5] offset:3072 \cpol
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 \cpol
	global_load_b128   v[36:39], v71, s[4:5]             \cpol

	s_waitcnt          vmcnt(12)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(11)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(10)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(9)
	ds_store_b128      v70, v[64:67] offset:30720
.else
	s_waitcnt          vmcnt(6)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(5)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(4)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(2)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(1)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(0)
	ds_store_b128      v70, v[64:67] offset:30720

	global_load_b128   v[4:7],   v1,  s[4:5]             \cpol
	global_load_b128   v[8:11],  v1,  s[4:5] offset:512  \cpol
	global_load_b128   v[12:15], v1,  s[4:5] offset:1024 \cpol
	global_load_b128   v[16:19], v1,  s[4:5] offset:1536 \cpol
	global_load_b128   v[20:23], v1,  s[4:5] offset:2048 \cpol
	global_load_b128   v[24:27], v1,  s[4:5] offset:2560 \cpol
	global_load_b128   v[28:31], v1,  s[4:5] offset:3072 \cpol
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 \cpol
	global_load_b128   v[36:39], v71, s[4:5]             \cpol
.endif

	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v62, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v62, 48, 51, 52, 55, 32, 48

	// Monotonic layout: v[4:7]=scales, v[8:39]=slots 0..3 qa/qb!
	V27_SLOT 6, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	V27_SLOT 4, 0, v16, v17, v18, v19, v20, v21, v22, v23, v5
	V27_SLOT 2, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	V27_SLOT 0, 1, v32, v33, v34, v35, v36, v37, v38, v39, v7

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 72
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

DEFINE_V27 gemv_q4_split_v27a, 9,  0, "glc dlc slc"
DEFINE_V27 gemv_q4_split_v27b, 12, 0, "glc dlc slc"
DEFINE_V27 gemv_q4_split_v27c, 16, 0, "glc dlc slc"

// ============================================================================
// Kernel 69: bw_read_cu_4w
//   Fine-grained contiguous per-WG raw LPDDR5X read ceiling probe matching
//   our winning GEMV dispatch geometry: 4 waves/WG (128 thr), WGP_MODE=0 (CU),
//   glc dlc slc, 32-bit VGPR offset (no 64-bit carry), 8-deep rolling vmcnt(7).
// ============================================================================
	.text
	.protected bw_read_cu_4w
	.globl     bw_read_cu_4w
	.p2align   8
	.type      bw_read_cu_4w,@function
bw_read_cu_4w:
	s_load_b128        s[4:7], s[0:1], 0x0
	s_load_b64         s[8:9], s[0:1], 0x10

	v_lshl_add_u32     v1, s2, 7, v0
	v_dual_mov_b32     v4, 0 :: v_dual_mov_b32 v5, 0
	v_dual_mov_b32     v6, 0 :: v_dual_mov_b32 v7, 0

	s_waitcnt          lgkmcnt(0)

	// wg_base = src + s2 * (iters * 4 * 2048); s10 = iters * 4 (multiple of 8)
	s_lshl_b32         s10, s8, 2
	s_mul_i32          s11, s10, s9
	s_mul_i32          s12, s2, s11
	s_mul_hi_u32       s13, s2, s11
	s_add_u32          s4, s4, s12
	s_addc_u32         s5, s5, s13

	v_lshlrev_b32_e32  v2, 4, v0

	// Prologue: 8 contiguous b128 glc dlc slc loads in flight (16 KiB / WG)
	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc
	global_load_b128   v[12:15], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[16:19], v2, s[4:5]             glc dlc slc
	global_load_b128   v[20:23], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[24:27], v2, s[4:5]             glc dlc slc
	global_load_b128   v[28:31], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[32:35], v2, s[4:5]             glc dlc slc
	global_load_b128   v[36:39], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_sub_u32          s10, s10, 8
	s_cmp_eq_u32       s10, 0
	s_cbranch_scc1     .Lbw4w_drain

.Lbw4w_loop:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	global_load_b128   v[12:15], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	global_load_b128   v[16:19], v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	global_load_b128   v[20:23], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	global_load_b128   v[24:27], v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	global_load_b128   v[28:31], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	global_load_b128   v[32:35], v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39
	global_load_b128   v[36:39], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_sub_u32          s10, s10, 8
	s_cmp_gt_u32       s10, 0
	s_cbranch_scc1     .Lbw4w_loop

.Lbw4w_drain:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	s_waitcnt          vmcnt(6)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	s_waitcnt          vmcnt(5)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	s_waitcnt          vmcnt(4)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	s_waitcnt          vmcnt(3)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	s_waitcnt          vmcnt(2)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	s_waitcnt          vmcnt(1)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39

	v_add_f32_e32      v4, v4, v5
	v_add_f32_e32      v6, v6, v7
	v_add_f32_e32      v4, v4, v6
	v_lshlrev_b32_e32  v1, 2, v1
	global_store_b32   v1, v4, s[6:7]
	s_endpgm
.Lbw4w_end:
	.size bw_read_cu_4w, .Lbw4w_end - bw_read_cu_4w

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel bw_read_cu_4w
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
		.amdhsa_next_free_vgpr 40
		.amdhsa_next_free_sgpr 16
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
// Kernels 70-74 (v28a..v28e): V28_SLOT zero-lgkm-stall + per-block early
//   vmcnt(7/6, 5/4, 3/2, 1/0) + fused s_waitcnt + optional s_setprio + store slc
// ============================================================================
.macro V28_SLOT vmc_a, vmc_b, is_last, qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, sc
	// Entry: v40..v47 (b0 w0) and v48..v55 (b0 w1) issued; wait ONLY for b0 w0 + qa/scales!
	s_waitcnt          vmcnt(\vmc_a) lgkmcnt(2)

	v_dual_mov_b32     v57, 0 :: v_dual_mov_b32 v58, 0
	v_dual_mov_b32     v69, 0 :: v_dual_mov_b32 v68, 0
	v_dual_mov_b32     v59, 0 :: v_dual_mov_b32 v66, 0

	Q4_V27_WORD        \qa0, v40, v41, v42, v43, v44, v45, v46, v47
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 64, 80

	Q4_V27_WORD        \qa1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 96, 112

	Q4_V27_WORD        \qa2, v40, v41, v42, v43, v44, v45, v46, v47

	v_xor_b32_e32      v3, 0x90, v3
	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)

	Q4_V27_WORD        \qa3, v48, v49, v50, v51, v52, v53, v54, v55
	// v48..v55 FREE! Issue b1 w1 IMMEDIATELY to hide 100% of LDS latency behind Block-0 epilogue!
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	v_dual_add_f32     v57, v57, v69 :: v_dual_add_f32 v58, v58, v68
	v_cvt_f32_f16_e32  v62, \sc\().l
	v_dual_add_f32     v57, v57, v58 :: v_dual_add_f32 v66, v66, v59
	v_fma_f32          v57, s16, v66, v57
	v_fma_f32          v56, v62, v57, v56

	// Block 1 (2*l + 1): wait ONLY for b1 w0 + qb (b1 w1 stays in flight during qb0!)
	s_waitcnt          vmcnt(\vmc_b) lgkmcnt(2)

	v_dual_mov_b32     v57, 0 :: v_dual_mov_b32 v58, 0
	v_dual_mov_b32     v69, 0 :: v_dual_mov_b32 v68, 0
	v_dual_mov_b32     v59, 0 :: v_dual_mov_b32 v66, 0

	Q4_V27_WORD        \qb0, v40, v41, v42, v43, v44, v45, v46, v47
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 64, 80

	Q4_V27_WORD        \qb1, v48, v49, v50, v51, v52, v53, v54, v55
	s_waitcnt          lgkmcnt(0)
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 96, 112

	Q4_V27_WORD        \qb2, v40, v41, v42, v43, v44, v45, v46, v47

.if \is_last == 0
	v_xor_b32_e32      v3, 0x90, v3
	v_add_nc_u32_e32   v3, 8192, v3
	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	s_waitcnt          lgkmcnt(2)
.else
	s_waitcnt          lgkmcnt(0)
.endif

	Q4_V27_WORD        \qb3, v48, v49, v50, v51, v52, v53, v54, v55
.if \is_last == 0
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48
.endif
	v_dual_add_f32     v57, v57, v69 :: v_dual_add_f32 v58, v58, v68
	v_cvt_f32_f16_e32  v62, \sc\().h
	v_dual_add_f32     v57, v57, v58 :: v_dual_add_f32 v66, v66, v59
	v_fma_f32          v57, s16, v66, v57
	v_fma_f32          v56, v62, v57, v56
.endm

.macro DEFINE_V28 kname, issue_after_x, wgp_mode, use_prio, st_slc
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
.if \use_prio == 1
	s_setprio          1
.endif
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	v_add_nc_u32_e32   v68, 4096,  v1
	v_add_nc_u32_e32   v69, 8192,  v1
	v_add_nc_u32_e32   v70, 12288, v1
	v_add_nc_u32_e32   v71, 16384, v1

	s_waitcnt          lgkmcnt(0)

	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v68, s[8:9]
	global_load_b128   v[16:19], v68, s[8:9] offset:2048

	global_load_b128   v[20:23], v69, s[8:9]
	global_load_b128   v[24:27], v69, s[8:9] offset:2048
	global_load_b128   v[28:31], v70, s[8:9]
	global_load_b128   v[32:35], v70, s[8:9] offset:2048

	v_add_nc_u32_e32   v68, 16384, v68
	v_add_nc_u32_e32   v69, 16384, v69
	v_add_nc_u32_e32   v70, 16384, v70

	global_load_b128   v[36:39], v71, s[8:9]
	global_load_b128   v[40:43], v71, s[8:9] offset:2048
	global_load_b128   v[44:47], v68, s[8:9]
	global_load_b128   v[48:51], v68, s[8:9] offset:2048

	global_load_b128   v[52:55], v69, s[8:9]
	global_load_b128   v[56:59], v69, s[8:9] offset:2048
	global_load_b128   v[60:63], v70, s[8:9]
	global_load_b128   v[64:67], v70, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2,  7, v1
	v_lshrrev_b32_e32  v71, 10, v1
	v_xor_b32_e32      v2,  v2, v71
	v_and_b32_e32      v2,  7, v2
	v_lshlrev_b32_e32  v2,  4, v2
	v_xor_b32_e32      v2,  v1, v2
	v_xor_b32_e32      v68, 0x20, v2
	v_xor_b32_e32      v69, 0x40, v2
	v_xor_b32_e32      v70, 0x60, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_add_nc_u32_e32   v71, 4096, v1
	v_lshlrev_b32_e32  v3, 8, v0

	s_waitcnt          vmcnt(15)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(14)
	ds_store_b128      v68, v[8:11]  offset:2048
	s_waitcnt          vmcnt(13)
	ds_store_b128      v69, v[12:15] offset:4096
	s_waitcnt          vmcnt(12)
	ds_store_b128      v70, v[16:19] offset:6144
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(10)
	ds_store_b128      v68, v[24:27] offset:10240
	s_waitcnt          vmcnt(9)
	ds_store_b128      v69, v[28:31] offset:12288
	s_waitcnt          vmcnt(8)
	ds_store_b128      v70, v[32:35] offset:14336
	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[36:39] offset:16384

.if \issue_after_x == 9
	global_load_b128   v[4:7],   v1,  s[4:5]             glc dlc slc
	global_load_b128   v[8:11],  v1,  s[4:5] offset:512  glc dlc slc
	global_load_b128   v[12:15], v1,  s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[16:19], v1,  s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[20:23], v1,  s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[24:27], v1,  s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[28:31], v1,  s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 glc dlc slc
	global_load_b128   v[36:39], v71, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(15)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(14)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(13)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(11)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(10)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(9)
	ds_store_b128      v70, v[64:67] offset:30720
.else
	s_waitcnt          vmcnt(6)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(5)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(4)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(2)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(1)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(0)
	ds_store_b128      v70, v[64:67] offset:30720

	global_load_b128   v[4:7],   v1,  s[4:5]             glc dlc slc
	global_load_b128   v[8:11],  v1,  s[4:5] offset:512  glc dlc slc
	global_load_b128   v[12:15], v1,  s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[16:19], v1,  s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[20:23], v1,  s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[24:27], v1,  s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[28:31], v1,  s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 glc dlc slc
	global_load_b128   v[36:39], v71, s[4:5]             glc dlc slc
.endif

	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier
.if \use_prio == 1
	s_setprio          0
.endif

	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	V28_SLOT 7, 6, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	V28_SLOT 5, 4, 0, v16, v17, v18, v19, v20, v21, v22, v23, v5
	V28_SLOT 3, 2, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	V28_SLOT 1, 0, 1, v32, v33, v34, v35, v36, v37, v38, v39, v7

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
.if \st_slc == 1
	global_store_b32   v62, v56, s[10:11] glc dlc slc
.else
	global_store_b32   v62, v56, s[10:11]
.endif
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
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
		.amdhsa_next_free_vgpr 72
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

DEFINE_V28 gemv_q4_split_v28a, 9,  0, 0, 0
DEFINE_V28 gemv_q4_split_v28b, 16, 0, 0, 0
DEFINE_V28 gemv_q4_split_v28c, 9,  0, 0, 1
DEFINE_V28 gemv_q4_split_v28d, 9,  0, 1, 1
DEFINE_V28 gemv_q4_split_v28e, 9,  1, 0, 1
DEFINE_V28 gemv_q4_split_v29a, 9,  0, 1, 0

// Kernel 90-92 (v31a..c): 4w/WG WGP_MODE=1 occupancy sweep (4, 6, 8 waves/CU)
//   Reuses V28_SLOT + 16-burst x + early 9 monotonic weights, varying LDS cap:
//   - v31a: 40960 B LDS -> 3 WGs/WGP = 12 waves/WGP = 6 waves/CU
//   - v31b: 65536 B LDS -> 2 WGs/WGP =  8 waves/WGP = 4 waves/CU
//   - v31c: 32768 B LDS -> 4 WGs/WGP = 16 waves/WGP = 8 waves/CU
.macro DEFINE_V31_4W_WGP kname, lds_bytes
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	v_add_nc_u32_e32   v68, 4096,  v1
	v_add_nc_u32_e32   v69, 8192,  v1
	v_add_nc_u32_e32   v70, 12288, v1
	v_add_nc_u32_e32   v71, 16384, v1

	s_waitcnt          lgkmcnt(0)

	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v68, s[8:9]
	global_load_b128   v[16:19], v68, s[8:9] offset:2048
	global_load_b128   v[20:23], v69, s[8:9]
	global_load_b128   v[24:27], v69, s[8:9] offset:2048
	global_load_b128   v[28:31], v70, s[8:9]
	global_load_b128   v[32:35], v70, s[8:9] offset:2048

	v_add_nc_u32_e32   v68, 16384, v68
	v_add_nc_u32_e32   v69, 16384, v69
	v_add_nc_u32_e32   v70, 16384, v70

	global_load_b128   v[36:39], v71, s[8:9]
	global_load_b128   v[40:43], v71, s[8:9] offset:2048
	global_load_b128   v[44:47], v68, s[8:9]
	global_load_b128   v[48:51], v68, s[8:9] offset:2048
	global_load_b128   v[52:55], v69, s[8:9]
	global_load_b128   v[56:59], v69, s[8:9] offset:2048
	global_load_b128   v[60:63], v70, s[8:9]
	global_load_b128   v[64:67], v70, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2,  7, v1
	v_lshrrev_b32_e32  v71, 10, v1
	v_xor_b32_e32      v2,  v2, v71
	v_and_b32_e32      v2,  7, v2
	v_lshlrev_b32_e32  v2,  4, v2
	v_xor_b32_e32      v2,  v1, v2
	v_xor_b32_e32      v68, 0x20, v2
	v_xor_b32_e32      v69, 0x40, v2
	v_xor_b32_e32      v70, 0x60, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_add_nc_u32_e32   v71, 4096, v1
	v_lshlrev_b32_e32  v3, 8, v0

	s_waitcnt          vmcnt(15)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(14)
	ds_store_b128      v68, v[8:11]  offset:2048
	s_waitcnt          vmcnt(13)
	ds_store_b128      v69, v[12:15] offset:4096
	s_waitcnt          vmcnt(12)
	ds_store_b128      v70, v[16:19] offset:6144
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(10)
	ds_store_b128      v68, v[24:27] offset:10240
	s_waitcnt          vmcnt(9)
	ds_store_b128      v69, v[28:31] offset:12288
	s_waitcnt          vmcnt(8)
	ds_store_b128      v70, v[32:35] offset:14336
	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[36:39] offset:16384

	global_load_b128   v[4:7],   v1,  s[4:5]             glc dlc slc
	global_load_b128   v[8:11],  v1,  s[4:5] offset:512  glc dlc slc
	global_load_b128   v[12:15], v1,  s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[16:19], v1,  s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[20:23], v1,  s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[24:27], v1,  s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[28:31], v1,  s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 glc dlc slc
	global_load_b128   v[36:39], v71, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(15)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(14)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(13)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(11)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(10)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(9)
	ds_store_b128      v70, v[64:67] offset:30720

	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	V28_SLOT 7, 6, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	V28_SLOT 5, 4, 0, v16, v17, v18, v19, v20, v21, v22, v23, v5
	V28_SLOT 3, 2, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	V28_SLOT 1, 0, 1, v32, v33, v34, v35, v36, v37, v38, v39, v7

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
		.amdhsa_group_segment_fixed_size \lds_bytes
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
		.amdhsa_next_free_vgpr 72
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

DEFINE_V31_4W_WGP gemv_q4_split_v31a, 40960
DEFINE_V31_4W_WGP gemv_q4_split_v31b, 65536
DEFINE_V31_4W_WGP gemv_q4_split_v31c, 32768

// Kernels 99-101 (v33a..c): Ablations on top of 243.5 GB/s record v31b_4w_wgp4
//   - v33a: post-16 x drain before 9 weights (WGP_MODE=1, 64K LDS, glc dlc slc)
//   - v33b: glc slc cache policy on v31b (WGP_MODE=1, 64K LDS)
//   - v33c: CU mode (WGP_MODE=0, 64K LDS -> 1 WG/CU = 4 waves/CU)
.macro DEFINE_V33_ABL kname, post16, wgp_mode, cpol
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	v_add_nc_u32_e32   v68, 4096,  v1
	v_add_nc_u32_e32   v69, 8192,  v1
	v_add_nc_u32_e32   v70, 12288, v1
	v_add_nc_u32_e32   v71, 16384, v1

	s_waitcnt          lgkmcnt(0)

	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v68, s[8:9]
	global_load_b128   v[16:19], v68, s[8:9] offset:2048
	global_load_b128   v[20:23], v69, s[8:9]
	global_load_b128   v[24:27], v69, s[8:9] offset:2048
	global_load_b128   v[28:31], v70, s[8:9]
	global_load_b128   v[32:35], v70, s[8:9] offset:2048

	v_add_nc_u32_e32   v68, 16384, v68
	v_add_nc_u32_e32   v69, 16384, v69
	v_add_nc_u32_e32   v70, 16384, v70

	global_load_b128   v[36:39], v71, s[8:9]
	global_load_b128   v[40:43], v71, s[8:9] offset:2048
	global_load_b128   v[44:47], v68, s[8:9]
	global_load_b128   v[48:51], v68, s[8:9] offset:2048
	global_load_b128   v[52:55], v69, s[8:9]
	global_load_b128   v[56:59], v69, s[8:9] offset:2048
	global_load_b128   v[60:63], v70, s[8:9]
	global_load_b128   v[64:67], v70, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2,  7, v1
	v_lshrrev_b32_e32  v71, 10, v1
	v_xor_b32_e32      v2,  v2, v71
	v_and_b32_e32      v2,  7, v2
	v_lshlrev_b32_e32  v2,  4, v2
	v_xor_b32_e32      v2,  v1, v2
	v_xor_b32_e32      v68, 0x20, v2
	v_xor_b32_e32      v69, 0x40, v2
	v_xor_b32_e32      v70, 0x60, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_add_nc_u32_e32   v71, 4096, v1
	v_lshlrev_b32_e32  v3, 8, v0

	s_waitcnt          vmcnt(15)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(14)
	ds_store_b128      v68, v[8:11]  offset:2048
	s_waitcnt          vmcnt(13)
	ds_store_b128      v69, v[12:15] offset:4096
	s_waitcnt          vmcnt(12)
	ds_store_b128      v70, v[16:19] offset:6144
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(10)
	ds_store_b128      v68, v[24:27] offset:10240
	s_waitcnt          vmcnt(9)
	ds_store_b128      v69, v[28:31] offset:12288
	s_waitcnt          vmcnt(8)
	ds_store_b128      v70, v[32:35] offset:14336
	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[36:39] offset:16384

.if \post16 == 0
	global_load_b128   v[4:7],   v1,  s[4:5]             \cpol
	global_load_b128   v[8:11],  v1,  s[4:5] offset:512  \cpol
	global_load_b128   v[12:15], v1,  s[4:5] offset:1024 \cpol
	global_load_b128   v[16:19], v1,  s[4:5] offset:1536 \cpol
	global_load_b128   v[20:23], v1,  s[4:5] offset:2048 \cpol
	global_load_b128   v[24:27], v1,  s[4:5] offset:2560 \cpol
	global_load_b128   v[28:31], v1,  s[4:5] offset:3072 \cpol
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 \cpol
	global_load_b128   v[36:39], v71, s[4:5]             \cpol

	s_waitcnt          vmcnt(15)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(14)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(13)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(11)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(10)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(9)
	ds_store_b128      v70, v[64:67] offset:30720
.else
	s_waitcnt          vmcnt(6)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(5)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(4)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(3)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(2)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(1)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(0)
	ds_store_b128      v70, v[64:67] offset:30720

	global_load_b128   v[4:7],   v1,  s[4:5]             \cpol
	global_load_b128   v[8:11],  v1,  s[4:5] offset:512  \cpol
	global_load_b128   v[12:15], v1,  s[4:5] offset:1024 \cpol
	global_load_b128   v[16:19], v1,  s[4:5] offset:1536 \cpol
	global_load_b128   v[20:23], v1,  s[4:5] offset:2048 \cpol
	global_load_b128   v[24:27], v1,  s[4:5] offset:2560 \cpol
	global_load_b128   v[28:31], v1,  s[4:5] offset:3072 \cpol
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 \cpol
	global_load_b128   v[36:39], v71, s[4:5]             \cpol
.endif

	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	V28_SLOT 7, 6, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	V28_SLOT 5, 4, 0, v16, v17, v18, v19, v20, v21, v22, v23, v5
	V28_SLOT 3, 2, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	V28_SLOT 1, 0, 1, v32, v33, v34, v35, v36, v37, v38, v39, v7

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
		.amdhsa_group_segment_fixed_size 65536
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
		.amdhsa_next_free_vgpr 72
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

DEFINE_V33_ABL gemv_q4_split_v33a, 1, 1, "glc dlc slc"
DEFINE_V33_ABL gemv_q4_split_v33b, 0, 1, "glc slc"
DEFINE_V33_ABL gemv_q4_split_v33c, 0, 0, "glc dlc slc"
DEFINE_V33_ABL gemv_q4_split_v33d, 0, 0, "glc slc"
DEFINE_V33_ABL gemv_q4_split_v33e, 1, 0, "glc dlc slc"

// ============================================================================
// Kernels 106-108 (v34a..c): 2 waves/WG (64 thr, 4096 WGs) sweeping 2 & 3
//   waves/CU (80 & 120 active waves across all 40 CUs) to find the exact apex!
//   - v34a: WGP_MODE=1, 65536 B LDS -> 2 WGs/WGP = 4 waves/WGP = 2 waves/CU!
//   - v34b: WGP_MODE=1, 40960 B LDS -> 3 WGs/WGP = 6 waves/WGP = 3 waves/CU!
//   - v34c: WGP_MODE=0, 65536 B LDS -> 1 WG/CU   = 2 waves/CU!
// ============================================================================
.macro DEFINE_V34_2W kname, lds_bytes, wgp_mode
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	// row = wg_id * 2 + (v0 >> 5) -> s3
	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 1, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0            // 0..1008

	v_add_nc_u32_e32   v68, 4096,  v1
	v_add_nc_u32_e32   v69, 8192,  v1
	v_add_nc_u32_e32   v70, 12288, v1

	// v2 = swiz(v1) since v1 < 1024 -> (v1>>10)==0!
	v_lshrrev_b32_e32  v2, 7, v1
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v1, v2

	s_waitcnt          lgkmcnt(0)

	// Burst 1: 16 x loads covering x[0..16383]
	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:1024
	global_load_b128   v[12:15], v1,  s[8:9] offset:2048
	global_load_b128   v[16:19], v1,  s[8:9] offset:3072
	global_load_b128   v[20:23], v68, s[8:9]
	global_load_b128   v[24:27], v68, s[8:9] offset:1024
	global_load_b128   v[28:31], v68, s[8:9] offset:2048
	global_load_b128   v[32:35], v68, s[8:9] offset:3072
	global_load_b128   v[36:39], v69, s[8:9]
	global_load_b128   v[40:43], v69, s[8:9] offset:1024
	global_load_b128   v[44:47], v69, s[8:9] offset:2048
	global_load_b128   v[48:51], v69, s[8:9] offset:3072
	global_load_b128   v[52:55], v70, s[8:9]
	global_load_b128   v[56:59], v70, s[8:9] offset:1024
	global_load_b128   v[60:63], v70, s[8:9] offset:2048
	global_load_b128   v[64:67], v70, s[8:9] offset:3072

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_add_nc_u32_e32   v1,  16384, v1
	v_add_nc_u32_e32   v68, 16384, v68
	v_add_nc_u32_e32   v69, 16384, v69
	v_add_nc_u32_e32   v70, 16384, v70

	// Drain Burst 1 -> 0..15360 LDS (v2 steps p=0..7 twice, ending back at p=0!)
	s_waitcnt          vmcnt(15)
	ds_store_b128      v2, v[4:7]
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(14)
	ds_store_b128      v2, v[8:11]   offset:1024
	v_xor_b32_e32      v2, 0x30, v2
	s_waitcnt          vmcnt(13)
	ds_store_b128      v2, v[12:15]  offset:2048
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2, v[16:19]  offset:3072
	v_xor_b32_e32      v2, 0x70, v2
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2, v[20:23]  offset:4096
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(10)
	ds_store_b128      v2, v[24:27]  offset:5120
	v_xor_b32_e32      v2, 0x30, v2
	s_waitcnt          vmcnt(9)
	ds_store_b128      v2, v[28:31]  offset:6144
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(8)
	ds_store_b128      v2, v[32:35]  offset:7168
	v_xor_b32_e32      v2, 0x70, v2
	s_waitcnt          vmcnt(7)
	ds_store_b128      v2, v[36:39]  offset:8192
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(6)
	ds_store_b128      v2, v[40:43]  offset:9216
	v_xor_b32_e32      v2, 0x30, v2
	s_waitcnt          vmcnt(5)
	ds_store_b128      v2, v[44:47]  offset:10240
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(4)
	ds_store_b128      v2, v[48:51]  offset:11264
	v_xor_b32_e32      v2, 0x70, v2
	s_waitcnt          vmcnt(3)
	ds_store_b128      v2, v[52:55]  offset:12288
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(2)
	ds_store_b128      v2, v[56:59]  offset:13312
	v_xor_b32_e32      v2, 0x30, v2
	s_waitcnt          vmcnt(1)
	ds_store_b128      v2, v[60:63]  offset:14336
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[64:67]  offset:15360
	v_xor_b32_e32      v2, 0x70, v2

	// Burst 2: 16 x loads covering x[16384..32767]
	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:1024
	global_load_b128   v[12:15], v1,  s[8:9] offset:2048
	global_load_b128   v[16:19], v1,  s[8:9] offset:3072
	global_load_b128   v[20:23], v68, s[8:9]
	global_load_b128   v[24:27], v68, s[8:9] offset:1024
	global_load_b128   v[28:31], v68, s[8:9] offset:2048
	global_load_b128   v[32:35], v68, s[8:9] offset:3072
	global_load_b128   v[36:39], v69, s[8:9]
	global_load_b128   v[40:43], v69, s[8:9] offset:1024
	global_load_b128   v[44:47], v69, s[8:9] offset:2048
	global_load_b128   v[48:51], v69, s[8:9] offset:3072
	global_load_b128   v[52:55], v70, s[8:9]
	global_load_b128   v[56:59], v70, s[8:9] offset:1024
	global_load_b128   v[60:63], v70, s[8:9] offset:2048
	global_load_b128   v[64:67], v70, s[8:9] offset:3072

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_add_nc_u32_e32   v71, 4096, v1
	v_lshlrev_b32_e32  v3, 8, v0

	// Drain first 9 of Burst 2 -> free v[4:39] -> fire all 9 LPDDR5X weights early!
	s_waitcnt          vmcnt(15)
	ds_store_b128      v2, v[4:7]    offset:16384
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(14)
	ds_store_b128      v2, v[8:11]   offset:17408
	v_xor_b32_e32      v2, 0x30, v2
	s_waitcnt          vmcnt(13)
	ds_store_b128      v2, v[12:15]  offset:18432
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2, v[16:19]  offset:19456
	v_xor_b32_e32      v2, 0x70, v2
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2, v[20:23]  offset:20480
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(10)
	ds_store_b128      v2, v[24:27]  offset:21504
	v_xor_b32_e32      v2, 0x30, v2
	s_waitcnt          vmcnt(9)
	ds_store_b128      v2, v[28:31]  offset:22528
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(8)
	ds_store_b128      v2, v[32:35]  offset:23552
	v_xor_b32_e32      v2, 0x70, v2
	s_waitcnt          vmcnt(7)
	ds_store_b128      v2, v[36:39]  offset:24576
	v_xor_b32_e32      v2, 0x10, v2

	global_load_b128   v[4:7],   v1,  s[4:5]             glc dlc slc
	global_load_b128   v[8:11],  v1,  s[4:5] offset:512  glc dlc slc
	global_load_b128   v[12:15], v1,  s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[16:19], v1,  s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[20:23], v1,  s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[24:27], v1,  s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[28:31], v1,  s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 glc dlc slc
	global_load_b128   v[36:39], v71, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(15)
	ds_store_b128      v2, v[40:43]  offset:25600
	v_xor_b32_e32      v2, 0x30, v2
	s_waitcnt          vmcnt(14)
	ds_store_b128      v2, v[44:47]  offset:26624
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(13)
	ds_store_b128      v2, v[48:51]  offset:27648
	v_xor_b32_e32      v2, 0x70, v2
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2, v[52:55]  offset:28672
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2, v[56:59]  offset:29696
	v_xor_b32_e32      v2, 0x30, v2
	s_waitcnt          vmcnt(10)
	ds_store_b128      v2, v[60:63]  offset:30720
	v_xor_b32_e32      v2, 0x10, v2
	s_waitcnt          vmcnt(9)
	ds_store_b128      v2, v[64:67]  offset:31744

	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	V28_SLOT 7, 6, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	V28_SLOT 5, 4, 0, v16, v17, v18, v19, v20, v21, v22, v23, v5
	V28_SLOT 3, 2, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	V28_SLOT 1, 0, 1, v32, v33, v34, v35, v36, v37, v38, v39, v7

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
		.amdhsa_group_segment_fixed_size \lds_bytes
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
		.amdhsa_next_free_vgpr 72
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

DEFINE_V34_2W gemv_q4_split_v34a, 65536, 1
DEFINE_V34_2W gemv_q4_split_v34b, 40960, 1
DEFINE_V34_2W gemv_q4_split_v34c, 65536, 0

// ============================================================================
// Kernels 95-97 (v32b..d): Zero-bubble R=2 (2 contiguous rows/wave = 8 rows/WG
//   = 36 KiB/WG, HALF the L2->LDS x traffic & HALF the s_barriers!) with full
//   Q4_V27_WORD + V28_SLOT at exact 72 VGPRs + rolling cross-row weight issue!
//   - v32b: WGP_MODE=1, 65536 B LDS -> 2 WGs/WGP = 4 waves/CU (matches v31b!)
//   - v32c: WGP_MODE=1, 32768 B LDS -> 4 WGs/WGP = 8 waves/CU
//   - v32d: WGP_MODE=0, 32768 B LDS -> 2 WGs/CU  = 8 waves/CU
// ============================================================================
.macro DEFINE_V32_R2 kname, lds_bytes, wgp_mode
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	// row0 = (wg_id * 4 + wave_id) * 2 -> s3
	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_lshlrev_b32_e32  v1, 1, v1
	v_readfirstlane_b32 s3, v1
	v_lshlrev_b32_e32  v1, 4, v0

	v_add_nc_u32_e32   v68, 4096,  v1
	v_add_nc_u32_e32   v69, 8192,  v1
	v_add_nc_u32_e32   v70, 12288, v1
	v_add_nc_u32_e32   v71, 16384, v1

	s_waitcnt          lgkmcnt(0)

	// Single 16-deep L2 burst: ALL 32 KiB of x (reused across BOTH Row 0 and Row 1!)
	global_load_b128   v[4:7],   v1,  s[8:9]
	global_load_b128   v[8:11],  v1,  s[8:9] offset:2048
	global_load_b128   v[12:15], v68, s[8:9]
	global_load_b128   v[16:19], v68, s[8:9] offset:2048
	global_load_b128   v[20:23], v69, s[8:9]
	global_load_b128   v[24:27], v69, s[8:9] offset:2048
	global_load_b128   v[28:31], v70, s[8:9]
	global_load_b128   v[32:35], v70, s[8:9] offset:2048

	v_add_nc_u32_e32   v68, 16384, v68
	v_add_nc_u32_e32   v69, 16384, v69
	v_add_nc_u32_e32   v70, 16384, v70

	global_load_b128   v[36:39], v71, s[8:9]
	global_load_b128   v[40:43], v71, s[8:9] offset:2048
	global_load_b128   v[44:47], v68, s[8:9]
	global_load_b128   v[48:51], v68, s[8:9] offset:2048
	global_load_b128   v[52:55], v69, s[8:9]
	global_load_b128   v[56:59], v69, s[8:9] offset:2048
	global_load_b128   v[60:63], v70, s[8:9]
	global_load_b128   v[64:67], v70, s[8:9] offset:2048

	v_lshrrev_b32_e32  v2,  7, v1
	v_lshrrev_b32_e32  v71, 10, v1
	v_xor_b32_e32      v2,  v2, v71
	v_and_b32_e32      v2,  7, v2
	v_lshlrev_b32_e32  v2,  4, v2
	v_xor_b32_e32      v2,  v1, v2
	v_xor_b32_e32      v68, 0x20, v2
	v_xor_b32_e32      v69, 0x40, v2
	v_xor_b32_e32      v70, 0x60, v2

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15        // s14 = row_bytes (4608)
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_add_nc_u32_e32   v71, 4096, v1
	v_lshlrev_b32_e32  v3, 8, v0

	s_waitcnt          vmcnt(15)
	ds_store_b128      v2,  v[4:7]
	s_waitcnt          vmcnt(14)
	ds_store_b128      v68, v[8:11]  offset:2048
	s_waitcnt          vmcnt(13)
	ds_store_b128      v69, v[12:15] offset:4096
	s_waitcnt          vmcnt(12)
	ds_store_b128      v70, v[16:19] offset:6144
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2,  v[20:23] offset:8192
	s_waitcnt          vmcnt(10)
	ds_store_b128      v68, v[24:27] offset:10240
	s_waitcnt          vmcnt(9)
	ds_store_b128      v69, v[28:31] offset:12288
	s_waitcnt          vmcnt(8)
	ds_store_b128      v70, v[32:35] offset:14336
	s_waitcnt          vmcnt(7)
	ds_store_b128      v2,  v[36:39] offset:16384

	// Fire ALL 9 Row-0 LPDDR5X loads into v[4:39]
	global_load_b128   v[4:7],   v1,  s[4:5]             glc dlc slc
	global_load_b128   v[8:11],  v1,  s[4:5] offset:512  glc dlc slc
	global_load_b128   v[12:15], v1,  s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[16:19], v1,  s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[20:23], v1,  s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[24:27], v1,  s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[28:31], v1,  s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 glc dlc slc
	global_load_b128   v[36:39], v71, s[4:5]             glc dlc slc

	// Advance s[4:5] to Row 1 base immediately (Row 0 loads already issued!)
	s_add_u32          s4, s4, s14
	s_addc_u32         s5, s5, 0

	s_waitcnt          vmcnt(15)
	ds_store_b128      v68, v[40:43] offset:18432
	s_waitcnt          vmcnt(14)
	ds_store_b128      v69, v[44:47] offset:20480
	s_waitcnt          vmcnt(13)
	ds_store_b128      v70, v[48:51] offset:22528
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2,  v[52:55] offset:24576
	s_waitcnt          vmcnt(11)
	ds_store_b128      v68, v[56:59] offset:26624
	s_waitcnt          vmcnt(10)
	ds_store_b128      v69, v[60:63] offset:28672
	s_waitcnt          vmcnt(9)
	ds_store_b128      v70, v[64:67] offset:30720

	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier

	// ---- ROW 0 with rolling cross-row prefetch of Row 1 into freed weight slots! ----
	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	V28_SLOT 7, 6, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	global_load_b128   v[8:11],  v1, s[4:5] offset:512  glc dlc slc
	global_load_b128   v[12:15], v1, s[4:5] offset:1024 glc dlc slc

	V28_SLOT 7, 6, 0, v16, v17, v18, v19, v20, v21, v22, v23, v5
	global_load_b128   v[16:19], v1, s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[20:23], v1, s[4:5] offset:2048 glc dlc slc

	V28_SLOT 7, 6, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	global_load_b128   v[24:27], v1, s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[28:31], v1, s[4:5] offset:3072 glc dlc slc

	V28_SLOT 7, 6, 1, v32, v33, v34, v35, v36, v37, v38, v39, v7

	// Fire Row-1 scales (v[4:7]) + Slot 3 (v[32:39]) BEFORE Row-0 reduce/store!
	v_add_nc_u32_e32   v67, 4096, v1
	global_load_b128   v[4:7],   v1,  s[4:5]             glc dlc slc
	global_load_b128   v[32:35], v1,  s[4:5] offset:3584 glc dlc slc
	global_load_b128   v[36:39], v67, s[4:5]             glc dlc slc

	// Row 0 DPP reduction + lane-0 store (exec_lo saved in s20!)
	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	s_mov_b32          s20, exec_lo
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_r0_skip
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_r0_skip:
	s_mov_b32          exec_lo, s20
	s_add_u32          s3, s3, 1            // row1 = row0 + 1

	// Reset v3 -> v3_init & acc -> 0 (ZERO barrier, x already in LDS!)
	v_xor_b32_e32      v3, 0x90, v3
	v_subrev_nc_u32_e32 v3, 24576, v3
	v_mov_b32_e32      v56, 0

	// ---- ROW 1: Slot 0..2 weights ALREADY in VGPRs; vmcnt(2) guarantees R1_sc ready! ----
	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	V28_SLOT 2, 2, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	V28_SLOT 2, 2, 0, v16, v17, v18, v19, v20, v21, v22, v23, v5
	V28_SLOT 2, 2, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	V28_SLOT 1, 0, 1, v32, v33, v34, v35, v36, v37, v38, v39, v7

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
		.amdhsa_group_segment_fixed_size \lds_bytes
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
		.amdhsa_next_free_vgpr 72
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

DEFINE_V32_R2 gemv_q4_split_v32b, 65536, 1
DEFINE_V32_R2 gemv_q4_split_v32c, 32768, 1
DEFINE_V32_R2 gemv_q4_split_v32d, 32768, 0
DEFINE_V32_R2 gemv_q4_split_v32e, 40960, 1

// ============================================================================
// Kernels 76-77 (v29c/v29d): 16 KiB half-LDS -> 4 WGs/CU = 16 waves/CU (2x
//   occupancy vs 32 KiB LDS!) + t=0 zero-wait issue of ALL 9 LPDDR5X weights
//   alongside Half-0 8x L2 burst + Half-1 L2 prefetch hidden behind barrier #2!
// ============================================================================
.macro DEFINE_V29_16K kname, wgp_mode, use_prio
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
.if \use_prio == 1
	s_setprio          1
.endif
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 2, v1
	v_readfirstlane_b32 s3, v1

	// Half-0 x addresses in v4..v7 (freed immediately after issuing 8 x loads -> v[40:71]!)
	v_lshlrev_b32_e32  v4, 4, v0
	v_add_nc_u32_e32   v5, 4096,  v4
	v_add_nc_u32_e32   v6, 8192,  v4
	v_add_nc_u32_e32   v7, 12288, v4

	// Precompute v2 = swizzled LDS offset for tid*16 (0..2032), invariant across Half 0 & Half 1!
	v_lshrrev_b32_e32  v2, 7, v4
	v_lshrrev_b32_e32  v3, 10, v4
	v_xor_b32_e32      v2, v2, v3
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v4, v2

	// Lane weight offsets (v0 kept unmasked 0..127 for Half 1!)
	v_and_b32_e32      v1, 31, v0
	v_lshlrev_b32_e32  v1, 4, v1
	v_add_nc_u32_e32   v3, 4096, v1

	s_waitcnt          lgkmcnt(0)

	// Row base pointer s[4:5] = packed + row * (K*9/16)
	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	// t=0: Fire ALL 8 Half-0 x loads into v[40:71]...
	global_load_b128   v[40:43], v4, s[8:9]
	global_load_b128   v[44:47], v4, s[8:9] offset:2048
	global_load_b128   v[48:51], v5, s[8:9]
	global_load_b128   v[52:55], v5, s[8:9] offset:2048
	global_load_b128   v[56:59], v6, s[8:9]
	global_load_b128   v[60:63], v6, s[8:9] offset:2048
	global_load_b128   v[64:67], v7, s[8:9]
	global_load_b128   v[68:71], v7, s[8:9] offset:2048

	// ...AND IMMEDIATELY (ZERO WAIT!) fire ALL 9 LPDDR5X weights+scales into v[4:39]!
	global_load_b128   v[4:7],   v1, s[4:5]             glc dlc slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:512  glc dlc slc
	global_load_b128   v[12:15], v1, s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[16:19], v1, s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[20:23], v1, s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[24:27], v1, s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[28:31], v1, s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[32:35], v1, s[4:5] offset:3584 glc dlc slc
	global_load_b128   v[36:39], v3, s[4:5]             glc dlc slc

	// Drain Half-0's 8 older L2 x loads (vmcnt 16..9) into 16 KiB LDS using in-place XOR on v2!
	s_waitcnt          vmcnt(16)
	ds_store_b128      v2, v[40:43]
	v_xor_b32_e32      v2, 0x20, v2
	s_waitcnt          vmcnt(15)
	ds_store_b128      v2, v[44:47] offset:2048
	v_xor_b32_e32      v2, 0x60, v2
	s_waitcnt          vmcnt(14)
	ds_store_b128      v2, v[48:51] offset:4096
	v_xor_b32_e32      v2, 0x20, v2
	s_waitcnt          vmcnt(13)
	ds_store_b128      v2, v[52:55] offset:6144
	v_xor_b32_e32      v2, 0x60, v2
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2, v[56:59] offset:8192
	v_xor_b32_e32      v2, 0x20, v2
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2, v[60:63] offset:10240
	v_xor_b32_e32      v2, 0x60, v2
	s_waitcnt          vmcnt(10)
	ds_store_b128      v2, v[64:67] offset:12288
	v_xor_b32_e32      v2, 0x20, v2
	s_waitcnt          vmcnt(9)
	ds_store_b128      v2, v[68:71] offset:14336
	v_xor_b32_e32      v2, 0x60, v2         // v2 restored to 0x00 for Half 1!

	// Compute lane swizzled LDS read offset v3 = swiz(lane * 256)
	v_lshlrev_b32_e32  v3, 4, v1            // v1=lane<<4 -> v3=lane<<8
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier
.if \use_prio == 1
	s_setprio          0
.endif

	// ---- Half 0: Slot 0 + Slot 1 (reads LDS 0..16383) ----
	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	V28_SLOT 7, 6, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	V28_SLOT 5, 4, 1, v16, v17, v18, v19, v20, v21, v22, v23, v5

	// ---- Prefetch Half-1 x[16384..32767] from L2 into free v[40:55] + v[8:23] BEFORE barrier #2! ----
	v_lshlrev_b32_e32  v57, 4, v0
	v_add_nc_u32_e32   v57, 16384, v57
	v_add_nc_u32_e32   v58, 4096,  v57
	v_add_nc_u32_e32   v59, 8192,  v57
	v_add_nc_u32_e32   v60, 12288, v57

	global_load_b128   v[40:43], v57, s[8:9]
	global_load_b128   v[44:47], v57, s[8:9] offset:2048
	global_load_b128   v[48:51], v58, s[8:9]
	global_load_b128   v[52:55], v58, s[8:9] offset:2048
	global_load_b128   v[8:11],  v59, s[8:9]
	global_load_b128   v[12:15], v59, s[8:9] offset:2048
	global_load_b128   v[16:19], v60, s[8:9]
	global_load_b128   v[20:23], v60, s[8:9] offset:2048

	// Barrier #2: all 4 waves done reading Half-0 LDS (L2 serves Half-1 x during barrier!)
	s_barrier

	// Drain Half-1 x loads (vmcnt 7..0 also guarantees Slot 2 & 3 weights in v[24:39] are 100% ready!)
	s_waitcnt          vmcnt(7)
	ds_store_b128      v2, v[40:43]
	v_xor_b32_e32      v2, 0x20, v2
	s_waitcnt          vmcnt(6)
	ds_store_b128      v2, v[44:47] offset:2048
	v_xor_b32_e32      v2, 0x60, v2
	s_waitcnt          vmcnt(5)
	ds_store_b128      v2, v[48:51] offset:4096
	v_xor_b32_e32      v2, 0x20, v2
	s_waitcnt          vmcnt(4)
	ds_store_b128      v2, v[52:55] offset:6144
	v_xor_b32_e32      v2, 0x60, v2
	s_waitcnt          vmcnt(3)
	ds_store_b128      v2, v[8:11]  offset:8192
	v_xor_b32_e32      v2, 0x20, v2
	s_waitcnt          vmcnt(2)
	ds_store_b128      v2, v[12:15] offset:10240
	v_xor_b32_e32      v2, 0x60, v2
	s_waitcnt          vmcnt(1)
	ds_store_b128      v2, v[16:19] offset:12288
	v_xor_b32_e32      v2, 0x20, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[20:23] offset:14336

	// Reset v3 back to v3_init (currently v3_init + 8192 ^ 0x90)
	v_xor_b32_e32      v3, 0x90, v3
	v_subrev_nc_u32_e32 v3, 8192, v3

	s_waitcnt          lgkmcnt(0)
	s_barrier

	// ---- Half 1: Slot 2 + Slot 3 (ALL weights already in VGPRs -> vmcnt(0) is 0-cycle!) ----
	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	V28_SLOT 0, 0, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	V28_SLOT 0, 0, 1, v32, v33, v34, v35, v36, v37, v38, v39, v7

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_and_b32_e32      v0, 31, v0
	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
		.amdhsa_group_segment_fixed_size 16384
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
		.amdhsa_next_free_vgpr 72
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

DEFINE_V29_16K gemv_q4_split_v29c, 0, 0
DEFINE_V29_16K gemv_q4_split_v29d, 1, 0
DEFINE_V29_16K gemv_q4_split_v29e, 0, 1

// ============================================================================
// Kernel 79: bw_read_cu_8wcu
//   Exact same code as bw_read_cu_4w, but with 32 KiB dummy LDS so hardware
//   caps occupancy at EXACTLY 2 WGs/CU = 8 waves/CU (testing whether the
//   8-wave/CU LPDDR5X sweet spot lifts the raw read ceiling past 236 GB/s!).
// ============================================================================
	.text
	.protected bw_read_cu_8wcu
	.globl     bw_read_cu_8wcu
	.p2align   8
	.type      bw_read_cu_8wcu,@function
bw_read_cu_8wcu:
	s_load_b128        s[4:7], s[0:1], 0x0
	s_load_b64         s[8:9], s[0:1], 0x10

	v_lshl_add_u32     v1, s2, 7, v0
	v_dual_mov_b32     v4, 0 :: v_dual_mov_b32 v5, 0
	v_dual_mov_b32     v6, 0 :: v_dual_mov_b32 v7, 0

	s_waitcnt          lgkmcnt(0)

	s_lshl_b32         s10, s8, 2
	s_mul_i32          s11, s10, s9
	s_mul_i32          s12, s2, s11
	s_mul_hi_u32       s13, s2, s11
	s_add_u32          s4, s4, s12
	s_addc_u32         s5, s5, s13

	v_lshlrev_b32_e32  v2, 4, v0

	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc
	global_load_b128   v[12:15], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[16:19], v2, s[4:5]             glc dlc slc
	global_load_b128   v[20:23], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[24:27], v2, s[4:5]             glc dlc slc
	global_load_b128   v[28:31], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[32:35], v2, s[4:5]             glc dlc slc
	global_load_b128   v[36:39], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_sub_u32          s10, s10, 8
	s_cmp_eq_u32       s10, 0
	s_cbranch_scc1     .Lbw8c_drain

.Lbw8c_loop:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	global_load_b128   v[12:15], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	global_load_b128   v[16:19], v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	global_load_b128   v[20:23], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	global_load_b128   v[24:27], v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	global_load_b128   v[28:31], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	global_load_b128   v[32:35], v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39
	global_load_b128   v[36:39], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_sub_u32          s10, s10, 8
	s_cmp_gt_u32       s10, 0
	s_cbranch_scc1     .Lbw8c_loop

.Lbw8c_drain:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	s_waitcnt          vmcnt(6)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	s_waitcnt          vmcnt(5)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	s_waitcnt          vmcnt(4)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	s_waitcnt          vmcnt(3)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	s_waitcnt          vmcnt(2)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	s_waitcnt          vmcnt(1)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39

	v_add_f32_e32      v4, v4, v5
	v_add_f32_e32      v6, v6, v7
	v_add_f32_e32      v4, v4, v6
	v_lshlrev_b32_e32  v1, 2, v1
	global_store_b32   v1, v4, s[6:7]
	s_endpgm
.Lbw8c_end:
	.size bw_read_cu_8wcu, .Lbw8c_end - bw_read_cu_8wcu

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel bw_read_cu_8wcu
		.amdhsa_group_segment_fixed_size 32768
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
		.amdhsa_next_free_vgpr 40
		.amdhsa_next_free_sgpr 16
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
// Kernels 80-83 (v30a..v30d): 8 waves/WG (256 thr, 1024 WGs) + ZERO-WAIT t=0
//   weight issue (8 x loads into v[40:71] + ALL 9 LPDDR5X weights into v[4:39]
//   with ZERO overlap!) + ONLY 1 s_barrier + 2x less L2->LDS traffic + V28_SLOT!
//   Sweeps occupancy cap via LDS size:
//   - v30a: 36 KiB LDS -> EXACTLY 1 WG/CU = 8 waves/CU (LPDDR5X sweet spot!)
//   - v30b: 32 KiB LDS -> 2 WGs/CU = 16 waves/CU (comparison)
//   - v30c: 48 KiB LDS + WGP_MODE=1 -> 2 WGs/WGP = 16 waves/WGP = 8 waves/CU!
//   - v30d: v30a + s_setprio 1 on memory prologue
// ============================================================================
.macro DEFINE_V30_8W kname, lds_bytes, wgp_mode, use_prio
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
.if \use_prio == 1
	s_setprio          1
.endif
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	// row = wg_id * 8 + (v0 >> 5)
	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 3, v1
	v_readfirstlane_b32 s3, v1

	// 8 x-load addresses for 256 threads (stride 4096 B) in v4..v7
	v_lshlrev_b32_e32  v4, 4, v0
	v_add_nc_u32_e32   v5, 4096,  v4
	v_add_nc_u32_e32   v6, 8192,  v4
	v_add_nc_u32_e32   v7, 12288, v4

	// v2 = swiz(v4); odd passes (+4096, +12288, +20480, +28672) simply XOR 0x40!
	v_lshrrev_b32_e32  v2, 7, v4
	v_lshrrev_b32_e32  v3, 10, v4
	v_xor_b32_e32      v2, v2, v3
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v4, v2

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_add_nc_u32_e32   v3, 4096, v1

	s_waitcnt          lgkmcnt(0)

	// Row base pointer s[4:5] = packed + row * (K*9/16)
	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	// t=0: Fire ALL 8 L2 x loads into v[40:71] (ALL 32 KiB of x in one 8-deep burst!)
	global_load_b128   v[40:43], v4, s[8:9]
	global_load_b128   v[44:47], v5, s[8:9]
	global_load_b128   v[48:51], v6, s[8:9]
	global_load_b128   v[52:55], v7, s[8:9]
	v_add_nc_u32_e32   v4, 16384, v4
	v_add_nc_u32_e32   v5, 16384, v5
	v_add_nc_u32_e32   v6, 16384, v6
	v_add_nc_u32_e32   v7, 16384, v7
	global_load_b128   v[56:59], v4, s[8:9]
	global_load_b128   v[60:63], v5, s[8:9]
	global_load_b128   v[64:67], v6, s[8:9]
	global_load_b128   v[68:71], v7, s[8:9]

	// ...AND IMMEDIATELY (ZERO WAIT!) fire ALL 9 LPDDR5X weight+scale loads into v[4:39]!
	global_load_b128   v[4:7],   v1, s[4:5]             glc dlc slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:512  glc dlc slc
	global_load_b128   v[12:15], v1, s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[16:19], v1, s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[20:23], v1, s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[24:27], v1, s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[28:31], v1, s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[32:35], v1, s[4:5] offset:3584 glc dlc slc
	global_load_b128   v[36:39], v3, s[4:5]             glc dlc slc

	// Drain ALL 8 older L2 x loads (vmcnt 16..9) into 32 KiB LDS (simple alternating ^0x40!)
	s_waitcnt          vmcnt(16)
	ds_store_b128      v2, v[40:43]
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(15)
	ds_store_b128      v2, v[44:47] offset:4096
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(14)
	ds_store_b128      v2, v[48:51] offset:8192
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(13)
	ds_store_b128      v2, v[52:55] offset:12288
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(12)
	ds_store_b128      v2, v[56:59] offset:16384
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(11)
	ds_store_b128      v2, v[60:63] offset:20480
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(10)
	ds_store_b128      v2, v[64:67] offset:24576
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(9)
	ds_store_b128      v2, v[68:71] offset:28672

	// Lane swizzled LDS read offset v3 = swiz(lane * 256)
	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier
.if \use_prio == 1
	s_setprio          0
.endif

	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	V28_SLOT 7, 6, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	V28_SLOT 5, 4, 0, v16, v17, v18, v19, v20, v21, v22, v23, v5
	V28_SLOT 3, 2, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	V28_SLOT 1, 0, 1, v32, v33, v34, v35, v36, v37, v38, v39, v7

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .L\kname\()_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.L\kname\()_done:
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
		.amdhsa_group_segment_fixed_size \lds_bytes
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
		.amdhsa_next_free_vgpr 72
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

DEFINE_V30_8W gemv_q4_split_v30a, 36864, 0, 0
DEFINE_V30_8W gemv_q4_split_v30b, 32768, 0, 0
DEFINE_V30_8W gemv_q4_split_v30c, 49152, 1, 0
DEFINE_V30_8W gemv_q4_split_v30d, 36864, 0, 1
DEFINE_V30_8W gemv_q4_split_v30e, 40960, 1, 0
DEFINE_V30_8W gemv_q4_split_v30f, 32768, 1, 0
DEFINE_V30_8W gemv_q4_split_v30g, 65536, 1, 0
DEFINE_V30_8W gemv_q4_split_v30h, 49152, 1, 1
DEFINE_V30_8W gemv_q4_split_v31d, 65536, 0, 0

// Kernel 88: v30i = v30c (8w WGP 48K LDS) but draining 8 x-loads BEFORE firing 9 weights
	.text
	.protected gemv_q4_split_v30i
	.globl     gemv_q4_split_v30i
	.p2align   8
	.type      gemv_q4_split_v30i,@function
gemv_q4_split_v30i:
	s_load_b128        s[4:7],   s[0:1], 0x0
	s_load_b128        s[8:11],  s[0:1], 0x10
	s_load_b64         s[12:13], s[0:1], 0x20

	v_lshrrev_b32_e32  v1, 5, v0
	v_lshl_add_u32     v1, s2, 3, v1
	v_readfirstlane_b32 s3, v1

	v_lshlrev_b32_e32  v4, 4, v0
	v_add_nc_u32_e32   v5, 4096,  v4
	v_add_nc_u32_e32   v6, 8192,  v4
	v_add_nc_u32_e32   v7, 12288, v4

	v_lshrrev_b32_e32  v2, 7, v4
	v_lshrrev_b32_e32  v3, 10, v4
	v_xor_b32_e32      v2, v2, v3
	v_and_b32_e32      v2, 7, v2
	v_lshlrev_b32_e32  v2, 4, v2
	v_xor_b32_e32      v2, v4, v2

	v_and_b32_e32      v0, 31, v0
	v_lshlrev_b32_e32  v1, 4, v0
	v_add_nc_u32_e32   v3, 4096, v1

	s_waitcnt          lgkmcnt(0)

	s_lshr_b32         s14, s12, 1
	s_lshr_b32         s15, s12, 4
	s_add_u32          s14, s14, s15
	s_mul_i32          s17, s3, s14
	s_mul_hi_u32       s18, s3, s14
	s_add_u32          s4, s4, s17
	s_addc_u32         s5, s5, s18

	global_load_b128   v[40:43], v4, s[8:9]
	global_load_b128   v[44:47], v5, s[8:9]
	global_load_b128   v[48:51], v6, s[8:9]
	global_load_b128   v[52:55], v7, s[8:9]
	v_add_nc_u32_e32   v4, 16384, v4
	v_add_nc_u32_e32   v5, 16384, v5
	v_add_nc_u32_e32   v6, 16384, v6
	v_add_nc_u32_e32   v7, 16384, v7
	global_load_b128   v[56:59], v4, s[8:9]
	global_load_b128   v[60:63], v5, s[8:9]
	global_load_b128   v[64:67], v6, s[8:9]
	global_load_b128   v[68:71], v7, s[8:9]

	s_waitcnt          vmcnt(7)
	ds_store_b128      v2, v[40:43]
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(6)
	ds_store_b128      v2, v[44:47] offset:4096
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(5)
	ds_store_b128      v2, v[48:51] offset:8192
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(4)
	ds_store_b128      v2, v[52:55] offset:12288
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(3)
	ds_store_b128      v2, v[56:59] offset:16384
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(2)
	ds_store_b128      v2, v[60:63] offset:20480
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(1)
	ds_store_b128      v2, v[64:67] offset:24576
	v_xor_b32_e32      v2, 0x40, v2
	s_waitcnt          vmcnt(0)
	ds_store_b128      v2, v[68:71] offset:28672

	global_load_b128   v[4:7],   v1, s[4:5]             glc dlc slc
	global_load_b128   v[8:11],  v1, s[4:5] offset:512  glc dlc slc
	global_load_b128   v[12:15], v1, s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[16:19], v1, s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[20:23], v1, s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[24:27], v1, s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[28:31], v1, s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[32:35], v1, s[4:5] offset:3584 glc dlc slc
	global_load_b128   v[36:39], v3, s[4:5]             glc dlc slc

	v_lshlrev_b32_e32  v3, 8, v0
	v_lshrrev_b32_e32  v59, 7, v3
	v_lshrrev_b32_e32  v60, 10, v3
	v_xor_b32_e32      v59, v59, v60
	v_and_b32_e32      v59, 7, v59
	v_lshlrev_b32_e32  v59, 4, v59
	v_or_b32_e32       v3, v3, v59

	v_mov_b32_e32      v56, 0
	s_mov_b32          s16, 0xc1000000
	s_mov_b32          s19, 0x0f0f0f0f

	s_waitcnt          lgkmcnt(0)
	s_barrier

	V12_LOAD_X_PAIR    v67, 40, 43, 44, 47, 0, 16
	V12_LOAD_X_PAIR    v67, 48, 51, 52, 55, 32, 48

	V28_SLOT 7, 6, 0, v8,  v9,  v10, v11, v12, v13, v14, v15, v4
	V28_SLOT 5, 4, 0, v16, v17, v18, v19, v20, v21, v22, v23, v5
	V28_SLOT 3, 2, 0, v24, v25, v26, v27, v28, v29, v30, v31, v6
	V28_SLOT 1, 0, 1, v32, v33, v34, v35, v36, v37, v38, v39, v7

	DPP_WAVE32_REDUCE  v56, v62, s17, s18

	v_cmpx_eq_u32_e32  0, v0
	s_cbranch_execz    .Lv30i_done
	s_lshl_b32         s18, s3, 2
	v_mov_b32_e32      v62, s18
	global_store_b32   v62, v56, s[10:11]
.Lv30i_done:
	s_endpgm
.Lv30i_end:
	.size gemv_q4_split_v30i, .Lv30i_end - gemv_q4_split_v30i

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel gemv_q4_split_v30i
		.amdhsa_group_segment_fixed_size 49152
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
		.amdhsa_next_free_vgpr 72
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

// Kernel 89: bw_read_wgp_8wcu (WGP_MODE=1 + 32 KiB LDS -> 4 WGs/WGP = 16 waves/WGP = 8 waves/CU!)
	.text
	.protected bw_read_wgp_8wcu
	.globl     bw_read_wgp_8wcu
	.p2align   8
	.type      bw_read_wgp_8wcu,@function
bw_read_wgp_8wcu:
	s_load_b128        s[4:7], s[0:1], 0x0
	s_load_b64         s[8:9], s[0:1], 0x10

	v_lshl_add_u32     v1, s2, 7, v0
	v_dual_mov_b32     v4, 0 :: v_dual_mov_b32 v5, 0
	v_dual_mov_b32     v6, 0 :: v_dual_mov_b32 v7, 0

	s_waitcnt          lgkmcnt(0)

	s_lshl_b32         s10, s8, 2
	s_mul_i32          s11, s10, s9
	s_mul_i32          s12, s2, s11
	s_mul_hi_u32       s13, s2, s11
	s_add_u32          s4, s4, s12
	s_addc_u32         s5, s5, s13

	v_lshlrev_b32_e32  v2, 4, v0

	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc
	global_load_b128   v[12:15], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[16:19], v2, s[4:5]             glc dlc slc
	global_load_b128   v[20:23], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[24:27], v2, s[4:5]             glc dlc slc
	global_load_b128   v[28:31], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[32:35], v2, s[4:5]             glc dlc slc
	global_load_b128   v[36:39], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_sub_u32          s10, s10, 8
	s_cmp_eq_u32       s10, 0
	s_cbranch_scc1     .Lbww8_drain

.Lbww8_loop:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	global_load_b128   v[12:15], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	global_load_b128   v[16:19], v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	global_load_b128   v[20:23], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	global_load_b128   v[24:27], v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	global_load_b128   v[28:31], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	global_load_b128   v[32:35], v2, s[4:5]             glc dlc slc

	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39
	global_load_b128   v[36:39], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2

	s_sub_u32          s10, s10, 8
	s_cmp_gt_u32       s10, 0
	s_cbranch_scc1     .Lbww8_loop

.Lbww8_drain:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	s_waitcnt          vmcnt(6)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	s_waitcnt          vmcnt(5)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	s_waitcnt          vmcnt(4)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	s_waitcnt          vmcnt(3)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	s_waitcnt          vmcnt(2)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	s_waitcnt          vmcnt(1)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39

	v_add_f32_e32      v4, v4, v5
	v_add_f32_e32      v6, v6, v7
	v_add_f32_e32      v4, v4, v6
	v_lshlrev_b32_e32  v1, 2, v1
	global_store_b32   v1, v4, s[6:7]
	s_endpgm
.Lbww8_end:
	.size bw_read_wgp_8wcu, .Lbww8_end - bw_read_wgp_8wcu

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel bw_read_wgp_8wcu
		.amdhsa_group_segment_fixed_size 32768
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
		.amdhsa_next_free_vgpr 40
		.amdhsa_next_free_sgpr 16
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

// Kernel 94: bw_read_wgp_4wcu (WGP_MODE=1 + 64 KiB LDS -> 2 WGs/WGP = 4 waves/CU!)
// Kernel 104: bw_read_cu_4wcu  (WGP_MODE=0 + 64 KiB LDS -> 1 WG/CU   = 4 waves/CU!)
.macro DEFINE_BW_4WCU kname, wgp_mode
	.text
	.protected \kname
	.globl     \kname
	.p2align   8
	.type      \kname,@function
\kname:
	s_load_b128        s[4:7], s[0:1], 0x0
	s_load_b64         s[8:9], s[0:1], 0x10
	v_lshl_add_u32     v1, s2, 7, v0
	v_dual_mov_b32     v4, 0 :: v_dual_mov_b32 v5, 0
	v_dual_mov_b32     v6, 0 :: v_dual_mov_b32 v7, 0
	s_waitcnt          lgkmcnt(0)
	s_lshl_b32         s10, s8, 2
	s_mul_i32          s11, s10, s9
	s_mul_i32          s12, s2, s11
	s_mul_hi_u32       s13, s2, s11
	s_add_u32          s4, s4, s12
	s_addc_u32         s5, s5, s13
	v_lshlrev_b32_e32  v2, 4, v0
	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc
	global_load_b128   v[12:15], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[16:19], v2, s[4:5]             glc dlc slc
	global_load_b128   v[20:23], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[24:27], v2, s[4:5]             glc dlc slc
	global_load_b128   v[28:31], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[32:35], v2, s[4:5]             glc dlc slc
	global_load_b128   v[36:39], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	s_sub_u32          s10, s10, 8
	s_cmp_eq_u32       s10, 0
	s_cbranch_scc1     .L\kname\()_drain
.L\kname\()_loop:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	global_load_b128   v[12:15], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	global_load_b128   v[16:19], v2, s[4:5]             glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	global_load_b128   v[20:23], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	global_load_b128   v[24:27], v2, s[4:5]             glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	global_load_b128   v[28:31], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	global_load_b128   v[32:35], v2, s[4:5]             glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39
	global_load_b128   v[36:39], v2, s[4:5] offset:2048 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	s_sub_u32          s10, s10, 8
	s_cmp_gt_u32       s10, 0
	s_cbranch_scc1     .L\kname\()_loop
.L\kname\()_drain:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	s_waitcnt          vmcnt(6)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	s_waitcnt          vmcnt(5)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	s_waitcnt          vmcnt(4)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	s_waitcnt          vmcnt(3)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	s_waitcnt          vmcnt(2)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	s_waitcnt          vmcnt(1)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39
	v_add_f32_e32      v4, v4, v5
	v_add_f32_e32      v6, v6, v7
	v_add_f32_e32      v4, v4, v6
	v_lshlrev_b32_e32  v1, 2, v1
	global_store_b32   v1, v4, s[6:7]
	s_endpgm
.L\kname\()_end:
	.size \kname, .L\kname\()_end - \kname

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel \kname
		.amdhsa_group_segment_fixed_size 65536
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
		.amdhsa_next_free_vgpr 40
		.amdhsa_next_free_sgpr 16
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

DEFINE_BW_4WCU bw_read_wgp_4wcu, 1
DEFINE_BW_4WCU bw_read_cu_4wcu,  0

// Kernel 105: bw_read_wgp_2wcu (block_x=64, 2w/WG, WGP_MODE=1, 64K LDS -> 2 WGs/WGP = 2 waves/CU!)
	.text
	.protected bw_read_wgp_2wcu
	.globl     bw_read_wgp_2wcu
	.p2align   8
	.type      bw_read_wgp_2wcu,@function
bw_read_wgp_2wcu:
	s_load_b128        s[4:7], s[0:1], 0x0
	s_load_b64         s[8:9], s[0:1], 0x10
	v_lshl_add_u32     v1, s2, 6, v0
	v_dual_mov_b32     v4, 0 :: v_dual_mov_b32 v5, 0
	v_dual_mov_b32     v6, 0 :: v_dual_mov_b32 v7, 0
	s_waitcnt          lgkmcnt(0)
	s_lshl_b32         s10, s8, 2
	s_mul_i32          s11, s10, s9
	s_mul_i32          s12, s2, s11
	s_mul_hi_u32       s13, s2, s11
	s_add_u32          s4, s4, s12
	s_addc_u32         s5, s5, s13
	v_lshlrev_b32_e32  v2, 4, v0
	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc
	global_load_b128   v[12:15], v2, s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[16:19], v2, s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[20:23], v2, s[4:5] offset:3072 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	global_load_b128   v[24:27], v2, s[4:5]             glc dlc slc
	global_load_b128   v[28:31], v2, s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[32:35], v2, s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[36:39], v2, s[4:5] offset:3072 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	s_sub_u32          s10, s10, 8
	s_cmp_eq_u32       s10, 0
	s_cbranch_scc1     .Lbww2_drain
.Lbww2_loop:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	global_load_b128   v[12:15], v2, s[4:5] offset:1024 glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	global_load_b128   v[16:19], v2, s[4:5] offset:2048 glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	global_load_b128   v[20:23], v2, s[4:5] offset:3072 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	global_load_b128   v[24:27], v2, s[4:5]             glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	global_load_b128   v[28:31], v2, s[4:5] offset:1024 glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	global_load_b128   v[32:35], v2, s[4:5] offset:2048 glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39
	global_load_b128   v[36:39], v2, s[4:5] offset:3072 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	s_sub_u32          s10, s10, 8
	s_cmp_gt_u32       s10, 0
	s_cbranch_scc1     .Lbww2_loop
.Lbww2_drain:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	s_waitcnt          vmcnt(6)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	s_waitcnt          vmcnt(5)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	s_waitcnt          vmcnt(4)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	s_waitcnt          vmcnt(3)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	s_waitcnt          vmcnt(2)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	s_waitcnt          vmcnt(1)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39
	v_add_f32_e32      v4, v4, v5
	v_add_f32_e32      v6, v6, v7
	v_add_f32_e32      v4, v4, v6
	v_lshlrev_b32_e32  v1, 2, v1
	global_store_b32   v1, v4, s[6:7]
	s_endpgm
.Lbww2_end:
	.size bw_read_wgp_2wcu, .Lbww2_end - bw_read_wgp_2wcu

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel bw_read_wgp_2wcu
		.amdhsa_group_segment_fixed_size 65536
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
		.amdhsa_next_free_vgpr 40
		.amdhsa_next_free_sgpr 16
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

// Kernel 109: bw_read_wgp_1wcu (block_x=32, 1w/WG, WGP_MODE=1, 64K LDS -> 2 WGs/WGP = 1 wave/CU = 40 active waves!)
	.text
	.protected bw_read_wgp_1wcu
	.globl     bw_read_wgp_1wcu
	.p2align   8
	.type      bw_read_wgp_1wcu,@function
bw_read_wgp_1wcu:
	s_load_b128        s[4:7], s[0:1], 0x0
	s_load_b64         s[8:9], s[0:1], 0x10
	v_lshl_add_u32     v1, s2, 5, v0
	v_dual_mov_b32     v4, 0 :: v_dual_mov_b32 v5, 0
	v_dual_mov_b32     v6, 0 :: v_dual_mov_b32 v7, 0
	s_waitcnt          lgkmcnt(0)
	s_lshl_b32         s10, s8, 2
	s_mul_i32          s11, s10, s9
	s_mul_i32          s12, s2, s11
	s_mul_hi_u32       s13, s2, s11
	s_add_u32          s4, s4, s12
	s_addc_u32         s5, s5, s13
	v_lshlrev_b32_e32  v2, 4, v0
	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc
	global_load_b128   v[12:15], v2, s[4:5] offset:512  glc dlc slc
	global_load_b128   v[16:19], v2, s[4:5] offset:1024 glc dlc slc
	global_load_b128   v[20:23], v2, s[4:5] offset:1536 glc dlc slc
	global_load_b128   v[24:27], v2, s[4:5] offset:2048 glc dlc slc
	global_load_b128   v[28:31], v2, s[4:5] offset:2560 glc dlc slc
	global_load_b128   v[32:35], v2, s[4:5] offset:3072 glc dlc slc
	global_load_b128   v[36:39], v2, s[4:5] offset:3584 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	s_sub_u32          s10, s10, 8
	s_cmp_eq_u32       s10, 0
	s_cbranch_scc1     .Lbww1_drain
.Lbww1_loop:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	global_load_b128   v[8:11],  v2, s[4:5]             glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	global_load_b128   v[12:15], v2, s[4:5] offset:512  glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	global_load_b128   v[16:19], v2, s[4:5] offset:1024 glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	global_load_b128   v[20:23], v2, s[4:5] offset:1536 glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	global_load_b128   v[24:27], v2, s[4:5] offset:2048 glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	global_load_b128   v[28:31], v2, s[4:5] offset:2560 glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	global_load_b128   v[32:35], v2, s[4:5] offset:3072 glc dlc slc
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39
	global_load_b128   v[36:39], v2, s[4:5] offset:3584 glc dlc slc
	v_add_nc_u32_e32   v2, 4096, v2
	s_sub_u32          s10, s10, 8
	s_cmp_gt_u32       s10, 0
	s_cbranch_scc1     .Lbww1_loop
.Lbww1_drain:
	s_waitcnt          vmcnt(7)
	v_add_f32_e32      v4, v4, v8
	v_add_f32_e32      v5, v5, v9
	v_add_f32_e32      v6, v6, v10
	v_add_f32_e32      v7, v7, v11
	s_waitcnt          vmcnt(6)
	v_add_f32_e32      v4, v4, v12
	v_add_f32_e32      v5, v5, v13
	v_add_f32_e32      v6, v6, v14
	v_add_f32_e32      v7, v7, v15
	s_waitcnt          vmcnt(5)
	v_add_f32_e32      v4, v4, v16
	v_add_f32_e32      v5, v5, v17
	v_add_f32_e32      v6, v6, v18
	v_add_f32_e32      v7, v7, v19
	s_waitcnt          vmcnt(4)
	v_add_f32_e32      v4, v4, v20
	v_add_f32_e32      v5, v5, v21
	v_add_f32_e32      v6, v6, v22
	v_add_f32_e32      v7, v7, v23
	s_waitcnt          vmcnt(3)
	v_add_f32_e32      v4, v4, v24
	v_add_f32_e32      v5, v5, v25
	v_add_f32_e32      v6, v6, v26
	v_add_f32_e32      v7, v7, v27
	s_waitcnt          vmcnt(2)
	v_add_f32_e32      v4, v4, v28
	v_add_f32_e32      v5, v5, v29
	v_add_f32_e32      v6, v6, v30
	v_add_f32_e32      v7, v7, v31
	s_waitcnt          vmcnt(1)
	v_add_f32_e32      v4, v4, v32
	v_add_f32_e32      v5, v5, v33
	v_add_f32_e32      v6, v6, v34
	v_add_f32_e32      v7, v7, v35
	s_waitcnt          vmcnt(0)
	v_add_f32_e32      v4, v4, v36
	v_add_f32_e32      v5, v5, v37
	v_add_f32_e32      v6, v6, v38
	v_add_f32_e32      v7, v7, v39
	v_add_f32_e32      v4, v4, v5
	v_add_f32_e32      v6, v6, v7
	v_add_f32_e32      v4, v4, v6
	v_lshlrev_b32_e32  v1, 2, v1
	global_store_b32   v1, v4, s[6:7]
	s_endpgm
.Lbww1_end:
	.size bw_read_wgp_1wcu, .Lbww1_end - bw_read_wgp_1wcu

	.section .rodata,"a",@progbits
	.p2align 6, 0x0
	.amdhsa_kernel bw_read_wgp_1wcu
		.amdhsa_group_segment_fixed_size 65536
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
		.amdhsa_next_free_vgpr 40
		.amdhsa_next_free_sgpr 16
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
    .name:                       gemv_q4_split_v19a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v19a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v19b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v19b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v19c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v19c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   0
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v20a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v20a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   0
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v20b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v20b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   0
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v20c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v20c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .name:                       bw_read_cu_gds
    .private_segment_fixed_size: 0
    .sgpr_count:                 16
    .sgpr_spill_count:           0
    .symbol:                     bw_read_cu_gds.kd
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
    .group_segment_fixed_size:   16384
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v21a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v21a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 64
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v21d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v21d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    512
    .name:                       gemv_q4_split_v21e
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v21e.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v21f
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v21f.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v21g
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v21g.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .name:                       gemv_q4_split_v22a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v22a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .name:                       gemv_q4_split_v22b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v22b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v22c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v22c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .name:                       gemv_q4_split_v22d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v22d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v22e
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v22e.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .name:                       gemv_q4_split_v22f
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v22f.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v23a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v23a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v23b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v23b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 66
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v23c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v23c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v23d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v23d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v23e
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v23e.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 61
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
    .name:                       gemv_q4_split_v23f
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v23f.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 66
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v24a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v24a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 67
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v24b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v24b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v24c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v24c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .name:                       gemv_q4_split_v24d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v24d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 67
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v24e
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v24e.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 67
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
    .name:                       gemv_q4_split_v24f
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v24f.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 67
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v25b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v25b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v25c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v25c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v25d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v25d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v25e
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v25e.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .name:                       gemv_q4_split_v25f
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v25f.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v26a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v26a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v26b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v26b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .name:                       gemv_q4_split_v25b_r6
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v25b_r6.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v27a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v27a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v27b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v27b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v27c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v27c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .name:                       bw_read_cu_4w
    .private_segment_fixed_size: 0
    .sgpr_count:                 16
    .sgpr_spill_count:           0
    .symbol:                     bw_read_cu_4w.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 40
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v28a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v28a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v28b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v28b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v28c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v28c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v28d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v28d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v28e
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v28e.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .name:                       gemv_q4_split_v29a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v29a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   16384
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v29c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v29c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   16384
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v29d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v29d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   16384
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v29e
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v29e.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       24
    .max_flat_workgroup_size:    256
    .name:                       bw_read_cu_8wcu
    .private_segment_fixed_size: 0
    .sgpr_count:                 16
    .sgpr_spill_count:           0
    .symbol:                     bw_read_cu_8wcu.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 40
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
    .group_segment_fixed_size:   36864
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v30a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v30a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v30b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v30b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   49152
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v30c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v30c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   36864
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v30d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v30d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   40960
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v30e
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v30e.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .name:                       gemv_q4_split_v30f
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v30f.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v30g
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v30g.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   49152
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v30h
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v30h.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   49152
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v30i
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v30i.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   32768
    .kernarg_segment_align:      8
    .kernarg_segment_size:       24
    .max_flat_workgroup_size:    256
    .name:                       bw_read_wgp_8wcu
    .private_segment_fixed_size: 0
    .sgpr_count:                 16
    .sgpr_spill_count:           0
    .symbol:                     bw_read_wgp_8wcu.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 40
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       24
    .max_flat_workgroup_size:    256
    .name:                       bw_read_wgp_4wcu
    .private_segment_fixed_size: 0
    .sgpr_count:                 16
    .sgpr_spill_count:           0
    .symbol:                     bw_read_wgp_4wcu.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 40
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       24
    .max_flat_workgroup_size:    256
    .name:                       bw_read_cu_4wcu
    .private_segment_fixed_size: 0
    .sgpr_count:                 16
    .sgpr_spill_count:           0
    .symbol:                     bw_read_cu_4wcu.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 40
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       24
    .max_flat_workgroup_size:    256
    .name:                       bw_read_wgp_2wcu
    .private_segment_fixed_size: 0
    .sgpr_count:                 16
    .sgpr_spill_count:           0
    .symbol:                     bw_read_wgp_2wcu.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 40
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
    .group_segment_fixed_size:   40960
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v31a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v31a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v31b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v31b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .name:                       gemv_q4_split_v31c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v31c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v31d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v31d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v32b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v32b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .name:                       gemv_q4_split_v32c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v32c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .name:                       gemv_q4_split_v32d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v32d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   40960
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v32e
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v32e.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v33a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v33a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v33b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v33b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v33c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v33c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v33d
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v33d.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v33e
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v33e.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       24
    .max_flat_workgroup_size:    256
    .name:                       bw_read_wgp_1wcu
    .private_segment_fixed_size: 0
    .sgpr_count:                 16
    .sgpr_spill_count:           0
    .symbol:                     bw_read_wgp_1wcu.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 40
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v34a
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v34a.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   40960
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v34b
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v34b.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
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
    .group_segment_fixed_size:   65536
    .kernarg_segment_align:      8
    .kernarg_segment_size:       40
    .max_flat_workgroup_size:    256
    .name:                       gemv_q4_split_v34c
    .private_segment_fixed_size: 0
    .sgpr_count:                 24
    .sgpr_spill_count:           0
    .symbol:                     gemv_q4_split_v34c.kd
    .uniform_work_group_size:    1
    .uses_dynamic_stack:         false
    .vgpr_count:                 72
    .vgpr_spill_count:           0
    .wavefront_size:             32
    .workgroup_processor_mode:   0
amdhsa.target: amdgcn-amd-amdhsa-unknown-gfx1151
amdhsa.version:
  - 1
  - 2
...
	.end_amdgpu_metadata
