// =============================================================================
// ucmc_core_top.v
// Hardened Zero-FPU Pure-Integer AI Accelerator Core for UCMC-Omega v2
//
// Datapath Inventory (0 Floating-Point Units, 0 rsqrt/exp/sin-cos/silu SFUs):
//   1. u_systolic  : 4x4 Iso-16b dot4 Multi-Slice INT4 -> INT40 Systolic Array
//                    (exact signed/unsigned nibble composition, 64 MACs/cyc)
//   2. u_blk_accum : Cross-Block E8M0 Partial-Sum Aligner/Accumulator
//   3. u_tau       : Proposition-Proved tau*(K) Dynamic Slice Controller
//   4. u_h128      : Multiplier-Free +/-1 Streaming 128-Point SDF FWHT (H_128)
//   5. u_conformal : Overflow-Free 3-Stage Causal Conformal Mixer (32b D_t,
//                    36b S_t, 16-seg 0.78% PWL recip, 3-tap CSD gamma) + Bilinear
//   6. u_opt       : Zero-Float E8M0 Optimizer (10-bit exp diff + exact 65536-
//                    state De Bruijn LFSR unbiased stochastic rounding)
// =============================================================================

`timescale 1ns/1ps

module ucmc_core_top (
    input  wire                clk,
    input  wire                rst_n,

    // Systolic INT4 Multi-Slice Compute Tile Interface
    input  wire                sa_en,
    input  wire                sa_acc_clear,
    input  wire                sa_weight_load,
    input  wire                sa_a_signed,
    input  wire                sa_w_signed,
    input  wire [63:0]         sa_a_west,
    input  wire [63:0]         sa_w_north,
    input  wire [1:0]          sa_slice_shift_override,
    input  wire                sa_auto_tau_en,
    input  wire signed [7:0]   sa_e_w_in,
    input  wire signed [7:0]   sa_e_a_in,
    output wire [639:0]        sa_acc_flat,      // 16 x signed INT40
    output wire signed [8:0]   sa_e_out,

    // Cross-Block E8M0 Partial-Sum Accumulator Interface
    input  wire                blk_acc_valid_in,
    input  wire                blk_acc_clear,
    output wire                blk_acc_valid_out,
    output wire signed [39:0]  blk_acc_sum_out,
    output wire signed [8:0]   blk_acc_exp_out,
    output wire                blk_acc_exp_ovf,

    // Zero-Magic tau*(K) Dynamic Slice Control Interface
    input  wire                tau_valid_in,
    input  wire signed [7:0]   tau_w_orig_e8m0,
    input  wire signed [7:0]   tau_w_rem_e8m0,
    input  wire [3:0]          tau_w_orig_m4,
    input  wire [3:0]          tau_w_rem_m4,
    input  wire [7:0]          tau_k_neglog_q4,
    input  wire [1:0]          tau_cur_slices,
    input  wire [1:0]          tau_max_slices,
    output wire                tau_valid_out,
    output wire                tau_escalate_req,
    output wire                tau_residual_cap_flag,
    output wire [1:0]          tau_next_slices,

    // Streaming H_128 Butterfly Interface
    input  wire                h128_in_valid,
    input  wire                h128_frame_sync,
    input  wire                h128_div128_en,
    input  wire signed [15:0]  h128_x_in,
    output wire                h128_out_valid,
    output wire signed [15:0]  h128_y_out,
    output wire [6:0]          h128_out_idx,
    output wire                h128_out_ovf,

    // Overflow-Free Conformal Causal Mixer + Bilinear Gate Interface
    input  wire                cm_valid_in,
    input  wire                cm_seq_reset,
    input  wire [1:0]          cm_mode,
    input  wire signed [15:0]  cm_q_in,
    input  wire signed [15:0]  cm_k_in,
    input  wire signed [15:0]  cm_v_in,
    input  wire signed [15:0]  cm_x_res_in,
    input  wire [3:0]          cm_decay_sh,
    input  wire                cm_decay_fine,
    input  wire [3:0]          cm_gamma_sh0,
    input  wire [3:0]          cm_gamma_sh1,
    input  wire [3:0]          cm_gamma_sh2,
    input  wire                cm_gamma_sub1,
    input  wire                cm_gamma_sub2,
    output wire                cm_valid_out,
    output wire signed [15:0]  cm_y_core_out,
    output wire signed [15:0]  cm_y_res_out,

    // Zero-Float E8M0 Optimizer Update Interface
    input  wire                opt_valid_in,
    input  wire                opt_lfsr_seed_en,
    input  wire [15:0]         opt_lfsr_seed,
    input  wire signed [15:0]  opt_w_in,
    input  wire signed [7:0]   opt_g_q_in,
    input  wire signed [7:0]   opt_g_exp_in,
    input  wire signed [7:0]   opt_m_q_in,
    input  wire signed [7:0]   opt_m_exp_in,
    input  wire [7:0]          opt_v_q_in,
    input  wire signed [7:0]   opt_v_exp_in,
    input  wire [3:0]          opt_beta1_sh,
    input  wire [3:0]          opt_beta2_sh,
    input  wire [3:0]          opt_lr_sh,
    input  wire [3:0]          opt_wd_sh,
    output wire                opt_valid_out,
    output wire signed [15:0]  opt_w_out,
    output wire signed [7:0]   opt_m_q_out,
    output wire signed [7:0]   opt_m_exp_out,
    output wire [7:0]          opt_v_q_out,
    output wire signed [7:0]   opt_v_exp_out
);
    wire [1:0] tau_shift_sel;
    wire [1:0] eff_slice_shift = sa_auto_tau_en ? tau_shift_sel : sa_slice_shift_override;

    ucmc_tau_slice_ctrl u_tau (
        .clk              (clk),
        .rst_n            (rst_n),
        .valid_in         (tau_valid_in),
        .w_orig_e8m0      (tau_w_orig_e8m0),
        .w_rem_e8m0       (tau_w_rem_e8m0),
        .w_orig_m4        (tau_w_orig_m4),
        .w_rem_m4         (tau_w_rem_m4),
        .tau_k_neglog_q4  (tau_k_neglog_q4),
        .cur_slices       (tau_cur_slices),
        .max_slices       (tau_max_slices),
        .valid_out        (tau_valid_out),
        .escalate_req     (tau_escalate_req),
        .residual_cap_flag(tau_residual_cap_flag),
        .next_slices      (tau_next_slices),
        .next_shift_sel   (tau_shift_sel)
    );

    ucmc_int4_systolic_tile4x4 u_systolic (
        .clk          (clk),
        .rst_n        (rst_n),
        .en           (sa_en),
        .acc_clear    (sa_acc_clear),
        .weight_load  (sa_weight_load),
        .a_signed     (sa_a_signed),
        .w_signed     (sa_w_signed),
        .a_west_flat  (sa_a_west),
        .w_north_flat (sa_w_north),
        .slice_shift  (eff_slice_shift),
        .e_w_in       (sa_e_w_in),
        .e_a_in       (sa_e_a_in),
        .acc_flat     (sa_acc_flat),
        .e_tile_out   (sa_e_out)
    );

    ucmc_e8m0_block_accum u_blk_accum (
        .clk          (clk),
        .rst_n        (rst_n),
        .valid_in     (blk_acc_valid_in),
        .clear_acc    (blk_acc_clear),
        .blk_sum_in   (sa_acc_flat[39:0]),
        .blk_exp_in   (sa_e_out),
        .valid_out    (blk_acc_valid_out),
        .total_sum_out(blk_acc_sum_out),
        .total_exp_out(blk_acc_exp_out),
        .exp_ovf_flag (blk_acc_exp_ovf)
    );

    ucmc_h128_butterfly #(.DATA_W(16), .OUT_W(16)) u_h128 (
        .clk            (clk),
        .rst_n          (rst_n),
        .in_valid       (h128_in_valid),
        .frame_sync     (h128_frame_sync),
        .scale_div128_en(h128_div128_en),
        .x_in           (h128_x_in),
        .out_valid      (h128_out_valid),
        .y_out          (h128_y_out),
        .out_idx        (h128_out_idx),
        .out_ovf        (h128_out_ovf)
    );

    wire signed [35:0] cm_state_unused;
    wire [31:0]        cm_denom_unused;
    ucmc_conformal_mixer u_conformal (
        .clk        (clk),
        .rst_n      (rst_n),
        .valid_in   (cm_valid_in),
        .seq_reset  (cm_seq_reset),
        .mode       (cm_mode),
        .q_in       (cm_q_in),
        .k_in       (cm_k_in),
        .v_in       (cm_v_in),
        .x_res_in   (cm_x_res_in),
        .decay_sh   (cm_decay_sh),
        .decay_fine (cm_decay_fine),
        .gamma_sh0  (cm_gamma_sh0),
        .gamma_sh1  (cm_gamma_sh1),
        .gamma_sh2  (cm_gamma_sh2),
        .gamma_sub1 (cm_gamma_sub1),
        .gamma_sub2 (cm_gamma_sub2),
        .valid_out  (cm_valid_out),
        .y_core_out (cm_y_core_out),
        .y_res_out  (cm_y_res_out),
        .state_debug(cm_state_unused),
        .denom_debug(cm_denom_unused)
    );

    wire [15:0] lfsr_unused;
    ucmc_e8m0_opt_unit u_opt (
        .clk         (clk),
        .rst_n       (rst_n),
        .valid_in    (opt_valid_in),
        .lfsr_seed_en(opt_lfsr_seed_en),
        .lfsr_seed   (opt_lfsr_seed),
        .w_in        (opt_w_in),
        .g_q_in      (opt_g_q_in),
        .g_exp_in    (opt_g_exp_in),
        .m_q_in      (opt_m_q_in),
        .m_exp_in    (opt_m_exp_in),
        .v_q_in      (opt_v_q_in),
        .v_exp_in    (opt_v_exp_in),
        .beta1_sh    (opt_beta1_sh),
        .beta2_sh    (opt_beta2_sh),
        .lr_sh       (opt_lr_sh),
        .wd_sh       (opt_wd_sh),
        .valid_out   (opt_valid_out),
        .w_out       (opt_w_out),
        .m_q_out     (opt_m_q_out),
        .m_exp_out   (opt_m_exp_out),
        .v_q_out     (opt_v_q_out),
        .v_exp_out   (opt_v_exp_out),
        .lfsr_state  (lfsr_unused)
    );
endmodule
