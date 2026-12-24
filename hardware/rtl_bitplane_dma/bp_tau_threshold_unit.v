// ============================================================================
// bp_tau_threshold_unit.v
// Hardware Precision-Escalation & Reclaim Comparator (Theorem 1 tau_det*(K))
//
// Supports two explicit modes:
//   - act_weight_en == 0 (Certified Weight-Only Mode): compares block E5M3 scale
//     directly against 10-bit threshold key tau_k_key (exact Theorem 1 monotonicity).
//   - act_weight_en == 1 (Activation-Weighted Heuristic Mode): computes exact
//     4x4 integer mantissa product + 6-bit exponent sum -> 10-bit monotonic key
//     {exp[5:0], mant[3:0]} with non-saturating 11-bit Radix-16 (+4 exp = +64)
//     Tier 2->3 comparison.
//
// Includes explicit E5M3 zero (8'h00 -> Tier 0), overflow/OOD detection,
// anti-thrash hysteresis, and memory-pressure clamp flagging.
//
// ============================================================================
// E5M3 Scale Wire Encoding Contract (HW DMA Wire Format vs SW backend_ops.py):
//   - Hardware Wire Format (this module, w_scale_e5m3 / a_scale_e5m3):
//       * 8'h00        : Exact zero block -> unconditionally pruned to Tier 0
//                        (eff_key = 0, ideal_tier = 2'd0).
//       * 8'h01        : Canonical minimum positive scale 2^-15 (decoded as
//                        e = 0, m = 0 -> key 240 in weight-only mode).
//       * 8'h02..8'hFF : Positive biased E5M3 scale (8 + m) * 2^(e - 18)
//                        where e = code[7:3] in [0..31], m = code[2:0] in [0..7].
//   - Software Format (allint4/inference/backend_ops.py encode_e5m3_u8):
//       * 8'h00        : Positive floor 2^-15 (NOT zero!). Software tracks
//                        exact zero blocks via a separate zero-block mask.
//       * 8'h01..8'hFF : Positive biased E5M3 scale (1 + m/8) * 2^(e - 15).
//   - MANDATORY SW->HW Boundary Translation:
//       Before driving w_scale_e5m3 / a_scale_e5m3 from software tensors, the
//       DMA descriptor packer MUST translate:
//         1. Masked zero blocks       -> 8'h00 (HW exact zero -> T0 prune)
//         2. Non-zero SW 8'h00 (2^-15)-> 8'h01 (HW canonical min 2^-15)
//         3. Non-zero SW 8'h01        -> 8'h02 (ceiling-conservative; avoids
//                                        aliasing onto 8'h01 = 2^-15)
//         4. Non-zero SW 8'h02..8'hFF -> pass-through identically
//       Passing raw software E5M3 bytes directly without this translation
//       would misclassify non-zero 2^-15 blocks (SW 8'h00) as exact zero!
// ============================================================================
`timescale 1ns/1ps

module bp_tau_threshold_unit (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_in,
    input  wire        act_weight_en,     // 0: certified weight-only; 1: s_w * s_a heuristic
    input  wire [7:0]  w_scale_e5m3,      // Block E5M3 scale: 8'h00=zero; else [7:3]=exp, [2:0]=mant
    input  wire [7:0]  a_scale_e5m3,      // Tile activation E5M3 scale (used if act_weight_en=1)
    input  wire        scale_ovf_in,      // Upstream E5M3 domain overflow indicator (>122,880)
    input  wire [1:0]  cur_tier,          // Current resident tier (0..3)
    input  wire [9:0]  tau_k_key,         // Programmed 10-bit tau*(K): [9:4]=exp6, [3:0]=mant4
    input  wire [3:0]  hyst_margin,       // Anti-thrash hysteresis in 1/16-exp steps
    input  wire [1:0]  mem_pressure_lvl,  // 00:none(max3), 01:mod(max2), 10:high(max1), 11:prune
    input  wire        allow_tier0_prune, // Enable Tier-0 skip for tiny blocks
    output reg         valid_out,
    output reg  [1:0]  target_tier,       // Desired tier (0, 1, 2, 3)
    output reg         escalate_req,      // 1 if target_tier > cur_tier
    output reg         reclaim_req,       // 1 if target_tier < cur_tier
    output reg         ood_flag,          // 1 if E5M3 input or exponent sum out of certified domain
    output reg         pressure_clamped   // 1 if mem_pressure_lvl overrode ideal tier
);
    // Unpack HW-wire E5M3 scales (see SW->HW translation contract in header):
    //   - 8'h00        : exact zero block -> T0 prune (must NOT be fed raw SW 8'h00 = 2^-15!)
    //   - 8'h01        : canonical min positive 2^-15 (e=0, m=0 -> key 240, preventing raw-byte 242 bias)
    //   - 8'h02..8'hFF : normal value = (8 + m) * 2^(e - 18)
    wire       w_is_zero = (w_scale_e5m3 == 8'd0);
    wire       w_is_min  = (w_scale_e5m3 == 8'd1);
    wire       a_is_zero = act_weight_en && (a_scale_e5m3 == 8'd0);
    wire       a_is_min  = act_weight_en && (a_scale_e5m3 == 8'd1);
    wire [4:0] w_exp     = w_scale_e5m3[7:3];
    wire [2:0] w_mant    = w_is_min ? 3'd0 : w_scale_e5m3[2:0];
    wire [4:0] a_exp     = act_weight_en ? a_scale_e5m3[7:3] : 5'd15; // 1.0 when weight-only
    wire [2:0] a_mant    = act_weight_en ? (a_is_min ? 3'd0 : a_scale_e5m3[2:0]) : 3'd0;

    wire [3:0] w_sig = {1'b1, w_mant}; // 8..15
    wire [3:0] a_sig = {1'b1, a_mant}; // 8..15

    // 4x4 unsigned integer mantissa product in [64, 225]
    wire [7:0] prod_sig = w_sig * a_sig;

    // Normalize into 10-bit monotonic key {exp[5:0], mant[3:0]} with ceiling round-up
    // so compressed comparison is strictly conservative against threshold tau*(K):
    //   if prod_sig[7]==1 (>=128): mant4 = prod_sig[6:3] + |prod_sig[2:0]
    //   else (<128, >=64):         mant4 = prod_sig[5:2] + |prod_sig[1:0]
    wire       norm_inc   = prod_sig[7];
    wire [3:0] raw_mant4  = norm_inc ? prod_sig[6:3] : prod_sig[5:2];
    wire       rem_nz     = norm_inc ? (|prod_sig[2:0]) : (|prod_sig[1:0]);
    wire [4:0] mant_ceil  = {1'b0, raw_mant4} + {4'd0, rem_nz};
    wire       ceil_carry = mant_ceil[4];
    wire [3:0] norm_mant  = ceil_carry ? 4'd0 : mant_ceil[3:0];

    // 7-bit exponent sum prevents silent wrap-around at exp=63
    wire [6:0] raw_exp_7b = {2'd0, w_exp} + {2'd0, a_exp} + {6'd0, norm_inc} + {6'd0, ceil_carry};
    wire       exp_ovf    = raw_exp_7b[6];
    wire [5:0] norm_exp   = exp_ovf ? 6'd63 : raw_exp_7b[5:0];

    // 11-bit extended monotonic key for exact non-saturating Radix-16 comparisons
    wire [10:0] eff_key = (w_is_zero || a_is_zero) ? 11'd0 : {1'b0, norm_exp, norm_mant};

    // Exact non-saturating Radix-16 tier thresholds in 11-bit key space:
    //   16x = +4 to 6-bit exponent = exact +64 in {exp6, mant4}
    wire [10:0] thr_t1_up = {1'b0, tau_k_key};
    wire [10:0] thr_t2_up = {1'b0, tau_k_key} + 11'd64;
    wire [10:0] thr_t3_cap = {1'b0, tau_k_key} + 11'd128; // 256 * tau*(K) saturation ceiling
    wire [10:0] thr_t0_up = (tau_k_key > 10'd64) ? ({1'b0, tau_k_key} - 11'd64) : 11'd1;

    wire [10:0] hyst_ext  = {7'd0, hyst_margin};
    wire [10:0] thr_t1_dn = (thr_t1_up > hyst_ext) ? (thr_t1_up - hyst_ext) : 11'd0;
    wire [10:0] thr_t2_dn = (thr_t2_up > hyst_ext) ? (thr_t2_up - hyst_ext) : 11'd0;

    wire is_ood = scale_ovf_in || exp_ovf || (!w_is_zero && !a_is_zero && (eff_key > thr_t3_cap));

    reg [1:0] ideal_tier;
    always @(*) begin
        if (w_is_zero || a_is_zero) begin
            // HW-wire 8'h00 exact-zero contract -> direct Tier-0 prune
            ideal_tier = 2'd0;
        end else if (eff_key >= thr_t2_up || (cur_tier == 2'd3 && eff_key >= thr_t2_dn)) begin
            ideal_tier = 2'd3;
        end else if (eff_key >= thr_t1_up || (cur_tier >= 2'd2 && eff_key >= thr_t1_dn)) begin
            ideal_tier = 2'd2;
        end else if (allow_tier0_prune && (eff_key < thr_t0_up)) begin
            ideal_tier = 2'd0;
        end else begin
            ideal_tier = 2'd1;
        end
    end

    reg [1:0] clamped_tier;
    always @(*) begin
        case (mem_pressure_lvl)
            2'b00: clamped_tier = ideal_tier;
            2'b01: clamped_tier = (ideal_tier > 2'd2) ? 2'd2 : ideal_tier;
            2'b10: clamped_tier = (ideal_tier > 2'd1) ? 2'd1 : ideal_tier;
            2'b11: clamped_tier = (eff_key < thr_t0_up) ? 2'd0 : 2'd1;
            default: clamped_tier = ideal_tier;
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out        <= 1'b0;
            target_tier      <= 2'd1;
            escalate_req     <= 1'b0;
            reclaim_req      <= 1'b0;
            ood_flag         <= 1'b0;
            pressure_clamped <= 1'b0;
        end else begin
            valid_out <= valid_in;
            if (valid_in) begin
                target_tier      <= clamped_tier;
                escalate_req     <= (clamped_tier > cur_tier);
                reclaim_req      <= (clamped_tier < cur_tier);
                ood_flag         <= is_ood;
                pressure_clamped <= (clamped_tier != ideal_tier);
            end else begin
                escalate_req     <= 1'b0;
                reclaim_req      <= 1'b0;
                ood_flag         <= 1'b0;
                pressure_clamped <= 1'b0;
            end
        end
    end
endmodule
