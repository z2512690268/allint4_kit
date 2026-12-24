// =============================================================================
// baseline_bf16_sfu_core.v
// Apples-to-Apples Legacy BF16 + Special Function Unit (SFU) Transformer Core
//
// Synthesized under the exact same PDK & EDA flow as ucmc_core_top for fair
// iso-topology comparison (4x4 systolic array + 1-lane vector/SFU + 1-lane opt):
//   1. bf16_mac_pe / bf16_systolic_tile4x4 : 4x4 BF16xBF16 -> FP32 MAC Array
//   2. sfu_rmsnorm_unit        : RMSNorm sum-of-squares + LUT/NR rsqrt + FP mul
//   3. sfu_rope_unit           : RoPE quarter-wave sin/cos ROM + Givens 2D rot
//   4. sfu_swiglu_softmax_unit : exp2 range-reduction/LUT + reciprocal + SiLU
//   5. fp32_adamw_opt_unit     : Standard FP32 AdamW momentum/variance/rsqrt
// =============================================================================

`timescale 1ns/1ps

// -----------------------------------------------------------------------------
// 1. Standard BF16 x BF16 -> FP32 Fused MAC PE (IEEE-754 BF16 / FP32 format)
// -----------------------------------------------------------------------------
module bf16_mac_pe (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en,
    input  wire        acc_clear,
    input  wire        weight_load,
    input  wire [15:0] a_in,       // BF16: [15] sign, [14:7] exp, [6:0] frac
    input  wire [15:0] w_in,       // BF16
    output reg  [15:0] a_out,
    output reg  [15:0] w_out,
    output reg  [31:0] acc_out     // FP32: [31] sign, [30:23] exp, [22:0] frac
);
    reg [15:0] w_reg;

    // Decode BF16 operands
    wire        a_sign = a_in[15];
    wire [7:0]  a_exp  = a_in[14:7];
    wire [7:0]  a_mant = (a_exp == 8'd0) ? 8'd0 : {1'b1, a_in[6:0]};
    wire        w_sign = w_reg[15];
    wire [7:0]  w_exp  = w_reg[14:7];
    wire [7:0]  w_mant = (w_exp == 8'd0) ? 8'd0 : {1'b1, w_reg[6:0]};

    // Product stage: 8x8 unsigned mantissa mul + 8-bit exponent add - 127
    wire        p_zero = (a_exp == 8'd0) || (w_exp == 8'd0);
    wire        p_sign = a_sign ^ w_sign;
    wire [15:0] p_mant_raw = a_mant * w_mant; // Q2.14 in [0x4000, 0xFE01]
    wire        p_norm_sh  = p_mant_raw[15];
    wire [9:0]  p_exp_raw  = {2'b00, a_exp} + {2'b00, w_exp} + {9'd0, p_norm_sh};
    wire [7:0]  p_exp      = p_zero ? 8'd0 :
                             (p_exp_raw <= 10'd127) ? 8'd0 :
                             ((p_exp_raw - 10'd127) > 10'd254) ? 8'd254 :
                             (p_exp_raw[7:0] - 8'd127);
    wire [23:0] p_sig24    = p_zero ? 24'd0 :
                             (p_norm_sh ? {p_mant_raw, 8'd0} : {p_mant_raw[14:0], 9'd0});

    // FP32 Accumulator decode
    wire        c_sign  = acc_out[31];
    wire [7:0]  c_exp   = acc_out[30:23];
    wire        c_zero  = (c_exp == 8'd0);
    wire [23:0] c_sig24 = c_zero ? 24'd0 : {1'b1, acc_out[22:0]};

    // Align smaller exponent to larger exponent (24-bit barrel right shift)
    wire        p_ge_c  = (p_exp >= c_exp);
    wire [7:0]  big_exp = p_ge_c ? p_exp : c_exp;
    wire [7:0]  exp_dif = p_ge_c ? (p_exp - c_exp) : (c_exp - p_exp);
    wire [4:0]  al_sh   = (exp_dif > 8'd24) ? 5'd24 : exp_dif[4:0];

    wire [23:0] big_sig = p_ge_c ? p_sig24 : c_sig24;
    wire [23:0] sml_sig = (p_ge_c ? c_sig24 : p_sig24) >> al_sh;
    wire        big_sgn = p_ge_c ? p_sign  : c_sign;
    wire        sml_sgn = p_ge_c ? c_sign  : p_sign;

    // Sign-magnitude mantissa add/sub
    wire        same_sgn = (big_sgn == sml_sgn);
    wire [24:0] sum_mag  = same_sgn ? ({1'b0, big_sig} + {1'b0, sml_sig})
                                    : (big_sig >= sml_sig ? ({1'b0, big_sig} - {1'b0, sml_sig})
                                                          : ({1'b0, sml_sig} - {1'b0, big_sig}));
    wire        res_sgn  = same_sgn ? big_sgn : ((big_sig >= sml_sig) ? big_sgn : sml_sgn);

    // Leading-zero detection & normalization (FP32)
    reg [4:0] lzd;
    always @(*) begin
        if      (sum_mag[24]) lzd = 5'd0;
        else if (sum_mag[23]) lzd = 5'd1;
        else if (sum_mag[22]) lzd = 5'd2;
        else if (sum_mag[21]) lzd = 5'd3;
        else if (sum_mag[20]) lzd = 5'd4;
        else if (sum_mag[19]) lzd = 5'd5;
        else if (sum_mag[18]) lzd = 5'd6;
        else if (sum_mag[17]) lzd = 5'd7;
        else if (sum_mag[16]) lzd = 5'd8;
        else if (sum_mag[15]) lzd = 5'd9;
        else if (sum_mag[14]) lzd = 5'd10;
        else if (sum_mag[13]) lzd = 5'd11;
        else if (sum_mag[12]) lzd = 5'd12;
        else if (sum_mag[11]) lzd = 5'd13;
        else if (sum_mag[10]) lzd = 5'd14;
        else if (sum_mag[9])  lzd = 5'd15;
        else if (sum_mag[8])  lzd = 5'd16;
        else if (sum_mag[7])  lzd = 5'd17;
        else if (sum_mag[6])  lzd = 5'd18;
        else if (sum_mag[5])  lzd = 5'd19;
        else if (sum_mag[4])  lzd = 5'd20;
        else if (sum_mag[3])  lzd = 5'd21;
        else if (sum_mag[2])  lzd = 5'd22;
        else if (sum_mag[1])  lzd = 5'd23;
        else                  lzd = 5'd24;
    end

    wire [24:0] norm_sig = sum_mag << lzd;
    wire [8:0]  exp_adj  = {1'b0, big_exp} + 9'd1;
    wire [7:0]  norm_exp = (sum_mag == 25'd0) ? 8'd0 :
                           (exp_adj <= {4'd0, lzd}) ? 8'd0 :
                           ((exp_adj - {4'd0, lzd}) > 9'd254) ? 8'd254 :
                           (exp_adj[7:0] - {3'd0, lzd});
    wire [31:0] fp32_next = (norm_exp == 8'd0) ? 32'd0 : {res_sgn, norm_exp, norm_sig[23:1]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_reg   <= 16'd0;
            a_out   <= 16'd0;
            w_out   <= 16'd0;
            acc_out <= 32'd0;
        end else begin
            if (weight_load) begin
                w_reg <= w_in;
                w_out <= w_in;
            end
            if (acc_clear) begin
                acc_out <= 32'd0;
            end else if (en) begin
                a_out   <= a_in;
                acc_out <= fp32_next;
            end
        end
    end
endmodule


module bf16_systolic_tile4x4 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         en,
    input  wire         acc_clear,
    input  wire         weight_load,
    input  wire [63:0]  a_west_flat,   // 4 x BF16
    input  wire [63:0]  w_north_flat,  // 4 x BF16
    output wire [511:0] acc_flat       // 16 x FP32
);
    wire [15:0] a_wire [0:3][0:4];
    wire [15:0] w_wire [0:4][0:3];

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gen_w
            assign a_wire[r][0] = a_west_flat[r*16 +: 16];
        end
        for (c = 0; c < 4; c = c + 1) begin : gen_n
            assign w_wire[0][c] = w_north_flat[c*16 +: 16];
        end
        for (r = 0; r < 4; r = r + 1) begin : gen_r
            for (c = 0; c < 4; c = c + 1) begin : gen_c
                wire [31:0] pe_acc;
                bf16_mac_pe u_pe (
                    .clk        (clk),
                    .rst_n      (rst_n),
                    .en         (en),
                    .acc_clear  (acc_clear),
                    .weight_load(weight_load),
                    .a_in       (a_wire[r][c]),
                    .w_in       (w_wire[r][c]),
                    .a_out      (a_wire[r][c+1]),
                    .w_out      (w_wire[r+1][c]),
                    .acc_out    (pe_acc)
                );
                assign acc_flat[(r*4 + c)*32 +: 32] = pe_acc;
            end
        end
    endgenerate
endmodule


// -----------------------------------------------------------------------------
// 2. RMSNorm SFU: Sum-of-Squares + LUT + 1-Step Newton-Raphson rsqrt + Scale
// -----------------------------------------------------------------------------
module sfu_rmsnorm_unit (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_in,
    input  wire        acc_reset,
    input  wire [15:0] x_bf16,      // Input activation (BF16)
    input  wire [15:0] gain_bf16,   // Learned gamma weight (BF16)
    output reg         valid_out,
    output reg  [15:0] y_bf16
);
    // Stage 1: Square x in fixed-point significand domain + running variance accum
    reg [31:0] sq_acc;
    reg [15:0] x_s1, g_s1;
    reg        v_s1;

    wire [7:0]  xm = (x_bf16[14:7] == 8'd0) ? 8'd0 : {1'b1, x_bf16[6:0]};
    wire [15:0] xsq = xm * xm;

    // 16-entry rsqrt seed ROM for normalized mantissa [1.0, 2.0) in Q1.14
    function [15:0] rsqrt_lut;
        input [3:0] idx;
        begin
            case (idx)
                4'd0:  rsqrt_lut = 16'd16384; // 1/sqrt(1.000)
                4'd1:  rsqrt_lut = 16'd15896;
                4'd2:  rsqrt_lut = 16'd15447;
                4'd3:  rsqrt_lut = 16'd15035;
                4'd4:  rsqrt_lut = 16'd14654;
                4'd5:  rsqrt_lut = 16'd14301;
                4'd6:  rsqrt_lut = 16'd13972;
                4'd7:  rsqrt_lut = 16'd13665;
                4'd8:  rsqrt_lut = 16'd13377;
                4'd9:  rsqrt_lut = 16'd13107;
                4'd10: rsqrt_lut = 16'd12853;
                4'd11: rsqrt_lut = 16'd12612;
                4'd12: rsqrt_lut = 16'd12385;
                4'd13: rsqrt_lut = 16'd12170;
                4'd14: rsqrt_lut = 16'd11966;
                default: rsqrt_lut = 16'd11772;
            endcase
        end
    endfunction

    // Stage 2: 1-iteration Newton-Raphson refinement y1 = y0 * (1.5 - 0.5*v*y0^2)
    wire [15:0] v_norm  = (sq_acc[23:8] == 16'd0) ? 16'd16384 : sq_acc[23:8];
    wire [15:0] y0      = rsqrt_lut(v_norm[14:11]);
    wire [31:0] y0_sq   = (y0 * y0) >> 14;
    wire [31:0] vy0_sq  = (v_norm * y0_sq[15:0]) >> 15; // 0.5 * v * y0^2
    wire [15:0] nr_fac  = (16'd24576 > vy0_sq[15:0]) ? (16'd24576 - vy0_sq[15:0]) : 16'd8192;
    wire [31:0] rsqrt_y = (y0 * nr_fac) >> 14;

    // Multiply x * rsqrt_y * gain
    wire [7:0]  x1m     = {1'b1, x_s1[6:0]};
    wire [7:0]  g1m     = {1'b1, g_s1[6:0]};
    wire [23:0] xg_prod = x1m * g1m;
    wire [31:0] scaled  = (xg_prod[15:0] * rsqrt_y[15:0]) >> 14;
    wire [7:0]  out_exp = x_s1[14:7] + g_s1[14:7] - 8'd127;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sq_acc    <= 32'd16384;
            x_s1      <= 16'd0;
            g_s1      <= 16'd0;
            v_s1      <= 1'b0;
            valid_out <= 1'b0;
            y_bf16    <= 16'd0;
        end else begin
            v_s1 <= valid_in;
            if (acc_reset) begin
                sq_acc <= {16'd0, xsq} + 32'd1;
            end else if (valid_in) begin
                sq_acc <= sq_acc + {16'd0, xsq};
            end
            if (valid_in) begin
                x_s1 <= x_bf16;
                g_s1 <= gain_bf16;
            end
            valid_out <= v_s1;
            if (v_s1) begin
                y_bf16 <= {x_s1[15] ^ g_s1[15], out_exp, scaled[14:8]};
            end
        end
    end
endmodule


// -----------------------------------------------------------------------------
// 3. RoPE SFU: Phase Accumulator + Quarter-Wave sin/cos ROM + 2D Givens Rotator
// -----------------------------------------------------------------------------
module sfu_rope_unit (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               valid_in,
    input  wire               pos_reset,
    input  wire [15:0]        inv_freq_step, // Angular increment theta_i
    input  wire signed [15:0] x_even_in,     // Q1.14
    input  wire signed [15:0] x_odd_in,      // Q1.14
    output reg                valid_out,
    output reg  signed [15:0] y_even_out,
    output reg  signed [15:0] y_odd_out
);
    reg [15:0] phase_acc;

    // 32-entry quarter-wave sine ROM [0, pi/2) in Q1.14
    function [15:0] sin_qwave_lut;
        input [4:0] idx;
        begin
            case (idx)
                5'd0:  sin_qwave_lut = 16'd0;
                5'd1:  sin_qwave_lut = 16'd804;
                5'd2:  sin_qwave_lut = 16'd1606;
                5'd3:  sin_qwave_lut = 16'd2404;
                5'd4:  sin_qwave_lut = 16'd3196;
                5'd5:  sin_qwave_lut = 16'd3981;
                5'd6:  sin_qwave_lut = 16'd4756;
                5'd7:  sin_qwave_lut = 16'd5520;
                5'd8:  sin_qwave_lut = 16'd6270;
                5'd9:  sin_qwave_lut = 16'd7005;
                5'd10: sin_qwave_lut = 16'd7723;
                5'd11: sin_qwave_lut = 16'd8423;
                5'd12: sin_qwave_lut = 16'd9102;
                5'd13: sin_qwave_lut = 16'd9760;
                5'd14: sin_qwave_lut = 16'd10394;
                5'd15: sin_qwave_lut = 16'd11003;
                5'd16: sin_qwave_lut = 16'd11585;
                5'd17: sin_qwave_lut = 16'd12140;
                5'd18: sin_qwave_lut = 16'd12665;
                5'd19: sin_qwave_lut = 16'd13160;
                5'd20: sin_qwave_lut = 16'd13623;
                5'd21: sin_qwave_lut = 16'd14053;
                5'd22: sin_qwave_lut = 16'd14449;
                5'd23: sin_qwave_lut = 16'd14811;
                5'd24: sin_qwave_lut = 16'd15137;
                5'd25: sin_qwave_lut = 16'd15426;
                5'd26: sin_qwave_lut = 16'd15679;
                5'd27: sin_qwave_lut = 16'd15893;
                5'd28: sin_qwave_lut = 16'd16069;
                5'd29: sin_qwave_lut = 16'd16207;
                5'd30: sin_qwave_lut = 16'd16305;
                default: sin_qwave_lut = 16'd16364;
            endcase
        end
    endfunction

    wire [1:0] quad     = phase_acc[15:14];
    wire [4:0] sin_idx  = quad[0] ? ~phase_acc[13:9] : phase_acc[13:9];
    wire [4:0] cos_idx  = quad[0] ?  phase_acc[13:9] : ~phase_acc[13:9];
    wire [15:0] sin_mag = sin_qwave_lut(sin_idx);
    wire [15:0] cos_mag = sin_qwave_lut(cos_idx);
    wire signed [15:0] sin_v = quad[1] ? -$signed(sin_mag) : $signed(sin_mag);
    wire signed [15:0] cos_v = (quad[1] ^ quad[0]) ? -$signed(cos_mag) : $signed(cos_mag);

    // 4-multiplier 2D Givens rotation
    wire signed [31:0] xc = x_even_in * cos_v;
    wire signed [31:0] ys = x_odd_in  * sin_v;
    wire signed [31:0] xs = x_even_in * sin_v;
    wire signed [31:0] yc = x_odd_in  * cos_v;

    wire signed [31:0] re_rot = (xc - ys) >>> 14;
    wire signed [31:0] im_rot = (xs + yc) >>> 14;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            phase_acc  <= 16'd0;
            valid_out  <= 1'b0;
            y_even_out <= 16'sd0;
            y_odd_out  <= 16'sd0;
        end else begin
            if (pos_reset) begin
                phase_acc <= 16'd0;
            end else if (valid_in) begin
                phase_acc <= phase_acc + inv_freq_step;
            end
            valid_out <= valid_in;
            if (valid_in) begin
                y_even_out <= re_rot[15:0];
                y_odd_out  <= im_rot[15:0];
            end
        end
    end
endmodule


// -----------------------------------------------------------------------------
// 4. SwiGLU / Softmax SFU: exp2 Range Reduction + LUT + Reciprocal + SiLU Mul
// -----------------------------------------------------------------------------
module sfu_swiglu_softmax_unit (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               valid_in,
    input  wire               mode_softmax, // 0: SwiGLU u*silu(v), 1: exp(v)
    input  wire signed [15:0] u_in,         // Q3.12
    input  wire signed [15:0] v_in,         // Q3.12
    output reg                valid_out,
    output reg  signed [15:0] y_out
);
    // Multiply -v by log2(e) ~= 1.4427 (Q2.12 = 5909)
    wire signed [31:0] neg_v_log2e = (-v_in) * 16'sd5909;
    wire signed [15:0] z_q412      = neg_v_log2e[27:12];
    wire signed [3:0]  z_int       = z_q412[15:12];
    wire [11:0]        z_frac      = z_q412[11:0];

    // 16-entry 2^f LUT for f in [0, 1) in Q1.14
    function [15:0] exp2_lut;
        input [3:0] idx;
        begin
            case (idx)
                4'd0:  exp2_lut = 16'd16384;
                4'd1:  exp2_lut = 16'd17109;
                4'd2:  exp2_lut = 16'd17867;
                4'd3:  exp2_lut = 16'd18658;
                4'd4:  exp2_lut = 16'd19484;
                4'd5:  exp2_lut = 16'd20347;
                4'd6:  exp2_lut = 16'd21247;
                4'd7:  exp2_lut = 16'd22188;
                4'd8:  exp2_lut = 16'd23170;
                4'd9:  exp2_lut = 16'd24196;
                4'd10: exp2_lut = 16'd25268;
                4'd11: exp2_lut = 16'd26386;
                4'd12: exp2_lut = 16'd27554;
                4'd13: exp2_lut = 16'd28774;
                4'd14: exp2_lut = 16'd30048;
                default: exp2_lut = 16'd31379;
            endcase
        end
    endfunction

    // Linear interpolation between exp2_lut[idx] and exp2_lut[idx+1]
    wire [15:0] e_lo   = exp2_lut(z_frac[11:8]);
    wire [15:0] e_hi   = (z_frac[11:8] == 4'd15) ? 16'd32768 : exp2_lut(z_frac[11:8] + 4'd1);
    wire [23:0] e_interp = (e_hi - e_lo) * z_frac[7:0];
    wire [15:0] e_mant = e_lo + e_interp[15:8];

    reg [15:0] exp_val;
    always @(*) begin
        if (z_int >= 4'sd3)       exp_val = 16'd65535;
        else if (z_int >= 4'sd0)  exp_val = e_mant << z_int[1:0];
        else if (z_int > -4'sd7)  exp_val = e_mant >> (-z_int);
        else                      exp_val = 16'd0;
    end

    // Stage 1 pipeline register
    reg               s1_valid, s1_sm;
    reg signed [15:0] s1_u, s1_v;
    reg [15:0]        s1_exp;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s1_sm    <= 1'b0;
            s1_u     <= 16'sd0;
            s1_v     <= 16'sd0;
            s1_exp   <= 16'd16384;
        end else begin
            s1_valid <= valid_in;
            if (valid_in) begin
                s1_sm  <= mode_softmax;
                s1_u   <= u_in;
                s1_v   <= v_in;
                s1_exp <= exp_val;
            end
        end
    end

    // Stage 2: Sigmoid reciprocal 1 / (1 + exp(-v)) via LUT + 1 NR step, then u * v * sig
    wire [16:0] denom = 17'd16384 + {1'b0, s1_exp};
    wire [15:0] r_seed = (denom[16]) ? 16'd6144 :
                         (denom[15]) ? 16'd10922 : 16'd14563;
    wire [31:0] dr_prod = (denom[15:0] * r_seed) >> 14;
    wire [15:0] nr_term = (16'd32768 > dr_prod[15:0]) ? (16'd32768 - dr_prod[15:0]) : 16'd2048;
    wire [31:0] sig_q14 = (r_seed * nr_term) >> 14;

    wire signed [31:0] silu_v = (s1_v * $signed({1'b0, sig_q14[14:0]})) >>> 14;
    wire signed [31:0] swiglu = (s1_u * silu_v[15:0]) >>> 12;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            y_out     <= 16'sd0;
        end else begin
            valid_out <= s1_valid;
            if (s1_valid) begin
                y_out <= s1_sm ? $signed({1'b0, s1_exp[15:1]}) : swiglu[15:0];
            end
        end
    end
endmodule


// -----------------------------------------------------------------------------
// 5. Standard FP32 AdamW Optimizer Update Unit (1-lane baseline for E8M0 opt)
// -----------------------------------------------------------------------------
module fp32_adamw_opt_unit (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_in,
    input  wire [31:0] w_fp32_in,
    input  wire [31:0] g_fp32_in,
    input  wire [31:0] m_fp32_in,
    input  wire [31:0] v_fp32_in,
    input  wire [15:0] lr_q15,
    input  wire [15:0] wd_q15,
    output reg         valid_out,
    output reg  [31:0] w_fp32_out,
    output reg  [31:0] m_fp32_out,
    output reg  [31:0] v_fp32_out
);
    // Standard FP32 mantissa-aligned EMA + g^2 + rsqrt + adaptive step datapath
    wire [23:0] g_m = {1'b1, g_fp32_in[22:0]};
    wire [23:0] m_m = {1'b1, m_fp32_in[22:0]};
    wire [23:0] v_m = {1'b1, v_fp32_in[22:0]};
    wire [23:0] w_m = {1'b1, w_fp32_in[22:0]};

    // Stage 1: g^2 (24x24 FP32 multiplier) + beta1/beta2 EMA multipliers
    wire [47:0] g_sq_full = g_m * g_m;
    wire [31:0] m_ema_m   = (m_m * 8'd230 + g_m * 8'd26) >> 8; // beta1 ~= 0.9
    wire [31:0] v_ema_m   = (v_m * 8'd255 + g_sq_full[47:24]) >> 8;

    reg        s1_v;
    reg [31:0] s1_w, s1_m, s1_v_st;
    reg [15:0] s1_lr, s1_wd;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_v    <= 1'b0;
            s1_w    <= 32'd0;
            s1_m    <= 32'd0;
            s1_v_st <= 32'd0;
            s1_lr   <= 16'd0;
            s1_wd   <= 16'd0;
        end else begin
            s1_v <= valid_in;
            if (valid_in) begin
                s1_w    <= w_fp32_in;
                s1_m    <= {g_fp32_in[31], m_fp32_in[30:23], m_ema_m[22:0]};
                s1_v_st <= {1'b0, v_fp32_in[30:23], v_ema_m[22:0]};
                s1_lr   <= lr_q15;
                s1_wd   <= wd_q15;
            end
        end
    end

    // Stage 2: FP32 rsqrt(v) Newton-Raphson + m * rsqrt(v) * lr + weight decay
    wire [15:0] v_hi    = s1_v_st[23:8];
    wire [15:0] rs_seed = 16'd24576 - (v_hi >> 1);
    wire [31:0] rs_nr   = (rs_seed * (16'd24576 - ((v_hi * ((rs_seed * rs_seed) >> 14)) >> 15))) >> 14;
    wire [39:0] step_m  = ({1'b1, s1_m[22:0]} * rs_nr[15:0]) >> 14;
    wire [39:0] lr_step = (step_m[23:0] * s1_lr) >> 15;
    wire [39:0] wd_step = ({1'b1, s1_w[22:0]} * s1_wd) >> 15;
    wire [23:0] w_new_m = {1'b1, s1_w[22:0]} - wd_step[23:0] - lr_step[23:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out  <= 1'b0;
            w_fp32_out <= 32'd0;
            m_fp32_out <= 32'd0;
            v_fp32_out <= 32'd0;
        end else begin
            valid_out <= s1_v;
            if (s1_v) begin
                w_fp32_out <= {s1_w[31], s1_w[30:23], w_new_m[22:0]};
                m_fp32_out <= s1_m;
                v_fp32_out <= s1_v_st;
            end
        end
    end
endmodule


// -----------------------------------------------------------------------------
// 6. Top-Level Legacy BF16 + SFU Transformer Core (Apples-to-Apples Baseline)
// -----------------------------------------------------------------------------
module baseline_bf16_sfu_core (
    input  wire               clk,
    input  wire               rst_n,

    // 4x4 BF16 Systolic Compute Tile
    input  wire               sa_en,
    input  wire               sa_acc_clear,
    input  wire               sa_weight_load,
    input  wire [63:0]        sa_a_west,
    input  wire [63:0]        sa_w_north,
    output wire [511:0]       sa_acc_flat,

    // RMSNorm SFU
    input  wire               rms_valid_in,
    input  wire               rms_acc_reset,
    input  wire [15:0]        rms_x_bf16,
    input  wire [15:0]        rms_gain_bf16,
    output wire               rms_valid_out,
    output wire [15:0]        rms_y_bf16,

    // RoPE SFU
    input  wire               rope_valid_in,
    input  wire               rope_pos_reset,
    input  wire [15:0]        rope_inv_freq_step,
    input  wire signed [15:0] rope_x_even,
    input  wire signed [15:0] rope_x_odd,
    output wire               rope_valid_out,
    output wire signed [15:0] rope_y_even,
    output wire signed [15:0] rope_y_odd,

    // SwiGLU / Softmax SFU
    input  wire               swi_valid_in,
    input  wire               swi_mode_softmax,
    input  wire signed [15:0] swi_u_in,
    input  wire signed [15:0] swi_v_in,
    output wire               swi_valid_out,
    output wire signed [15:0] swi_y_out,

    // FP32 AdamW Optimizer Unit
    input  wire               opt_valid_in,
    input  wire [31:0]        opt_w_in,
    input  wire [31:0]        opt_g_in,
    input  wire [31:0]        opt_m_in,
    input  wire [31:0]        opt_v_in,
    input  wire [15:0]        opt_lr_q15,
    input  wire [15:0]        opt_wd_q15,
    output wire               opt_valid_out,
    output wire [31:0]        opt_w_out,
    output wire [31:0]        opt_m_out,
    output wire [31:0]        opt_v_out
);
    bf16_systolic_tile4x4 u_bf16_sa (
        .clk         (clk),
        .rst_n       (rst_n),
        .en          (sa_en),
        .acc_clear   (sa_acc_clear),
        .weight_load (sa_weight_load),
        .a_west_flat (sa_a_west),
        .w_north_flat(sa_w_north),
        .acc_flat    (sa_acc_flat)
    );

    sfu_rmsnorm_unit u_sfu_rms (
        .clk      (clk),
        .rst_n    (rst_n),
        .valid_in (rms_valid_in),
        .acc_reset(rms_acc_reset),
        .x_bf16   (rms_x_bf16),
        .gain_bf16(rms_gain_bf16),
        .valid_out(rms_valid_out),
        .y_bf16   (rms_y_bf16)
    );

    sfu_rope_unit u_sfu_rope (
        .clk          (clk),
        .rst_n        (rst_n),
        .valid_in     (rope_valid_in),
        .pos_reset    (rope_pos_reset),
        .inv_freq_step(rope_inv_freq_step),
        .x_even_in    (rope_x_even),
        .x_odd_in     (rope_x_odd),
        .valid_out    (rope_valid_out),
        .y_even_out   (rope_y_even),
        .y_odd_out    (rope_y_odd)
    );

    sfu_swiglu_softmax_unit u_sfu_swi (
        .clk         (clk),
        .rst_n       (rst_n),
        .valid_in    (swi_valid_in),
        .mode_softmax(swi_mode_softmax),
        .u_in        (swi_u_in),
        .v_in        (swi_v_in),
        .valid_out   (swi_valid_out),
        .y_out       (swi_y_out)
    );

    fp32_adamw_opt_unit u_opt_fp32 (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_in  (opt_valid_in),
        .w_fp32_in (opt_w_in),
        .g_fp32_in (opt_g_in),
        .m_fp32_in (opt_m_in),
        .v_fp32_in (opt_v_in),
        .lr_q15    (opt_lr_q15),
        .wd_q15    (opt_wd_q15),
        .valid_out (opt_valid_out),
        .w_fp32_out(opt_w_out),
        .m_fp32_out(opt_m_out),
        .v_fp32_out(opt_v_out)
    );
endmodule


// -----------------------------------------------------------------------------
// 7. Fair Additional Baselines (Inference-Only, Pipelined BF16, Competitive INT8+SFU)
// -----------------------------------------------------------------------------

// 7a. Inference-only BF16 + SFU Core (omits FP32 AdamW from critical path)
module baseline_bf16_infer_core (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               sa_en,
    input  wire               sa_acc_clear,
    input  wire               sa_weight_load,
    input  wire [63:0]        sa_a_west,
    input  wire [63:0]        sa_w_north,
    output wire [511:0]       sa_acc_flat,
    input  wire               rms_valid_in,
    input  wire               rms_acc_reset,
    input  wire [15:0]        rms_x_bf16,
    input  wire [15:0]        rms_gain_bf16,
    output wire               rms_valid_out,
    output wire [15:0]        rms_y_bf16,
    input  wire               rope_valid_in,
    input  wire               rope_pos_reset,
    input  wire [15:0]        rope_inv_freq_step,
    input  wire signed [15:0] rope_x_even,
    input  wire signed [15:0] rope_x_odd,
    output wire               rope_valid_out,
    output wire signed [15:0] rope_y_even,
    output wire signed [15:0] rope_y_odd,
    input  wire               swi_valid_in,
    input  wire               swi_mode_softmax,
    input  wire signed [15:0] swi_u_in,
    input  wire signed [15:0] swi_v_in,
    output wire               swi_valid_out,
    output wire signed [15:0] swi_y_out
);
    bf16_systolic_tile4x4 u_bf16_sa (
        .clk(clk), .rst_n(rst_n), .en(sa_en), .acc_clear(sa_acc_clear),
        .weight_load(sa_weight_load), .a_west_flat(sa_a_west),
        .w_north_flat(sa_w_north), .acc_flat(sa_acc_flat)
    );
    sfu_rmsnorm_unit u_sfu_rms (
        .clk(clk), .rst_n(rst_n), .valid_in(rms_valid_in), .acc_reset(rms_acc_reset),
        .x_bf16(rms_x_bf16), .gain_bf16(rms_gain_bf16),
        .valid_out(rms_valid_out), .y_bf16(rms_y_bf16)
    );
    sfu_rope_unit u_sfu_rope (
        .clk(clk), .rst_n(rst_n), .valid_in(rope_valid_in), .pos_reset(rope_pos_reset),
        .inv_freq_step(rope_inv_freq_step), .x_even_in(rope_x_even), .x_odd_in(rope_x_odd),
        .valid_out(rope_valid_out), .y_even_out(rope_y_even), .y_odd_out(rope_y_odd)
    );
    sfu_swiglu_softmax_unit u_sfu_swi (
        .clk(clk), .rst_n(rst_n), .valid_in(swi_valid_in), .mode_softmax(swi_mode_softmax),
        .u_in(swi_u_in), .v_in(swi_v_in), .valid_out(swi_valid_out), .y_out(swi_y_out)
    );
endmodule


// 7g. Fully Pipelined BF16 Training Core (Pipe2 Array + SFUs + Pipe4 FP32 AdamW)


// 7b. 2-Stage Pipelined BF16 MAC PE (splits 8x8 mul from FP32 align/norm accum)
module bf16_mac_pe_pipe2 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en,
    input  wire        acc_clear,
    input  wire        weight_load,
    input  wire [15:0] a_in,
    input  wire [15:0] w_in,
    output reg  [15:0] a_out,
    output reg  [15:0] w_out,
    output reg  [31:0] acc_out
);
    reg [15:0] w_reg;
    wire        a_sign = a_in[15];
    wire [7:0]  a_exp  = a_in[14:7];
    wire [7:0]  a_mant = (a_exp == 8'd0) ? 8'd0 : {1'b1, a_in[6:0]};
    wire        w_sign = w_reg[15];
    wire [7:0]  w_exp  = w_reg[14:7];
    wire [7:0]  w_mant = (w_exp == 8'd0) ? 8'd0 : {1'b1, w_reg[6:0]};

    wire        p_zero = (a_exp == 8'd0) || (w_exp == 8'd0);
    wire        p_sign = a_sign ^ w_sign;
    wire [15:0] p_mant_raw = a_mant * w_mant;
    wire        p_norm_sh  = p_mant_raw[15];
    wire [9:0]  p_exp_raw  = {2'b00, a_exp} + {2'b00, w_exp} + {9'd0, p_norm_sh};
    wire [7:0]  p_exp_w    = p_zero ? 8'd0 :
                             (p_exp_raw <= 10'd127) ? 8'd0 :
                             ((p_exp_raw - 10'd127) > 10'd254) ? 8'd254 :
                             (p_exp_raw[7:0] - 8'd127);
    wire [23:0] p_sig24_w  = p_zero ? 24'd0 :
                             (p_norm_sh ? {p_mant_raw, 8'd0} : {p_mant_raw[14:0], 9'd0});

    // Stage 1 pipeline register (separates multiply from FP32 add/normalize)
    reg        s1_en, s1_clr, s1_p_sign;
    reg [7:0]  s1_p_exp;
    reg [23:0] s1_p_sig24;

    // Stage 2: FP32 alignment + add + LZD normalize
    wire        c_sign  = acc_out[31];
    wire [7:0]  c_exp   = acc_out[30:23];
    wire [23:0] c_sig24 = (c_exp == 8'd0) ? 24'd0 : {1'b1, acc_out[22:0]};
    wire        p_ge_c  = (s1_p_exp >= c_exp);
    wire [7:0]  big_exp = p_ge_c ? s1_p_exp : c_exp;
    wire [7:0]  exp_dif = p_ge_c ? (s1_p_exp - c_exp) : (c_exp - s1_p_exp);
    wire [4:0]  al_sh   = (exp_dif > 8'd24) ? 5'd24 : exp_dif[4:0];
    wire [23:0] big_sig = p_ge_c ? s1_p_sig24 : c_sig24;
    wire [23:0] sml_sig = (p_ge_c ? c_sig24 : s1_p_sig24) >> al_sh;
    wire        big_sgn = p_ge_c ? s1_p_sign : c_sign;
    wire        sml_sgn = p_ge_c ? c_sign    : s1_p_sign;
    wire        same_sgn = (big_sgn == sml_sgn);
    wire [24:0] sum_mag  = same_sgn ? ({1'b0, big_sig} + {1'b0, sml_sig})
                                    : (big_sig >= sml_sig ? ({1'b0, big_sig} - {1'b0, sml_sig})
                                                          : ({1'b0, sml_sig} - {1'b0, big_sig}));
    wire        res_sgn  = same_sgn ? big_sgn : ((big_sig >= sml_sig) ? big_sgn : sml_sgn);

    reg [4:0] lzd;
    always @(*) begin
        if      (sum_mag[24]) lzd = 5'd0;  else if (sum_mag[23]) lzd = 5'd1;
        else if (sum_mag[22]) lzd = 5'd2;  else if (sum_mag[21]) lzd = 5'd3;
        else if (sum_mag[20]) lzd = 5'd4;  else if (sum_mag[19]) lzd = 5'd5;
        else if (sum_mag[18]) lzd = 5'd6;  else if (sum_mag[17]) lzd = 5'd7;
        else if (sum_mag[16]) lzd = 5'd8;  else if (sum_mag[15]) lzd = 5'd9;
        else if (sum_mag[14]) lzd = 5'd10; else if (sum_mag[13]) lzd = 5'd11;
        else if (sum_mag[12]) lzd = 5'd12; else if (sum_mag[11]) lzd = 5'd13;
        else if (sum_mag[10]) lzd = 5'd14; else if (sum_mag[9])  lzd = 5'd15;
        else if (sum_mag[8])  lzd = 5'd16; else if (sum_mag[7])  lzd = 5'd17;
        else if (sum_mag[6])  lzd = 5'd18; else if (sum_mag[5])  lzd = 5'd19;
        else if (sum_mag[4])  lzd = 5'd20; else if (sum_mag[3])  lzd = 5'd21;
        else if (sum_mag[2])  lzd = 5'd22; else if (sum_mag[1])  lzd = 5'd23;
        else                  lzd = 5'd24;
    end

    wire [24:0] norm_sig = sum_mag << lzd;
    wire [8:0]  exp_adj  = {1'b0, big_exp} + 9'd1;
    wire [7:0]  norm_exp = (sum_mag == 25'd0) ? 8'd0 :
                           (exp_adj <= {4'd0, lzd}) ? 8'd0 :
                           ((exp_adj - {4'd0, lzd}) > 9'd254) ? 8'd254 :
                           (exp_adj[7:0] - {3'd0, lzd});
    wire [31:0] fp32_next = (norm_exp == 8'd0) ? 32'd0 : {res_sgn, norm_exp, norm_sig[23:1]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_reg <= 16'd0; a_out <= 16'd0; w_out <= 16'd0;
            s1_en <= 1'b0; s1_clr <= 1'b0; s1_p_sign <= 1'b0;
            s1_p_exp <= 8'd0; s1_p_sig24 <= 24'd0; acc_out <= 32'd0;
        end else begin
            if (weight_load) begin w_reg <= w_in; w_out <= w_in; end
            if (en) a_out <= a_in;
            s1_en      <= en;
            s1_clr     <= acc_clear;
            s1_p_sign  <= p_sign;
            s1_p_exp   <= p_exp_w;
            s1_p_sig24 <= p_sig24_w;
            if (s1_clr)      acc_out <= 32'd0;
            else if (s1_en)  acc_out <= fp32_next;
        end
    end
endmodule


module bf16_pipe2_systolic_tile4x4 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         en,
    input  wire         acc_clear,
    input  wire         weight_load,
    input  wire [63:0]  a_west_flat,
    input  wire [63:0]  w_north_flat,
    output wire [511:0] acc_flat
);
    wire [15:0] a_wire [0:3][0:4];
    wire [15:0] w_wire [0:4][0:3];
    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gw assign a_wire[r][0] = a_west_flat[r*16 +: 16]; end
        for (c = 0; c < 4; c = c + 1) begin : gn assign w_wire[0][c] = w_north_flat[c*16 +: 16]; end
        for (r = 0; r < 4; r = r + 1) begin : gr
            for (c = 0; c < 4; c = c + 1) begin : gc
                wire [31:0] pe_acc;
                bf16_mac_pe_pipe2 u_pe (
                    .clk(clk), .rst_n(rst_n), .en(en), .acc_clear(acc_clear),
                    .weight_load(weight_load), .a_in(a_wire[r][c]), .w_in(w_wire[r][c]),
                    .a_out(a_wire[r][c+1]), .w_out(w_wire[r+1][c]), .acc_out(pe_acc)
                );
                assign acc_flat[(r*4 + c)*32 +: 32] = pe_acc;
            end
        end
    endgenerate
endmodule


// 7c. Competitive Low-Bit INT8 (2-lane dot2 iso-16b) + Legacy SFU Core
module int8_dot2_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               en,
    input  wire               acc_clear,
    input  wire               weight_load,
    input  wire [15:0]        a_in,   // 2 x signed INT8 (iso-16b bus)
    input  wire [15:0]        w_in,   // 2 x signed INT8
    output reg  [15:0]        a_out,
    output reg  [15:0]        w_out,
    output reg  signed [31:0] acc_out
);
    reg [15:0] w_reg;
    wire signed [7:0] a0 = a_in[7:0],  a1 = a_in[15:8];
    wire signed [7:0] w0 = w_reg[7:0], w1 = w_reg[15:8];
    wire signed [15:0] p0 = a0 * w0;
    wire signed [15:0] p1 = a1 * w1;
    wire signed [16:0] dot2 = {p0[15], p0} + {p1[15], p1};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_reg <= 16'd0; a_out <= 16'd0; w_out <= 16'd0; acc_out <= 32'sd0;
        end else begin
            if (weight_load) begin w_reg <= w_in; w_out <= w_in; end
            if (acc_clear) acc_out <= 32'sd0;
            else if (en) begin
                a_out   <= a_in;
                acc_out <= acc_out + {{15{dot2[16]}}, dot2};
            end
        end
    end
endmodule


module int8_dot2_systolic_tile4x4 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         en,
    input  wire         acc_clear,
    input  wire         weight_load,
    input  wire [63:0]  a_west_flat,
    input  wire [63:0]  w_north_flat,
    output wire [511:0] acc_flat
);
    wire [15:0] a_wire [0:3][0:4];
    wire [15:0] w_wire [0:4][0:3];
    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gw assign a_wire[r][0] = a_west_flat[r*16 +: 16]; end
        for (c = 0; c < 4; c = c + 1) begin : gn assign w_wire[0][c] = w_north_flat[c*16 +: 16]; end
        for (r = 0; r < 4; r = r + 1) begin : gr
            for (c = 0; c < 4; c = c + 1) begin : gc
                wire signed [31:0] pe_acc;
                int8_dot2_pe u_pe (
                    .clk(clk), .rst_n(rst_n), .en(en), .acc_clear(acc_clear),
                    .weight_load(weight_load), .a_in(a_wire[r][c]), .w_in(w_wire[r][c]),
                    .a_out(a_wire[r][c+1]), .w_out(w_wire[r+1][c]), .acc_out(pe_acc)
                );
                assign acc_flat[(r*4 + c)*32 +: 32] = pe_acc;
            end
        end
    endgenerate
endmodule


module baseline_int8_sfu_core (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               sa_en,
    input  wire               sa_acc_clear,
    input  wire               sa_weight_load,
    input  wire [63:0]        sa_a_west,
    input  wire [63:0]        sa_w_north,
    output wire [511:0]       sa_acc_flat,
    input  wire               rms_valid_in,
    input  wire               rms_acc_reset,
    input  wire [15:0]        rms_x_bf16,
    input  wire [15:0]        rms_gain_bf16,
    output wire               rms_valid_out,
    output wire [15:0]        rms_y_bf16,
    input  wire               rope_valid_in,
    input  wire               rope_pos_reset,
    input  wire [15:0]        rope_inv_freq_step,
    input  wire signed [15:0] rope_x_even,
    input  wire signed [15:0] rope_x_odd,
    output wire               rope_valid_out,
    output wire signed [15:0] rope_y_even,
    output wire signed [15:0] rope_y_odd,
    input  wire               swi_valid_in,
    input  wire               swi_mode_softmax,
    input  wire signed [15:0] swi_u_in,
    input  wire signed [15:0] swi_v_in,
    output wire               swi_valid_out,
    output wire signed [15:0] swi_y_out
);
    int8_dot2_systolic_tile4x4 u_i8_sa (
        .clk(clk), .rst_n(rst_n), .en(sa_en), .acc_clear(sa_acc_clear),
        .weight_load(sa_weight_load), .a_west_flat(sa_a_west),
        .w_north_flat(sa_w_north), .acc_flat(sa_acc_flat)
    );
    sfu_rmsnorm_unit u_sfu_rms (
        .clk(clk), .rst_n(rst_n), .valid_in(rms_valid_in), .acc_reset(rms_acc_reset),
        .x_bf16(rms_x_bf16), .gain_bf16(rms_gain_bf16),
        .valid_out(rms_valid_out), .y_bf16(rms_y_bf16)
    );
    sfu_rope_unit u_sfu_rope (
        .clk(clk), .rst_n(rst_n), .valid_in(rope_valid_in), .pos_reset(rope_pos_reset),
        .inv_freq_step(rope_inv_freq_step), .x_even_in(rope_x_even), .x_odd_in(rope_x_odd),
        .valid_out(rope_valid_out), .y_even_out(rope_y_even), .y_odd_out(rope_y_odd)
    );
    sfu_swiglu_softmax_unit u_sfu_swi (
        .clk(clk), .rst_n(rst_n), .valid_in(swi_valid_in), .mode_softmax(swi_mode_softmax),
        .u_in(swi_u_in), .v_in(swi_v_in), .valid_out(swi_valid_out), .y_out(swi_y_out)
    );
endmodule


// 7g. Fully Pipelined BF16 Training Core (Pipe2 Array + SFUs + Pipe4 FP32 AdamW)


// 7d. Complete 2-Stage Pipelined BF16 + SFU Training Core (with FP32 AdamW)
module baseline_bf16_pipe2_core (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               sa_en,
    input  wire               sa_acc_clear,
    input  wire               sa_weight_load,
    input  wire [63:0]        sa_a_west,
    input  wire [63:0]        sa_w_north,
    output wire [511:0]       sa_acc_flat,
    input  wire               rms_valid_in,
    input  wire               rms_acc_reset,
    input  wire [15:0]        rms_x_bf16,
    input  wire [15:0]        rms_gain_bf16,
    output wire               rms_valid_out,
    output wire [15:0]        rms_y_bf16,
    input  wire               rope_valid_in,
    input  wire               rope_pos_reset,
    input  wire [15:0]        rope_inv_freq_step,
    input  wire signed [15:0] rope_x_even,
    input  wire signed [15:0] rope_x_odd,
    output wire               rope_valid_out,
    output wire signed [15:0] rope_y_even,
    output wire signed [15:0] rope_y_odd,
    input  wire               swi_valid_in,
    input  wire               swi_mode_softmax,
    input  wire signed [15:0] swi_u_in,
    input  wire signed [15:0] swi_v_in,
    output wire               swi_valid_out,
    output wire signed [15:0] swi_y_out,
    input  wire               opt_valid_in,
    input  wire [31:0]        opt_w_in,
    input  wire [31:0]        opt_g_in,
    input  wire [31:0]        opt_m_in,
    input  wire [31:0]        opt_v_in,
    input  wire [15:0]        opt_lr_q15,
    input  wire [15:0]        opt_wd_q15,
    output wire               opt_valid_out,
    output wire [31:0]        opt_w_out,
    output wire [31:0]        opt_m_out,
    output wire [31:0]        opt_v_out
);
    bf16_pipe2_systolic_tile4x4 u_bf16_p2_sa (
        .clk(clk), .rst_n(rst_n), .en(sa_en), .acc_clear(sa_acc_clear),
        .weight_load(sa_weight_load), .a_west_flat(sa_a_west),
        .w_north_flat(sa_w_north), .acc_flat(sa_acc_flat)
    );
    sfu_rmsnorm_unit u_sfu_rms (
        .clk(clk), .rst_n(rst_n), .valid_in(rms_valid_in), .acc_reset(rms_acc_reset),
        .x_bf16(rms_x_bf16), .gain_bf16(rms_gain_bf16),
        .valid_out(rms_valid_out), .y_bf16(rms_y_bf16)
    );
    sfu_rope_unit u_sfu_rope (
        .clk(clk), .rst_n(rst_n), .valid_in(rope_valid_in), .pos_reset(rope_pos_reset),
        .inv_freq_step(rope_inv_freq_step), .x_even_in(rope_x_even), .x_odd_in(rope_x_odd),
        .valid_out(rope_valid_out), .y_even_out(rope_y_even), .y_odd_out(rope_y_odd)
    );
    sfu_swiglu_softmax_unit u_sfu_swi (
        .clk(clk), .rst_n(rst_n), .valid_in(swi_valid_in), .mode_softmax(swi_mode_softmax),
        .u_in(swi_u_in), .v_in(swi_v_in), .valid_out(swi_valid_out), .y_out(swi_y_out)
    );
    fp32_adamw_opt_unit u_opt_fp32 (
        .clk(clk), .rst_n(rst_n), .valid_in(opt_valid_in),
        .w_fp32_in(opt_w_in), .g_fp32_in(opt_g_in), .m_fp32_in(opt_m_in), .v_fp32_in(opt_v_in),
        .lr_q15(opt_lr_q15), .wd_q15(opt_wd_q15),
        .valid_out(opt_valid_out), .w_fp32_out(opt_w_out), .m_fp32_out(opt_m_out), .v_fp32_out(opt_v_out)
    );
endmodule


// 7e. Complete 2-Stage Pipelined BF16 + SFU Inference Core (no AdamW)
module baseline_bf16_pipe2_infer_core (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               sa_en,
    input  wire               sa_acc_clear,
    input  wire               sa_weight_load,
    input  wire [63:0]        sa_a_west,
    input  wire [63:0]        sa_w_north,
    output wire [511:0]       sa_acc_flat,
    input  wire               rms_valid_in,
    input  wire               rms_acc_reset,
    input  wire [15:0]        rms_x_bf16,
    input  wire [15:0]        rms_gain_bf16,
    output wire               rms_valid_out,
    output wire [15:0]        rms_y_bf16,
    input  wire               rope_valid_in,
    input  wire               rope_pos_reset,
    input  wire [15:0]        rope_inv_freq_step,
    input  wire signed [15:0] rope_x_even,
    input  wire signed [15:0] rope_x_odd,
    output wire               rope_valid_out,
    output wire signed [15:0] rope_y_even,
    output wire signed [15:0] rope_y_odd,
    input  wire               swi_valid_in,
    input  wire               swi_mode_softmax,
    input  wire signed [15:0] swi_u_in,
    input  wire signed [15:0] swi_v_in,
    output wire               swi_valid_out,
    output wire signed [15:0] swi_y_out
);
    bf16_pipe2_systolic_tile4x4 u_bf16_p2_sa (
        .clk(clk), .rst_n(rst_n), .en(sa_en), .acc_clear(sa_acc_clear),
        .weight_load(sa_weight_load), .a_west_flat(sa_a_west),
        .w_north_flat(sa_w_north), .acc_flat(sa_acc_flat)
    );
    sfu_rmsnorm_unit u_sfu_rms (
        .clk(clk), .rst_n(rst_n), .valid_in(rms_valid_in), .acc_reset(rms_acc_reset),
        .x_bf16(rms_x_bf16), .gain_bf16(rms_gain_bf16),
        .valid_out(rms_valid_out), .y_bf16(rms_y_bf16)
    );
    sfu_rope_unit u_sfu_rope (
        .clk(clk), .rst_n(rst_n), .valid_in(rope_valid_in), .pos_reset(rope_pos_reset),
        .inv_freq_step(rope_inv_freq_step), .x_even_in(rope_x_even), .x_odd_in(rope_x_odd),
        .valid_out(rope_valid_out), .y_even_out(rope_y_even), .y_odd_out(rope_y_odd)
    );
    sfu_swiglu_softmax_unit u_sfu_swi (
        .clk(clk), .rst_n(rst_n), .valid_in(swi_valid_in), .mode_softmax(swi_mode_softmax),
        .u_in(swi_u_in), .v_in(swi_v_in), .valid_out(swi_valid_out), .y_out(swi_y_out)
    );
endmodule


// 7f. 4-Stage Pipelined FP32 AdamW Optimizer (eliminates optimizer clock bottleneck)
module fp32_adamw_opt_pipe4 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_in,
    input  wire [31:0] w_fp32_in,
    input  wire [31:0] g_fp32_in,
    input  wire [31:0] m_fp32_in,
    input  wire [31:0] v_fp32_in,
    input  wire [15:0] lr_q15,
    input  wire [15:0] wd_q15,
    output reg         valid_out,
    output reg  [31:0] w_fp32_out,
    output reg  [31:0] m_fp32_out,
    output reg  [31:0] v_fp32_out
);
    wire [23:0] g_m = {1'b1, g_fp32_in[22:0]};
    wire [23:0] m_m = {1'b1, m_fp32_in[22:0]};
    wire [23:0] v_m = {1'b1, v_fp32_in[22:0]};

    // Stage 1: g^2 + beta1/beta2 EMA
    wire [47:0] g_sq_full = g_m * g_m;
    wire [31:0] m_ema_m   = (m_m * 8'd230 + g_m * 8'd26) >> 8;
    wire [31:0] v_ema_m   = (v_m * 8'd255 + g_sq_full[47:24]) >> 8;

    reg        s1_v, s2_v, s3_v;
    reg [31:0] s1_w, s1_m, s1_v_st;
    reg [15:0] s1_lr, s1_wd;
    reg [31:0] s2_w, s2_m, s2_v_st;
    reg [15:0] s2_lr, s2_wd, s2_rs_seed, s2_rs_sq_v;
    reg [31:0] s3_w, s3_m, s3_v_st;
    reg [15:0] s3_lr, s3_wd;
    reg [23:0] s3_step_m;

    // Stage 2: rsqrt seed & v_hi * seed^2
    wire [15:0] v_hi    = s1_v_st[23:8];
    wire [15:0] rs_seed = 16'd24576 - (v_hi >> 1);
    wire [31:0] rs_sq   = (rs_seed * rs_seed) >> 14;
    wire [31:0] v_rs_sq = (v_hi * rs_sq[15:0]) >> 15;

    // Stage 3: NR finish & m * rsqrt(v)
    wire [31:0] rs_nr   = (s2_rs_seed * (16'd24576 - s2_rs_sq_v)) >> 14;
    wire [39:0] step_m  = ({1'b1, s2_m[22:0]} * rs_nr[15:0]) >> 14;

    // Stage 4: lr_step + wd_step + weight update
    wire [39:0] lr_step = (s3_step_m * s3_lr) >> 15;
    wire [39:0] wd_step = ({1'b1, s3_w[22:0]} * s3_wd) >> 15;
    wire [23:0] w_new_m = {1'b1, s3_w[22:0]} - wd_step[23:0] - lr_step[23:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_v <= 1'b0; s2_v <= 1'b0; s3_v <= 1'b0; valid_out <= 1'b0;
            s1_w <= 32'd0; s1_m <= 32'd0; s1_v_st <= 32'd0; s1_lr <= 16'd0; s1_wd <= 16'd0;
            s2_w <= 32'd0; s2_m <= 32'd0; s2_v_st <= 32'd0; s2_lr <= 16'd0; s2_wd <= 16'd0;
            s2_rs_seed <= 16'd0; s2_rs_sq_v <= 16'd0;
            s3_w <= 32'd0; s3_m <= 32'd0; s3_v_st <= 32'd0; s3_lr <= 16'd0; s3_wd <= 16'd0;
            s3_step_m <= 24'd0;
            w_fp32_out <= 32'd0; m_fp32_out <= 32'd0; v_fp32_out <= 32'd0;
        end else begin
            s1_v <= valid_in;
            if (valid_in) begin
                s1_w    <= w_fp32_in;
                s1_m    <= {g_fp32_in[31], m_fp32_in[30:23], m_ema_m[22:0]};
                s1_v_st <= {1'b0, v_fp32_in[30:23], v_ema_m[22:0]};
                s1_lr   <= lr_q15;
                s1_wd   <= wd_q15;
            end
            s2_v <= s1_v;
            if (s1_v) begin
                s2_w <= s1_w; s2_m <= s1_m; s2_v_st <= s1_v_st;
                s2_lr <= s1_lr; s2_wd <= s1_wd;
                s2_rs_seed <= rs_seed;
                s2_rs_sq_v <= v_rs_sq[15:0];
            end
            s3_v <= s2_v;
            if (s2_v) begin
                s3_w <= s2_w; s3_m <= s2_m; s3_v_st <= s2_v_st;
                s3_lr <= s2_lr; s3_wd <= s2_wd;
                s3_step_m <= step_m[23:0];
            end
            valid_out <= s3_v;
            if (s3_v) begin
                w_fp32_out <= {s3_w[31], s3_w[30:23], w_new_m[22:0]};
                m_fp32_out <= s3_m;
                v_fp32_out <= s3_v_st;
            end
        end
    end
endmodule


// 7g. Fully Pipelined BF16 Training Core (Pipe2 Array + SFUs + Pipe4 FP32 AdamW)
module baseline_bf16_optpipe_core (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               sa_en,
    input  wire               sa_acc_clear,
    input  wire               sa_weight_load,
    input  wire [63:0]        sa_a_west,
    input  wire [63:0]        sa_w_north,
    output wire [511:0]       sa_acc_flat,
    input  wire               rms_valid_in,
    input  wire               rms_acc_reset,
    input  wire [15:0]        rms_x_bf16,
    input  wire [15:0]        rms_gain_bf16,
    output wire               rms_valid_out,
    output wire [15:0]        rms_y_bf16,
    input  wire               rope_valid_in,
    input  wire               rope_pos_reset,
    input  wire [15:0]        rope_inv_freq_step,
    input  wire signed [15:0] rope_x_even,
    input  wire signed [15:0] rope_x_odd,
    output wire               rope_valid_out,
    output wire signed [15:0] rope_y_even,
    output wire signed [15:0] rope_y_odd,
    input  wire               swi_valid_in,
    input  wire               swi_mode_softmax,
    input  wire signed [15:0] swi_u_in,
    input  wire signed [15:0] swi_v_in,
    output wire               swi_valid_out,
    output wire signed [15:0] swi_y_out,
    input  wire               opt_valid_in,
    input  wire [31:0]        opt_w_in,
    input  wire [31:0]        opt_g_in,
    input  wire [31:0]        opt_m_in,
    input  wire [31:0]        opt_v_in,
    input  wire [15:0]        opt_lr_q15,
    input  wire [15:0]        opt_wd_q15,
    output wire               opt_valid_out,
    output wire [31:0]        opt_w_out,
    output wire [31:0]        opt_m_out,
    output wire [31:0]        opt_v_out
);
    bf16_pipe2_systolic_tile4x4 u_bf16_p2_sa (
        .clk(clk), .rst_n(rst_n), .en(sa_en), .acc_clear(sa_acc_clear),
        .weight_load(sa_weight_load), .a_west_flat(sa_a_west),
        .w_north_flat(sa_w_north), .acc_flat(sa_acc_flat)
    );
    sfu_rmsnorm_unit u_sfu_rms (
        .clk(clk), .rst_n(rst_n), .valid_in(rms_valid_in), .acc_reset(rms_acc_reset),
        .x_bf16(rms_x_bf16), .gain_bf16(rms_gain_bf16),
        .valid_out(rms_valid_out), .y_bf16(rms_y_bf16)
    );
    sfu_rope_unit u_sfu_rope (
        .clk(clk), .rst_n(rst_n), .valid_in(rope_valid_in), .pos_reset(rope_pos_reset),
        .inv_freq_step(rope_inv_freq_step), .x_even_in(rope_x_even), .x_odd_in(rope_x_odd),
        .valid_out(rope_valid_out), .y_even_out(rope_y_even), .y_odd_out(rope_y_odd)
    );
    sfu_swiglu_softmax_unit u_sfu_swi (
        .clk(clk), .rst_n(rst_n), .valid_in(swi_valid_in), .mode_softmax(swi_mode_softmax),
        .u_in(swi_u_in), .v_in(swi_v_in), .valid_out(swi_valid_out), .y_out(swi_y_out)
    );
    fp32_adamw_opt_pipe4 u_opt_fp32_p4 (
        .clk(clk), .rst_n(rst_n), .valid_in(opt_valid_in),
        .w_fp32_in(opt_w_in), .g_fp32_in(opt_g_in), .m_fp32_in(opt_m_in), .v_fp32_in(opt_v_in),
        .lr_q15(opt_lr_q15), .wd_q15(opt_wd_q15),
        .valid_out(opt_valid_out), .w_fp32_out(opt_w_out), .m_fp32_out(opt_m_out), .v_fp32_out(opt_v_out)
    );
endmodule


// 7h. 3-Stage Pipelined SwiGLU / Softmax SFU (unblocks SFU critical path)
module sfu_swiglu_softmax_pipe3 (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               valid_in,
    input  wire               mode_softmax,
    input  wire signed [15:0] u_in,
    input  wire signed [15:0] v_in,
    output reg                valid_out,
    output reg  signed [15:0] y_out
);
    wire signed [31:0] neg_v_log2e = (-v_in) * 16'sd5909;
    wire signed [15:0] z_q412      = neg_v_log2e[27:12];
    wire signed [3:0]  z_int       = z_q412[15:12];
    wire [11:0]        z_frac      = z_q412[11:0];

    function [15:0] exp2_lut;
        input [3:0] idx;
        begin
            case (idx)
                4'd0:  exp2_lut = 16'd16384;
                4'd1:  exp2_lut = 16'd17109;
                4'd2:  exp2_lut = 16'd17867;
                4'd3:  exp2_lut = 16'd18658;
                4'd4:  exp2_lut = 16'd19484;
                4'd5:  exp2_lut = 16'd20347;
                4'd6:  exp2_lut = 16'd21247;
                4'd7:  exp2_lut = 16'd22188;
                4'd8:  exp2_lut = 16'd23170;
                4'd9:  exp2_lut = 16'd24196;
                4'd10: exp2_lut = 16'd25268;
                4'd11: exp2_lut = 16'd26386;
                4'd12: exp2_lut = 16'd27554;
                4'd13: exp2_lut = 16'd28774;
                4'd14: exp2_lut = 16'd30048;
                default: exp2_lut = 16'd31379;
            endcase
        end
    endfunction

    wire [15:0] e_lo     = exp2_lut(z_frac[11:8]);
    wire [15:0] e_hi     = (z_frac[11:8] == 4'd15) ? 16'd32768 : exp2_lut(z_frac[11:8] + 4'd1);
    wire [23:0] e_interp = (e_hi - e_lo) * z_frac[7:0];
    wire [15:0] e_mant   = e_lo + e_interp[15:8];
    reg [15:0] exp_val;
    always @(*) begin
        if (z_int >= 4'sd3)       exp_val = 16'd65535;
        else if (z_int >= 4'sd0)  exp_val = e_mant << z_int[1:0];
        else if (z_int > -4'sd7)  exp_val = e_mant >> (-z_int);
        else                      exp_val = 16'd0;
    end

    // Stage 1 reg
    reg               s1_v, s1_sm;
    reg signed [15:0] s1_u, s1_val;
    reg [15:0]        s1_exp;

    // Stage 2: NR reciprocal 1/(1+exp(-v)) -> reg
    wire [16:0] denom   = 17'd16384 + {1'b0, s1_exp};
    wire [15:0] r_seed  = (denom[16]) ? 16'd6144 : ((denom[15]) ? 16'd10922 : 16'd14563);
    wire [31:0] dr_prod = (denom[15:0] * r_seed) >> 14;
    wire [15:0] nr_term = (16'd32768 > dr_prod[15:0]) ? (16'd32768 - dr_prod[15:0]) : 16'd2048;
    wire [31:0] sig_q14 = (r_seed * nr_term) >> 14;

    reg               s2_v, s2_sm;
    reg signed [15:0] s2_u, s2_val;
    reg [15:0]        s2_exp;
    reg [14:0]        s2_sig;

    // Stage 3: u * v * sig
    wire signed [31:0] silu_v = (s2_val * $signed({1'b0, s2_sig})) >>> 14;
    wire signed [31:0] swiglu = (s2_u * silu_v[15:0]) >>> 12;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_v <= 1'b0; s1_sm <= 1'b0; s1_u <= 16'sd0; s1_val <= 16'sd0; s1_exp <= 16'd16384;
            s2_v <= 1'b0; s2_sm <= 1'b0; s2_u <= 16'sd0; s2_val <= 16'sd0; s2_exp <= 16'd16384; s2_sig <= 15'd8192;
            valid_out <= 1'b0; y_out <= 16'sd0;
        end else begin
            s1_v <= valid_in;
            if (valid_in) begin
                s1_sm <= mode_softmax; s1_u <= u_in; s1_val <= v_in; s1_exp <= exp_val;
            end
            s2_v <= s1_v;
            if (s1_v) begin
                s2_sm <= s1_sm; s2_u <= s1_u; s2_val <= s1_val; s2_exp <= s1_exp; s2_sig <= sig_q14[14:0];
            end
            valid_out <= s2_v;
            if (s2_v) begin
                y_out <= s2_sm ? $signed({1'b0, s2_exp[15:1]}) : swiglu[15:0];
            end
        end
    end
endmodule


// 7i. All-Pipelined BF16+SFU Training Core (Pipe2 Array + Pipe3 SwiGLU + Pipe4 AdamW)
module baseline_bf16_allpipe_core (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               sa_en,
    input  wire               sa_acc_clear,
    input  wire               sa_weight_load,
    input  wire [63:0]        sa_a_west,
    input  wire [63:0]        sa_w_north,
    output wire [511:0]       sa_acc_flat,
    input  wire               rms_valid_in,
    input  wire               rms_acc_reset,
    input  wire [15:0]        rms_x_bf16,
    input  wire [15:0]        rms_gain_bf16,
    output wire               rms_valid_out,
    output wire [15:0]        rms_y_bf16,
    input  wire               rope_valid_in,
    input  wire               rope_pos_reset,
    input  wire [15:0]        rope_inv_freq_step,
    input  wire signed [15:0] rope_x_even,
    input  wire signed [15:0] rope_x_odd,
    output wire               rope_valid_out,
    output wire signed [15:0] rope_y_even,
    output wire signed [15:0] rope_y_odd,
    input  wire               swi_valid_in,
    input  wire               swi_mode_softmax,
    input  wire signed [15:0] swi_u_in,
    input  wire signed [15:0] swi_v_in,
    output wire               swi_valid_out,
    output wire signed [15:0] swi_y_out,
    input  wire               opt_valid_in,
    input  wire [31:0]        opt_w_in,
    input  wire [31:0]        opt_g_in,
    input  wire [31:0]        opt_m_in,
    input  wire [31:0]        opt_v_in,
    input  wire [15:0]        opt_lr_q15,
    input  wire [15:0]        opt_wd_q15,
    output wire               opt_valid_out,
    output wire [31:0]        opt_w_out,
    output wire [31:0]        opt_m_out,
    output wire [31:0]        opt_v_out
);
    bf16_pipe2_systolic_tile4x4 u_bf16_p2_sa (
        .clk(clk), .rst_n(rst_n), .en(sa_en), .acc_clear(sa_acc_clear),
        .weight_load(sa_weight_load), .a_west_flat(sa_a_west),
        .w_north_flat(sa_w_north), .acc_flat(sa_acc_flat)
    );
    sfu_rmsnorm_unit u_sfu_rms (
        .clk(clk), .rst_n(rst_n), .valid_in(rms_valid_in), .acc_reset(rms_acc_reset),
        .x_bf16(rms_x_bf16), .gain_bf16(rms_gain_bf16),
        .valid_out(rms_valid_out), .y_bf16(rms_y_bf16)
    );
    sfu_rope_unit u_sfu_rope (
        .clk(clk), .rst_n(rst_n), .valid_in(rope_valid_in), .pos_reset(rope_pos_reset),
        .inv_freq_step(rope_inv_freq_step), .x_even_in(rope_x_even), .x_odd_in(rope_x_odd),
        .valid_out(rope_valid_out), .y_even_out(rope_y_even), .y_odd_out(rope_y_odd)
    );
    sfu_swiglu_softmax_pipe3 u_sfu_swi_p3 (
        .clk(clk), .rst_n(rst_n), .valid_in(swi_valid_in), .mode_softmax(swi_mode_softmax),
        .u_in(swi_u_in), .v_in(swi_v_in), .valid_out(swi_valid_out), .y_out(swi_y_out)
    );
    fp32_adamw_opt_pipe4 u_opt_fp32_p4 (
        .clk(clk), .rst_n(rst_n), .valid_in(opt_valid_in),
        .w_fp32_in(opt_w_in), .g_fp32_in(opt_g_in), .m_fp32_in(opt_m_in), .v_fp32_in(opt_v_in),
        .lr_q15(opt_lr_q15), .wd_q15(opt_wd_q15),
        .valid_out(opt_valid_out), .w_fp32_out(opt_w_out), .m_fp32_out(opt_m_out), .v_fp32_out(opt_v_out)
    );
endmodule


// 7j. Synthesized Same-Model BF16 Recurrent UCMC Core (ZERO legacy Transformer SFUs!)
// Combines Pipe2 BF16 systolic array + conformal mixer + Pipe4 FP32 AdamW for apples-to-apples
// hardware-only attribution against UCMC-Silicon without legacy RMSNorm/RoPE/SwiGLU SFUs.
module baseline_bf16_ucmc_core (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               sa_en,
    input  wire               sa_acc_clear,
    input  wire               sa_weight_load,
    input  wire [63:0]        sa_a_west,
    input  wire [63:0]        sa_w_north,
    output wire [511:0]       sa_acc_flat,
    input  wire               cm_valid_in,
    input  wire               cm_seq_reset,
    input  wire [1:0]         cm_mode,
    input  wire signed [15:0] cm_q_in,
    input  wire signed [15:0] cm_k_in,
    input  wire signed [15:0] cm_v_in,
    input  wire signed [15:0] cm_x_res_in,
    input  wire [3:0]         cm_decay_sh,
    input  wire               cm_decay_fine,
    input  wire [3:0]         cm_gamma_sh0,
    input  wire [3:0]         cm_gamma_sh1,
    input  wire [3:0]         cm_gamma_sh2,
    input  wire               cm_gamma_sub1,
    input  wire               cm_gamma_sub2,
    output wire               cm_valid_out,
    output wire signed [15:0] cm_y_core_out,
    output wire signed [15:0] cm_y_res_out,
    input  wire               opt_valid_in,
    input  wire [31:0]        opt_w_in,
    input  wire [31:0]        opt_g_in,
    input  wire [31:0]        opt_m_in,
    input  wire [31:0]        opt_v_in,
    input  wire [15:0]        opt_lr_q15,
    input  wire [15:0]        opt_wd_q15,
    output wire               opt_valid_out,
    output wire [31:0]        opt_w_out,
    output wire [31:0]        opt_m_out,
    output wire [31:0]        opt_v_out
);
    bf16_pipe2_systolic_tile4x4 u_bf16_p2_sa (
        .clk(clk), .rst_n(rst_n), .en(sa_en), .acc_clear(sa_acc_clear),
        .weight_load(sa_weight_load), .a_west_flat(sa_a_west),
        .w_north_flat(sa_w_north), .acc_flat(sa_acc_flat)
    );
    ucmc_conformal_mixer u_cm (
        .clk(clk), .rst_n(rst_n), .valid_in(cm_valid_in), .seq_reset(cm_seq_reset),
        .mode(cm_mode), .q_in(cm_q_in), .k_in(cm_k_in), .v_in(cm_v_in), .x_res_in(cm_x_res_in),
        .decay_sh(cm_decay_sh), .decay_fine(cm_decay_fine),
        .gamma_sh0(cm_gamma_sh0), .gamma_sh1(cm_gamma_sh1), .gamma_sh2(cm_gamma_sh2),
        .gamma_sub1(cm_gamma_sub1), .gamma_sub2(cm_gamma_sub2),
        .valid_out(cm_valid_out), .y_core_out(cm_y_core_out), .y_res_out(cm_y_res_out),
        .state_debug(), .denom_debug()
    );
    fp32_adamw_opt_pipe4 u_opt_fp32_p4 (
        .clk(clk), .rst_n(rst_n), .valid_in(opt_valid_in),
        .w_fp32_in(opt_w_in), .g_fp32_in(opt_g_in), .m_fp32_in(opt_m_in), .v_fp32_in(opt_v_in),
        .lr_q15(opt_lr_q15), .wd_q15(opt_wd_q15),
        .valid_out(opt_valid_out), .w_fp32_out(opt_w_out), .m_fp32_out(opt_m_out), .v_fp32_out(opt_v_out)
    );
endmodule
