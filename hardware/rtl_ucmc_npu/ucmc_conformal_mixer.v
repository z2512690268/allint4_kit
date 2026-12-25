// =============================================================================
// ucmc_conformal_mixer.v
// Hardened Overflow-Free Strictly Causal Geometric-Slope Conformal Mixer,
// Bilinear Gate, and 3-Tap CSD Conformal Spectral Residual Unit
// (ZERO RMSNorm, ZERO RoPE, ZERO SwiGLU/Softmax, ZERO FPUs)
//
// Formal Range & Error Guarantees:
//   - denom_reg: unsigned 32-bit Q18.14 (max 4.29e9 >> D_inf = 2^29 = 5.37e8
//     at worst-case k_h=15, c_h=0) -> PROVEN OVERFLOW-FREE FOR ALL T -> inf.
//   - state_reg: signed 36-bit Q21.14 (max 3.44e10 >> |S_inf| <= 2^30 = 1.07e9
//     for post-shift sv_term = (phi * v) >>> 14) -> OVERFLOW-FREE FOR ALL T -> inf.
//   - Stage 2 reciprocal: 16-segment 5-slope shift-only PWL linear interpolation
//     over [1, 2) -> EXHAUSTIVELY VERIFIED max relative error = 0.7800% across
//     all 16,384 Q1.14 points (0.1343% at x = 1.5).
//   - Spectral gain gamma_{N_L}: 3-tap signed CSD shift-add (exact 0.00% at
//     N_L = 32; <= 1.65% across standard depths N_L in {12, 20, 24, 32, 64, 80}).
//   - Bilinear gate (mode=01) explicitly bypasses pwl_tanh and outputs a*softsign(b).
//
// Architectural Scope Warning:
//   - This RTL implements an O(1)-state scalar EMA (`S_t = decay*S_{t-1} + tanh(q*k)*v`),
//     which is NOT functionally equivalent to the O(T^2) `tanh(Q K^T) * exp(-lambda*dt)`
//     operator in `allint4/core/ucmc_omega_v2.py` and fails Zoology MQAR (1.6%-12.5%).
//   - In 7nm synthesis (`dual_pdk_synthesis.json`), this replacement engine (2,382.5 um^2)
//     is 49.8% larger than the deleted baseline SFUs (1,590.9 um^2); net core area savings
//     come primarily from the 4.3x smaller `ucmc_e8m0_opt_unit` optimizer.
// =============================================================================

`timescale 1ns/1ps

module ucmc_conformal_mixer (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               valid_in,
    input  wire               seq_reset,     // Clear causal state at sequence start
    input  wire [1:0]         mode,          // 00: causal mixer, 01: bilinear gate, 10: residual
    input  wire signed [15:0] q_in,          // Q (mode 00) or A (mode 01) or Y (mode 10)
    input  wire signed [15:0] k_in,          // K (mode 00) or B (mode 01)
    input  wire signed [15:0] v_in,          // V (mode 00)
    input  wire signed [15:0] x_res_in,      // Residual stream x (Q1.14)
    input  wire [3:0]         decay_sh,      // Geometric decay shift k_h in [1..15]
    input  wire               decay_fine,    // Optional fine tap c_h: -2^(-(k_h+2))
    input  wire [3:0]         gamma_sh0,     // 3-tap CSD spectral gain shift 0
    input  wire [3:0]         gamma_sh1,     // 3-tap CSD shift 1 (0 = disabled)
    input  wire [3:0]         gamma_sh2,     // 3-tap CSD shift 2 (0 = disabled)
    input  wire               gamma_sub1,    // 1: subtract tap 1, 0: add tap 1
    input  wire               gamma_sub2,    // 1: subtract tap 2, 0: add tap 2
    output reg                valid_out,
    output reg  signed [15:0] y_core_out,    // Pre-residual output (Q1.14)
    output reg  signed [15:0] y_res_out,     // Post-residual x + gamma * y_core (Q1.14)
    output reg  signed [35:0] state_debug,   // Observable causal state S_t (Q21.14)
    output reg  [31:0]        denom_debug    // Observable causal normalizer D_t (Q18.14)
);
    // 4-segment shift-only PWL tanh on Q1.14 (exact exhaustive max abs err = 0.03788)
    function signed [15:0] pwl_tanh_q14;
        input signed [31:0] x;
        reg        neg;
        reg [31:0] ax;
        reg [15:0] mag;
        begin
            neg = x[31];
            ax  = neg ? (~x + 32'd1) : x;
            if (ax < 32'd8192) begin
                mag = ax[15:0];
            end else if (ax < 32'd16384) begin
                mag = 16'd8192 + ((ax - 32'd8192) >> 1);
            end else if (ax < 32'd32768) begin
                mag = 16'd12288 + ((ax - 32'd16384) >> 2);
            end else begin
                mag = 16'd16384;
            end
            pwl_tanh_q14 = neg ? -$signed(mag) : $signed(mag);
        end
    endfunction

    // 4-segment shift-only PWL softsign b/(1+|b|) on Q1.14 (max abs err < 0.021)
    function signed [15:0] pwl_softsign_q14;
        input signed [15:0] b;
        reg        neg;
        reg [15:0] ab;
        reg [15:0] d;
        reg [15:0] mag;
        begin
            neg = b[15];
            ab  = neg ? (~b + 16'd1) : b;
            if (ab < 16'd4096) begin
                mag = ab - (ab >> 3) - (ab >> 4);
            end else if (ab < 16'd8192) begin
                d   = ab - 16'd4096;
                mag = 16'd3328 + (d >> 1);
            end else if (ab < 16'd16384) begin
                d   = ab - 16'd8192;
                mag = 16'd5376 + (d >> 2) + (d >> 4) + (d >> 5);
            end else begin
                d   = ab - 16'd16384;
                mag = 16'd8192 + (d >> 2) - (d >> 4);
                if (mag > 16'd14336) mag = 16'd14336;
            end
            pwl_softsign_q14 = neg ? -$signed(mag) : $signed(mag);
        end
    endfunction

    function signed [15:0] sat_i16_from_36;
        input signed [35:0] v;
        begin
            if (v > 36'sd32767)       sat_i16_from_36 = 16'sd32767;
            else if (v < -36'sd32768) sat_i16_from_36 = -16'sd32768;
            else                      sat_i16_from_36 = v[15:0];
        end
    endfunction

    // 16-segment optimal PWL reciprocal intercept table (Q1.14) over [1, 2)
    function [14:0] recip_c_lut;
        input [3:0] seg;
        begin
            case (seg)
                4'd0:  recip_c_lut = 15'd16399;
                4'd1:  recip_c_lut = 15'd15405;
                4'd2:  recip_c_lut = 15'd14560;
                4'd3:  recip_c_lut = 15'd13812;
                4'd4:  recip_c_lut = 15'd13092;
                4'd5:  recip_c_lut = 15'd12468;
                4'd6:  recip_c_lut = 15'd11911;
                4'd7:  recip_c_lut = 15'd11413;
                4'd8:  recip_c_lut = 15'd10908;
                4'd9:  recip_c_lut = 15'd10476;
                4'd10: recip_c_lut = 15'd10088;
                4'd11: recip_c_lut = 15'd9724;
                4'd12: recip_c_lut = 15'd9377;
                4'd13: recip_c_lut = 15'd9024;
                4'd14: recip_c_lut = 15'd8725;
                default: recip_c_lut = 15'd8452;
            endcase
        end
    endfunction

    // -------------------------------------------------------------------------
    // Stage 0: Shared 16x16 Mul (q*k for mode 00 OR a*softsign(b) for mode 01)
    // -------------------------------------------------------------------------
    wire signed [15:0] soft_b     = pwl_softsign_q14(k_in);
    wire signed [15:0] mul1_b     = (mode == 2'b01) ? soft_b : k_in;
    wire signed [31:0] mul1_prod  = q_in * mul1_b;
    wire signed [31:0] mul1_q14   = mul1_prod >>> 14;
    wire signed [15:0] phi_s0_w   = pwl_tanh_q14(mul1_q14);
    wire signed [15:0] bilin_s0_w = sat_i16_from_36({{4{mul1_q14[31]}}, mul1_q14});

    reg               s0_valid;
    reg               s0_seq_reset;
    reg [1:0]         s0_mode;
    reg signed [15:0] s0_phi;
    reg signed [15:0] s0_v;
    reg signed [15:0] s0_bilin;
    reg signed [15:0] s0_skip;
    reg signed [15:0] s0_xres;
    reg [3:0]         s0_dsh;
    reg               s0_dfine;
    reg [3:0]         s0_gsh0, s0_gsh1, s0_gsh2;
    reg               s0_gsub1, s0_gsub2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_valid     <= 1'b0;
            s0_seq_reset <= 1'b0;
            s0_mode      <= 2'b00;
            s0_phi       <= 16'sd0;
            s0_v         <= 16'sd0;
            s0_bilin     <= 16'sd0;
            s0_skip      <= 16'sd0;
            s0_xres      <= 16'sd0;
            s0_dsh       <= 4'd4;
            s0_dfine     <= 1'b0;
            s0_gsh0      <= 4'd3;
            s0_gsh1      <= 4'd0;
            s0_gsh2      <= 4'd0;
            s0_gsub1     <= 1'b0;
            s0_gsub2     <= 1'b0;
        end else begin
            s0_valid     <= valid_in;
            s0_seq_reset <= seq_reset;
            if (valid_in) begin
                s0_mode  <= mode;
                s0_phi   <= phi_s0_w;
                s0_v     <= v_in;
                s0_bilin <= bilin_s0_w;
                s0_skip  <= q_in;
                s0_xres  <= x_res_in;
                s0_dsh   <= decay_sh;
                s0_dfine <= decay_fine;
                s0_gsh0  <= gamma_sh0;
                s0_gsh1  <= gamma_sh1;
                s0_gsh2  <= gamma_sh2;
                s0_gsub1 <= gamma_sub1;
                s0_gsub2 <= gamma_sub2;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 1: Overflow-Free 36-bit State S_t & 32-bit Normalizer D_t
    // -------------------------------------------------------------------------
    reg signed [35:0] state_reg; // Q21.14: max 3.44e10 >> |S_inf| <= 2^30
    reg [31:0]        denom_reg; // Q18.14: max 4.29e9  >>  D_inf  = 2^29

    // Post-product binary-point shift (>>> 14) yields Q1.14 term in [-32768, +32768]
    wire signed [31:0] sv_raw     = (s0_phi * s0_v) >>> 14;
    wire signed [35:0] sv_term    = {{4{sv_raw[31]}}, sv_raw};

    wire [3:0]         eff_dsh    = (s0_dsh == 4'd0) ? 4'd1 : s0_dsh;
    wire [4:0]         fine_sh    = {1'b0, eff_dsh} + 5'd2;
    wire signed [35:0] st_t1_raw     = state_reg >>> eff_dsh;
    // Eliminate positive sticky-state persistence (0 < S < 2^k): decay >= 1 LSB toward 0.
    // Clamp zero-crossing (e.g., S=-1, c_h=1 -> raw=+1) at 0 for strict monotonic decay.
    wire signed [35:0] st_t1         = ((state_reg > 36'sd0) && (st_t1_raw == 36'sd0)) ? 36'sd1 : st_t1_raw;
    wire signed [35:0] st_t2         = s0_dfine ? (state_reg >>> fine_sh) : 36'sd0;
    wire signed [35:0] state_dec_raw = state_reg - st_t1 - st_t2;
    wire signed [35:0] state_dec     = ((state_reg < 36'sd0) && (state_dec_raw > 36'sd0)) ? 36'sd0 :
                                       ((state_reg > 36'sd0) && (state_dec_raw < 36'sd0)) ? 36'sd0 :
                                       state_dec_raw;
    wire signed [35:0] state_next    = s0_seq_reset ? sv_term : (state_dec + sv_term);

    wire [31:0]        dn_t1      = denom_reg >> eff_dsh;
    wire [31:0]        dn_t2      = s0_dfine ? (denom_reg >> fine_sh) : 32'd0;
    wire [31:0]        denom_dec  = denom_reg - dn_t1 - dn_t2;
    wire [31:0]        denom_next = s0_seq_reset ? 32'd16384 : (denom_dec + 32'd16384);

    reg               s1_valid;
    reg [1:0]         s1_mode;
    reg signed [35:0] s1_state;
    reg [31:0]        s1_denom;
    reg signed [15:0] s1_bilin;
    reg signed [15:0] s1_skip;
    reg signed [15:0] s1_xres;
    reg [3:0]         s1_gsh0, s1_gsh1, s1_gsh2;
    reg               s1_gsub1, s1_gsub2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_reg <= 36'sd0;
            denom_reg <= 32'd0;
            s1_valid  <= 1'b0;
            s1_mode   <= 2'b00;
            s1_state  <= 36'sd0;
            s1_denom  <= 32'd16384;
            s1_bilin  <= 16'sd0;
            s1_skip   <= 16'sd0;
            s1_xres   <= 16'sd0;
            s1_gsh0   <= 4'd3;
            s1_gsh1   <= 4'd0;
            s1_gsh2   <= 4'd0;
            s1_gsub1  <= 1'b0;
            s1_gsub2  <= 1'b0;
        end else begin
            s1_valid <= s0_valid;
            if (s0_valid) begin
                s1_mode  <= s0_mode;
                s1_bilin <= s0_bilin;
                s1_skip  <= s0_skip;
                s1_xres  <= s0_xres;
                s1_gsh0  <= s0_gsh0;
                s1_gsh1  <= s0_gsh1;
                s1_gsh2  <= s0_gsh2;
                s1_gsub1 <= s0_gsub1;
                s1_gsub2 <= s0_gsub2;
                if (s0_mode == 2'b00) begin
                    state_reg <= state_next;
                    denom_reg <= denom_next;
                    s1_state  <= state_next;
                    s1_denom  <= denom_next;
                end else if (s0_seq_reset) begin
                    state_reg <= 36'sd0;
                    denom_reg <= 32'd0;
                    s1_state  <= 36'sd0;
                    s1_denom  <= 32'd16384;
                end else begin
                    s1_state  <= state_reg;
                    s1_denom  <= (denom_reg == 32'd0) ? 32'd16384 : denom_reg;
                end
            end else if (s0_seq_reset) begin
                state_reg <= 36'sd0;
                denom_reg <= 32'd0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: 18-bit LOD + 16-Segment PWL Reciprocal (0.78% max rel err) &
    //          3-Tap Signed CSD Conformal Spectral Residual
    // -------------------------------------------------------------------------
    wire [17:0] denom_int = s1_denom[31:14];
    reg  [4:0]  msb_pos;
    always @(*) begin
        if      (denom_int[17]) msb_pos = 5'd17;
        else if (denom_int[16]) msb_pos = 5'd16;
        else if (denom_int[15]) msb_pos = 5'd15;
        else if (denom_int[14]) msb_pos = 5'd14;
        else if (denom_int[13]) msb_pos = 5'd13;
        else if (denom_int[12]) msb_pos = 5'd12;
        else if (denom_int[11]) msb_pos = 5'd11;
        else if (denom_int[10]) msb_pos = 5'd10;
        else if (denom_int[9])  msb_pos = 5'd9;
        else if (denom_int[8])  msb_pos = 5'd8;
        else if (denom_int[7])  msb_pos = 5'd7;
        else if (denom_int[6])  msb_pos = 5'd6;
        else if (denom_int[5])  msb_pos = 5'd5;
        else if (denom_int[4])  msb_pos = 5'd4;
        else if (denom_int[3])  msb_pos = 5'd3;
        else if (denom_int[2])  msb_pos = 5'd2;
        else if (denom_int[1])  msb_pos = 5'd1;
        else                    msb_pos = 5'd0;
    end

    wire [31:0] denom_norm = s1_denom >> msb_pos;
    wire [13:0] frac_f     = (denom_norm > 32'd16384) ? denom_norm[13:0] : 14'd0;
    wire [3:0]  seg_idx    = frac_f[13:10];
    wire [9:0]  df         = frac_f[9:0];

    wire [14:0] c_val      = recip_c_lut(seg_idx);
    // 5 shift-only slopes matching optimal piecewise-linear fit on [1, 2):
    //   seg 0:     1.0   (df)
    //   seg 1..3:  0.75  (df - df>>2)
    //   seg 4..7:  0.50  (df>>1)
    //   seg 8..12: 0.375 ((df>>1) - (df>>3))
    //   seg 13..15:0.25  (df>>2)
    reg [9:0] slope_df;
    always @(*) begin
        if (seg_idx == 4'd0)
            slope_df = df;
        else if (seg_idx <= 4'd3)
            slope_df = df - (df >> 2);
        else if (seg_idx <= 4'd7)
            slope_df = df >> 1;
        else if (seg_idx <= 4'd12)
            slope_df = (df >> 1) - (df >> 3);
        else
            slope_df = df >> 2;
    end
    wire [14:0] recip_q14  = c_val - {5'd0, slope_df};

    // Scale normalized state (saturated to signed 17-bit before 17x15 mul -> Q1.14)
    wire signed [35:0] st_sh_full = s1_state >>> msb_pos;
    wire signed [16:0] st_sh17    = (st_sh_full > 36'sd65535)  ? 17'sd65535  :
                                    (st_sh_full < -36'sd65536) ? -17'sd65536 : st_sh_full[16:0];
    wire signed [32:0] norm_prod  = st_sh17 * $signed({1'b0, recip_q14});
    wire signed [15:0] mixer_q14  = sat_i16_from_36({{17{norm_prod[32]}}, norm_prod[32:14]});

    wire signed [15:0] core_sel   = (s1_mode == 2'b00) ? mixer_q14 :
                                    (s1_mode == 2'b01) ? s1_bilin  : s1_skip;

    // 3-tap signed CSD shift-add conformal spectral residual (ZERO multipliers!)
    wire signed [15:0] g_t0  = core_sel >>> s1_gsh0;
    wire signed [15:0] g_t1m = (s1_gsh1 == 4'd0) ? 16'sd0 : (core_sel >>> s1_gsh1);
    wire signed [15:0] g_t2m = (s1_gsh2 == 4'd0) ? 16'sd0 : (core_sel >>> s1_gsh2);
    wire signed [15:0] g_t1  = s1_gsub1 ? -g_t1m : g_t1m;
    wire signed [15:0] g_t2  = s1_gsub2 ? -g_t2m : g_t2m;

    wire signed [35:0] res_sum = {{20{s1_xres[15]}}, s1_xres}
                                 + {{20{g_t0[15]}}, g_t0}
                                 + {{20{g_t1[15]}}, g_t1}
                                 + {{20{g_t2[15]}}, g_t2};
    wire signed [15:0] res_sat = sat_i16_from_36(res_sum);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out   <= 1'b0;
            y_core_out  <= 16'sd0;
            y_res_out   <= 16'sd0;
            state_debug <= 36'sd0;
            denom_debug <= 32'd0;
        end else begin
            valid_out <= s1_valid;
            if (s1_valid) begin
                y_core_out  <= core_sel;
                y_res_out   <= res_sat;
                state_debug <= s1_state;
                denom_debug <= s1_denom;
            end
        end
    end
endmodule
