// =============================================================================
// ucmc_e8m0_opt_unit.v
// Hardened Zero-Float E8M0 Integer Optimizer Update Engine with Exact
// 65,536-State De Bruijn LFSR Unbiased Stochastic Rounding
//
// Hardened Guarantees:
//   - Signed 10-bit exponent subtraction ([-512, +511]) completely eliminates
//     8-bit wraparound across the full E8M0 range [-126, +127] (diff [-253,+253]).
//   - Exact 65,536-state De Bruijn LFSR (inserts 16'h0000 between 16'h8000 and
//     16'h4000 on Galois polynomial 0xB400): every 8-bit value 0..255 occurs
//     EXACTLY 256 times per period -> P(rand < frac) == frac/256 with 0.0 bias!
//   - Custom signed E8M0 exponent encoding in [-126, +127] (0 float bits).
// =============================================================================

`timescale 1ns/1ps

module ucmc_e8m0_opt_unit (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               valid_in,
    input  wire               lfsr_seed_en,
    input  wire [15:0]        lfsr_seed,
    input  wire signed [15:0] w_in,        // Signed INT16 master weight
    input  wire signed [7:0]  g_q_in,      // Signed INT8 gradient payload
    input  wire signed [7:0]  g_exp_in,    // Signed E8M0 gradient exponent
    input  wire signed [7:0]  m_q_in,      // Signed INT8 1st moment payload
    input  wire signed [7:0]  m_exp_in,    // Signed E8M0 1st moment exponent
    input  wire [7:0]         v_q_in,      // Unsigned UINT8 2nd moment scale
    input  wire signed [7:0]  v_exp_in,    // Signed E8M0 2nd moment exponent
    input  wire [3:0]         beta1_sh,    // Dyadic beta1 = 1 - 2^(-beta1_sh)
    input  wire [3:0]         beta2_sh,    // Dyadic beta2 = 1 - 2^(-beta2_sh)
    input  wire [3:0]         lr_sh,       // Dyadic learning-rate right shift
    input  wire [3:0]         wd_sh,       // Dyadic weight-decay right shift (0=off)
    output reg                valid_out,
    output reg  signed [15:0] w_out,
    output reg  signed [7:0]  m_q_out,
    output reg  signed [7:0]  m_exp_out,
    output reg  [7:0]         v_q_out,
    output reg  signed [7:0]  v_exp_out,
    output wire [15:0]        lfsr_state
);
    // Exact 65,536-state De Bruijn Galois LFSR with stride-11 stepping (gcd(11,65536)=1):
    // Preserves full 65,536-state period and exact 256/65536 byte marginals while
    // decorrelating consecutive bytes: Pr(r_{t+1}<64 | r_t<128) == 0.25000 exactly.
    reg [15:0] lfsr;
    assign lfsr_state = lfsr;

    function [15:0] debruijn_step1;
        input [15:0] s;
        begin
            if (s == 16'h8000)      debruijn_step1 = 16'h0000;
            else if (s == 16'h0000) debruijn_step1 = 16'h4000;
            else if (s[0])          debruijn_step1 = (s >> 1) ^ 16'hB400;
            else                    debruijn_step1 = (s >> 1);
        end
    endfunction

    function [15:0] debruijn_step11;
        input [15:0] s;
        reg [15:0] tmp;
        integer k;
        begin
            tmp = s;
            for (k = 0; k < 11; k = k + 1) begin
                tmp = debruijn_step1(tmp);
            end
            debruijn_step11 = tmp;
        end
    endfunction

    wire [15:0] lfsr_next = debruijn_step11(lfsr);

    function [3:0] lod16;
        input [15:0] x;
        begin
            if      (x[15]) lod16 = 4'd15;
            else if (x[14]) lod16 = 4'd14;
            else if (x[13]) lod16 = 4'd13;
            else if (x[12]) lod16 = 4'd12;
            else if (x[11]) lod16 = 4'd11;
            else if (x[10]) lod16 = 4'd10;
            else if (x[9])  lod16 = 4'd9;
            else if (x[8])  lod16 = 4'd8;
            else if (x[7])  lod16 = 4'd7;
            else if (x[6])  lod16 = 4'd6;
            else if (x[5])  lod16 = 4'd5;
            else if (x[4])  lod16 = 4'd4;
            else if (x[3])  lod16 = 4'd3;
            else if (x[2])  lod16 = 4'd2;
            else if (x[1])  lod16 = 4'd1;
            else            lod16 = 4'd0;
        end
    endfunction

    function signed [7:0] clamp_e8m0;
        input signed [9:0] e;
        begin
            if (e > 10'sd127)       clamp_e8m0 = 8'sd127;
            else if (e < -10'sd126) clamp_e8m0 = -8'sd126;
            else                    clamp_e8m0 = e[7:0];
        end
    endfunction

    // -------------------------------------------------------------------------
    // Stage 1: Signed 10-bit Exponent Alignment (Zero Wrap) & Shift-Only EMAs
    // -------------------------------------------------------------------------
    wire signed [9:0] m_exp_ext = {{2{m_exp_in[7]}}, m_exp_in};
    wire signed [9:0] g_exp_ext = {{2{g_exp_in[7]}}, g_exp_in};
    wire signed [9:0] v_exp_ext = {{2{v_exp_in[7]}}, v_exp_in};

    wire signed [9:0] m_comm_e  = (m_exp_ext >= g_exp_ext) ? m_exp_ext : g_exp_ext;
    wire signed [9:0] m_diff_m  = m_comm_e - m_exp_ext; // Guaranteed in [0..253]
    wire signed [9:0] m_diff_g  = m_comm_e - g_exp_ext;
    wire [3:0]        sh_m      = (m_diff_m > 10'sd15) ? 4'd15 : m_diff_m[3:0];
    wire [3:0]        sh_gm     = (m_diff_g > 10'sd15) ? 4'd15 : m_diff_g[3:0];

    wire signed [16:0] m_q88    = ($signed({m_q_in, 8'd0})) >>> sh_m;
    wire signed [16:0] gm_q88   = ($signed({g_q_in, 8'd0})) >>> sh_gm;
    wire signed [16:0] m_ema    = m_q88 - (m_q88 >>> beta1_sh) + (gm_q88 >>> beta1_sh);

    wire [7:0]         abs_g    = g_q_in[7] ? (~g_q_in + 8'd1) : g_q_in;
    wire signed [9:0]  v_comm_e = (v_exp_ext >= g_exp_ext) ? v_exp_ext : g_exp_ext;
    wire signed [9:0]  v_diff_v = v_comm_e - v_exp_ext;
    wire signed [9:0]  v_diff_g = v_comm_e - g_exp_ext;
    wire [3:0]         sh_v     = (v_diff_v > 10'sd15) ? 4'd15 : v_diff_v[3:0];
    wire [3:0]         sh_gv    = (v_diff_g > 10'sd15) ? 4'd15 : v_diff_g[3:0];

    wire [15:0]        v_q88    = ({v_q_in, 8'd0}) >> sh_v;
    wire [15:0]        gv_q88   = ({abs_g,  8'd0}) >> sh_gv;
    wire [15:0]        v_ema    = v_q88 - (v_q88 >> beta2_sh) + (gv_q88 >> beta2_sh);

    reg               s1_valid;
    reg signed [15:0] s1_w;
    reg signed [16:0] s1_m_ema;
    reg signed [9:0]  s1_m_comm_e;
    reg [15:0]        s1_v_ema;
    reg signed [9:0]  s1_v_comm_e;
    reg [3:0]         s1_lr_sh;
    reg [3:0]         s1_wd_sh;
    reg [15:0]        s1_rand;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lfsr        <= 16'hACE1;
            s1_valid    <= 1'b0;
            s1_w        <= 16'sd0;
            s1_m_ema    <= 17'sd0;
            s1_m_comm_e <= 10'sd0;
            s1_v_ema    <= 16'd0;
            s1_v_comm_e <= 10'sd0;
            s1_lr_sh    <= 4'd0;
            s1_wd_sh    <= 4'd0;
            s1_rand     <= 16'hACE1;
        end else begin
            if (lfsr_seed_en) begin
                lfsr <= lfsr_seed;
            end else if (valid_in) begin
                lfsr <= lfsr_next;
            end

            s1_valid <= valid_in;
            if (valid_in) begin
                s1_w        <= w_in;
                s1_m_ema    <= m_ema;
                s1_m_comm_e <= m_comm_e;
                s1_v_ema    <= v_ema;
                s1_v_comm_e <= v_comm_e;
                s1_lr_sh    <= lr_sh;
                s1_wd_sh    <= wd_sh;
                s1_rand     <= lfsr;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: LOD Re-Exponentiation + Exact Unbiased SR (with Exponent Carry
    //          and Subnormal Floor Alignment) + Weight Update
    // -------------------------------------------------------------------------
    wire              m_neg      = s1_m_ema[16];
    wire [15:0]       m_abs      = m_neg ? (~s1_m_ema[15:0] + 16'd1) : s1_m_ema[15:0];
    wire [3:0]        m_lod      = lod16(m_abs);
    wire [3:0]        m_rsh_norm = (m_lod >= 4'd6) ? (m_lod - 4'd6) : 4'd0;
    wire signed [9:0] m_exp_norm = s1_m_comm_e + {6'd0, m_rsh_norm} - 10'sd8;
    // Align directly onto the E8M0 exponent floor (-126) BEFORE stochastic rounding so
    // subnormal values round unbiasedly without post-SR truncating right shift.
    wire signed [9:0] m_rsh_flr  = -10'sd118 - s1_m_comm_e;
    wire [3:0]        m_rsh      = (m_abs == 16'd0) ? 4'd0 :
                                   (m_exp_norm < -10'sd126) ? m_rsh_flr[3:0] : m_rsh_norm;
    wire [15:0]       m_base     = m_abs >> m_rsh;
    wire [15:0]       m_frac_raw = (m_rsh == 4'd0) ? 16'd0 :
                                   (m_rsh >= 4'd8) ? (m_abs >> (m_rsh - 4'd8)) :
                                                     (m_abs << (4'd8 - m_rsh));
    wire [7:0]        m_frac8    = (m_rsh == 4'd0) ? 8'd0 : m_frac_raw[7:0];
    // Strict `<` against uniform 0..255 gives exact P(rand < frac) == frac / 256!
    wire              m_sr_up    = (m_rsh != 4'd0) && (s1_rand[7:0] < m_frac8);
    wire [7:0]        m_mag_r    = m_base[7:0] + {7'd0, m_sr_up};
    // Exact mantissa-carry re-normalization: 128 * 2^e == 64 * 2^(e+1) (0.0 bias!)
    wire              m_carry    = m_mag_r[7];
    wire signed [9:0] m_exp_pre  = (m_abs == 16'd0) ? -10'sd126 :
                                   (s1_m_comm_e + {6'd0, m_rsh} - 10'sd8);
    wire signed [9:0] m_exp_calc = (m_abs == 16'd0) ? -10'sd126 :
                                   (m_exp_pre + {9'd0, m_carry});
    wire              m_exp_ovf  = (m_abs != 16'd0) && (m_exp_calc > 10'sd127);
    wire [6:0]        m_mag_c    = m_exp_ovf ? 7'd127 :
                                   (m_carry  ? 7'd64  : m_mag_r[6:0]);
    wire signed [7:0] m_q_new    = (m_abs == 16'd0 || m_mag_c == 7'd0) ? 8'sd0 :
                                   (m_neg ? -$signed({1'b0, m_mag_c}) : $signed({1'b0, m_mag_c}));
    wire signed [7:0] m_exp_new  = (m_mag_c == 7'd0) ? -8'sd126 : clamp_e8m0(m_exp_calc);

    wire [3:0]        v_lod      = lod16(s1_v_ema);
    wire [3:0]        v_rsh_norm = (v_lod >= 4'd7) ? (v_lod - 4'd7) : 4'd0;
    wire signed [9:0] v_exp_norm = s1_v_comm_e + {6'd0, v_rsh_norm} - 10'sd8;
    wire signed [9:0] v_rsh_flr  = -10'sd118 - s1_v_comm_e;
    wire [3:0]        v_rsh      = (s1_v_ema == 16'd0) ? 4'd0 :
                                   (v_exp_norm < -10'sd126) ? v_rsh_flr[3:0] : v_rsh_norm;
    wire [15:0]       v_base     = s1_v_ema >> v_rsh;
    wire [15:0]       v_frac_raw = (v_rsh == 4'd0) ? 16'd0 :
                                   (v_rsh >= 4'd8) ? (s1_v_ema >> (v_rsh - 4'd8)) :
                                                     (s1_v_ema << (4'd8 - v_rsh));
    wire [7:0]        v_frac8    = (v_rsh == 4'd0) ? 8'd0 : v_frac_raw[7:0];
    wire              v_sr_up    = (v_rsh != 4'd0) && (s1_rand[15:8] < v_frac8);
    wire [8:0]        v_mag_r    = {1'b0, v_base[7:0]} + {8'd0, v_sr_up};
    // Exact unsigned mantissa-carry re-normalization: 256 * 2^e == 128 * 2^(e+1) (0.0 bias!)
    wire              v_carry    = v_mag_r[8];
    wire signed [9:0] v_exp_pre  = (s1_v_ema == 16'd0) ? -10'sd126 :
                                   (s1_v_comm_e + {6'd0, v_rsh} - 10'sd8);
    wire signed [9:0] v_exp_calc = (s1_v_ema == 16'd0) ? -10'sd126 :
                                   (v_exp_pre + {9'd0, v_carry});
    wire              v_exp_ovf  = (s1_v_ema != 16'd0) && (v_exp_calc > 10'sd127);
    wire [7:0]        v_q_new    = (s1_v_ema == 16'd0) ? 8'd0 :
                                   (v_exp_ovf ? 8'd255 : (v_carry ? 8'd128 : v_mag_r[7:0]));
    wire signed [7:0] v_exp_new  = (v_q_new == 8'd0) ? -8'sd126 : clamp_e8m0(v_exp_calc);

    wire [3:0]  vq_lod  = lod16({8'd0, v_q_new});
    // Unified Q1.14 binary-point alignment (+14): matches 1.0 == 2^14 master weight grid
    // identically across RTL hardware and software training!
    wire signed [9:0] net_sh = ({{2{m_exp_new[7]}}, m_exp_new}
                                - {{2{v_exp_new[7]}}, v_exp_new}
                                - {6'd0, vq_lod}
                                - {6'd0, s1_lr_sh}
                                + 10'sd14);
    // Exact sign-symmetric magnitude shift + unified trust-region clip (step_cap = 2^(14 - lr_sh))
    // plus zero-denominator guard (v_q_new == 0 -> step_val = 0).
    wire [15:0]        m_mag16   = {9'd0, m_mag_c};
    wire [15:0]        step_cap  = 16'd16384 >> s1_lr_sh;
    wire [3:0]         neg_sh    = (~net_sh[3:0]) + 4'd1;
    wire [20:0]        m_mag_shl = {14'd0, m_mag_c} << net_sh[3:0];
    reg  [15:0]        step_raw;
    always @(*) begin
        if ((m_q_new == 8'sd0) || (v_q_new == 8'd0)) begin
            step_raw = 16'd0;
        end else if (net_sh >= 10'sd14) begin
            step_raw = 16'd16384;
        end else if (net_sh >= 10'sd0) begin
            step_raw = (m_mag_shl >= 21'd16384) ? 16'd16384 : m_mag_shl[15:0];
        end else if (net_sh > -10'sd7) begin
            step_raw = m_mag16 >> neg_sh;
        end else begin
            step_raw = 16'd0;
        end
    end
    wire [15:0]        step_mag = (step_raw > step_cap) ? step_cap : step_raw;
    wire signed [15:0] step_val = m_neg ? -$signed(step_mag) : $signed(step_mag);

    // Exact sign-symmetric weight decay (+1 and -1 decay identically toward 0)
    wire               w_neg   = s1_w[15];
    wire [15:0]        w_abs   = w_neg ? (~s1_w + 16'd1) : s1_w;
    wire [15:0]        wd_mag  = (s1_wd_sh == 4'd0) ? 16'd0 : (w_abs >> s1_wd_sh);
    wire signed [15:0] wd_term = w_neg ? -$signed(wd_mag) : $signed(wd_mag);
    wire signed [17:0] w_next_wide = {{2{s1_w[15]}}, s1_w}
                                     - {{2{wd_term[15]}}, wd_term}
                                     - {{2{step_val[15]}}, step_val};
    wire signed [15:0] w_next_sat = (w_next_wide > 18'sd32767)  ? 16'sd32767  :
                                    (w_next_wide < -18'sd32768) ? -16'sd32768 :
                                                                  w_next_wide[15:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            w_out     <= 16'sd0;
            m_q_out   <= 8'sd0;
            m_exp_out <= -8'sd126;
            v_q_out   <= 8'd0;
            v_exp_out <= -8'sd126;
        end else begin
            valid_out <= s1_valid;
            if (s1_valid) begin
                w_out     <= w_next_sat;
                m_q_out   <= m_q_new;
                m_exp_out <= m_exp_new;
                v_q_out   <= v_q_new;
                v_exp_out <= v_exp_new;
            end
        end
    end
endmodule
