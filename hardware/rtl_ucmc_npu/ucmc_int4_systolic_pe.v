// =============================================================================
// ucmc_int4_systolic_pe.v
// Hardened Iso-Bandwidth 4-Lane (dot4) Composable Multi-Slice INT4 -> INT40
// Shift-Add Systolic PE (Exact Signed/Unsigned Nibble Composition),
// Cross-Block E8M0 Partial-Sum Aligner, Theorem-Proved tau*(K) Slice Ctrl,
// and 4x4 Systolic Compute Tile (64 INT4 MACs/cycle per 4x4 tile)
//
// Exact Arithmetic Guarantees:
//   - Per-wave sign control (a_signed, w_signed): signed high nibble [-8,7]
//     + unsigned low nibbles [0,15] covers 256/256 INT8 and 4,096/4,096 INT12
//     values with ZERO missing codewords.
//   - Signed 40-bit accumulator (INT40, +/- 5.49e11) prevents overflow up to
//     K = 2,097,151 worst-case INT12xINT8 elements without intermediate flush.
//   - Tile-level ucmc_e8m0_block_accum aligns partial sums across differing
//     E8M0 block exponents using signed 10-bit exponent differences.
//   - ucmc_tau_slice_ctrl uses Q8.4 Mitchell log-mantissa refinement (m4) and
//     asserts residual_cap_flag if residual still exceeds tau*(K) at max_slices.
// =============================================================================

`timescale 1ns/1ps

module ucmc_tau_slice_ctrl (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              valid_in,
    input  wire signed [7:0] w_orig_e8m0,     // Original block E8M0 exponent
    input  wire signed [7:0] w_rem_e8m0,      // Residual block E8M0 exponent
    input  wire [3:0]        w_orig_m4,       // 4-bit Mitchell log-mantissa [0..15]
    input  wire [3:0]        w_rem_m4,        // 4-bit residual log-mantissa [0..15]
    input  wire [7:0]        tau_k_neglog_q4, // round(-16*log2(tau*(K)))
    input  wire [1:0]        cur_slices,      // Active slices (1..3)
    input  wire [1:0]        max_slices,      // Cap (1..3)
    output reg               valid_out,
    output reg               escalate_req,
    output reg               residual_cap_flag, // 1 if still > tau*(K) at max_slices
    output reg  [1:0]        next_slices,
    output reg  [1:0]        next_shift_sel
);
    // 13-bit signed Q8.4 keys: distinct 1/16-octave resolution (e.g., 95 vs 93)
    wire signed [12:0] orig_key = {w_orig_e8m0[7], w_orig_e8m0, w_orig_m4};
    wire signed [12:0] rem_key  = {w_rem_e8m0[7],  w_rem_e8m0,  w_rem_m4};
    wire signed [12:0] drop_q4  = orig_key - rem_key;
    wire signed [12:0] tau_ext  = {5'b00000, tau_k_neglog_q4};

    wire above_tau = (drop_q4 < tau_ext);
    wire need_more = above_tau && (cur_slices < max_slices);
    wire at_cap    = above_tau && (cur_slices >= max_slices);
    wire [1:0] next_s = need_more ? (cur_slices + 2'd1) : cur_slices;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out         <= 1'b0;
            escalate_req      <= 1'b0;
            residual_cap_flag <= 1'b0;
            next_slices       <= 2'd1;
            next_shift_sel    <= 2'd0;
        end else begin
            valid_out <= valid_in;
            if (valid_in) begin
                escalate_req      <= need_more;
                residual_cap_flag <= at_cap;
                next_slices       <= next_s;
                next_shift_sel    <= (next_s == 2'd1) ? 2'd0 :
                                     (next_s == 2'd2) ? 2'd1 : 2'd2;
            end
        end
    end
endmodule


module ucmc_int4_systolic_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               en,
    input  wire               acc_clear,
    input  wire               weight_load,
    input  wire               a_signed,    // 1: signed [-8,7], 0: unsigned [0,15]
    input  wire               w_signed,    // 1: signed [-8,7], 0: unsigned [0,15]
    input  wire [15:0]        a_in,        // 4 x 4-bit activation lanes
    input  wire [15:0]        w_in,        // 4 x 4-bit weight lanes
    input  wire [1:0]         slice_shift, // 0:<<0, 1:<<4, 2:<<8, 3:<<12
    output reg  [15:0]        a_out,
    output reg  [15:0]        w_out,
    output reg  signed [39:0] acc_out      // Signed INT40 accumulator (zero overflow)
);
    reg [15:0] w_reg;

    // Exact 5-bit signed extension supporting both signed [-8,7] & unsigned [0,15]
    wire signed [4:0] a0 = a_signed ? {a_in[3],  a_in[3:0]}   : {1'b0, a_in[3:0]};
    wire signed [4:0] a1 = a_signed ? {a_in[7],  a_in[7:4]}   : {1'b0, a_in[7:4]};
    wire signed [4:0] a2 = a_signed ? {a_in[11], a_in[11:8]}  : {1'b0, a_in[11:8]};
    wire signed [4:0] a3 = a_signed ? {a_in[15], a_in[15:12]} : {1'b0, a_in[15:12]};

    wire signed [4:0] w0 = w_signed ? {w_reg[3],  w_reg[3:0]}   : {1'b0, w_reg[3:0]};
    wire signed [4:0] w1 = w_signed ? {w_reg[7],  w_reg[7:4]}   : {1'b0, w_reg[7:4]};
    wire signed [4:0] w2 = w_signed ? {w_reg[11], w_reg[11:8]}  : {1'b0, w_reg[11:8]};
    wire signed [4:0] w3 = w_signed ? {w_reg[15], w_reg[15:12]} : {1'b0, w_reg[15:12]};

    // Exact 5x5 signed products in [-120, +225] (fits in signed 10-bit)
    wire signed [9:0] p0 = a0 * w0;
    wire signed [9:0] p1 = a1 * w1;
    wire signed [9:0] p2 = a2 * w2;
    wire signed [9:0] p3 = a3 * w3;

    // 2-level balanced reduction tree -> signed 12-bit dot4 in [-480, +900]
    wire signed [10:0] s01   = {p0[9], p0} + {p1[9], p1};
    wire signed [10:0] s23   = {p2[9], p2} + {p3[9], p3};
    wire signed [11:0] dot4  = {s01[10], s01} + {s23[10], s23};
    wire signed [39:0] dot40 = {{28{dot4[11]}}, dot4};

    reg signed [39:0] shifted_dot;
    always @(*) begin
        case (slice_shift)
            2'd0:    shifted_dot = dot40;
            2'd1:    shifted_dot = dot40 <<< 4;
            2'd2:    shifted_dot = dot40 <<< 8;
            default: shifted_dot = dot40 <<< 12;
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_reg   <= 16'd0;
            a_out   <= 16'd0;
            w_out   <= 16'd0;
            acc_out <= 40'sd0;
        end else begin
            if (weight_load) begin
                w_reg <= w_in;
                w_out <= w_in;
            end
            if (acc_clear) begin
                acc_out <= 40'sd0;
            end else if (en) begin
                a_out   <= a_in;
                acc_out <= acc_out + shifted_dot;
            end
        end
    end
endmodule


// Cross-Block E8M0 Partial-Sum Aligner/Accumulator (handles differing block scales)
module ucmc_e8m0_block_accum (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               valid_in,
    input  wire               clear_acc,
    input  wire signed [39:0] blk_sum_in,
    input  wire signed [8:0]  blk_exp_in,   // Shared tile E8M0 sum e_w + e_a [-252..+254]
    output reg                valid_out,
    output reg  signed [39:0] total_sum_out,
    output reg  signed [8:0]  total_exp_out,
    output reg                exp_ovf_flag  // Sticky flag asserted whenever normalized exponent saturates (>255 or <-256)
);
    wire blk_is_zero = (blk_sum_in == 40'sd0);
    wire acc_is_zero = (total_sum_out == 40'sd0);

    // Signed 10-bit exponent difference prevents wrap across [-252..+254]
    wire signed [9:0] e_new      = {blk_exp_in[8], blk_exp_in};
    wire signed [9:0] e_cur      = {total_exp_out[8], total_exp_out};
    wire              new_ge_cur = (e_new >= e_cur);
    wire signed [9:0] e_max      = new_ge_cur ? e_new : e_cur;
    wire [9:0]        diff       = new_ge_cur ? (e_new - e_cur) : (e_cur - e_new);

    // Symmetric signed right shift (truncation toward zero) for alignment:
    // NEVER use signed arithmetic `>>>`, which traps negative values at -1 for large shifts.
    wire        cur_neg            = total_sum_out[39];
    wire [39:0] cur_u              = total_sum_out;
    wire [39:0] cur_mag            = cur_neg ? (~cur_u + 40'd1) : cur_u;
    wire [39:0] cur_mag_s          = (diff >= 10'd40) ? 40'd0 : (cur_mag >> diff[5:0]);
    wire signed [39:0] cur_rsh_sym = $signed(cur_neg ? (~cur_mag_s + 40'd1) : cur_mag_s);

    wire        new_neg            = blk_sum_in[39];
    wire [39:0] new_u              = blk_sum_in;
    wire [39:0] new_mag            = new_neg ? (~new_u + 40'd1) : new_u;
    wire [39:0] new_mag_s          = (diff >= 10'd40) ? 40'd0 : (new_mag >> diff[5:0]);
    wire signed [39:0] new_rsh_sym = $signed(new_neg ? (~new_mag_s + 40'd1) : new_mag_s);

    wire signed [39:0] cur_aligned = new_ge_cur ? cur_rsh_sym : total_sum_out;
    wire signed [39:0] new_aligned = new_ge_cur ? blk_sum_in  : new_rsh_sym;
    wire signed [40:0] sum_wide    = {cur_aligned[39], cur_aligned} + {new_aligned[39], new_aligned};
    wire               sum_is_zero = (sum_wide == 41'sd0);
    wire               ovf_hi      = (sum_wide > 41'sd549755813887);
    wire               ovf_lo      = (sum_wide < -41'sd549755813888);

    // If 41-bit carry occurs, shift right by 1 symmetrically (truncation toward zero)
    // and increment E8M0 exponent by 1.
    wire               need_rsh1    = ovf_hi || ovf_lo;
    wire               sum_wide_neg = sum_wide[40];
    wire [40:0]        sum_wide_u   = sum_wide;
    wire [40:0]        sum_wide_mag = sum_wide_neg ? (~sum_wide_u + 41'd1) : sum_wide_u;
    wire [39:0]        sum_rsh1_mag = sum_wide_mag[40:1];
    wire signed [39:0] sum_rsh1_sym = $signed(sum_wide_neg ? (~sum_rsh1_mag + 40'd1) : sum_rsh1_mag);

    wire signed [39:0] sum_norm    = need_rsh1 ? sum_rsh1_sym : sum_wide[39:0];
    wire signed [9:0]  exp_norm    = need_rsh1 ? (e_max + 10'sd1) : e_max;
    wire               exp_ovf_now = (exp_norm > 10'sd255) || (exp_norm < -10'sd256);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out     <= 1'b0;
            total_sum_out <= 40'sd0;
            total_exp_out <= 9'sd0;
            exp_ovf_flag  <= 1'b0;
        end else begin
            valid_out <= valid_in;
            if (clear_acc) begin
                // Case 1: Clear / load first block; canonicalize exact zero to (0, 0)
                if (valid_in && !blk_is_zero) begin
                    total_sum_out <= blk_sum_in;
                    total_exp_out <= blk_exp_in;
                end else begin
                    total_sum_out <= 40'sd0;
                    total_exp_out <= 9'sd0;
                end
                exp_ovf_flag <= 1'b0;
            end else if (valid_in) begin
                if (blk_is_zero) begin
                    // Case 2: Exact additive-zero bypass — leave accumulator untouched
                end else if (acc_is_zero) begin
                    // Case 3: Empty accumulator load — adopt incoming block directly
                    total_sum_out <= blk_sum_in;
                    total_exp_out <= blk_exp_in;
                end else if (sum_is_zero) begin
                    // Case 4a: Cancellation-to-zero reset — canonicalize exponent to 0
                    total_sum_out <= 40'sd0;
                    total_exp_out <= 9'sd0;
                end else begin
                    // Case 4b: Aligned non-zero accumulation with symmetric normalization
                    total_sum_out <= sum_norm;
                    total_exp_out <= (exp_norm > 10'sd255)  ? 9'sd255  :
                                     (exp_norm < -10'sd256) ? -9'sd256 : exp_norm[8:0];
                    exp_ovf_flag  <= exp_ovf_flag | exp_ovf_now;
                end
            end
        end
    end
endmodule


module ucmc_int4_systolic_tile4x4 (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                en,
    input  wire                acc_clear,
    input  wire                weight_load,
    input  wire                a_signed,
    input  wire                w_signed,
    input  wire [63:0]         a_west_flat,  // 4 rows x (4 x 4b = 16b) = 64b (iso-BW w/ BF16)
    input  wire [63:0]         w_north_flat, // 4 cols x (4 x 4b = 16b) = 64b (iso-BW w/ BF16)
    input  wire [1:0]          slice_shift,
    input  wire signed [7:0]   e_w_in,
    input  wire signed [7:0]   e_a_in,
    output wire [639:0]        acc_flat,     // 16 x signed INT40
    output reg  signed [8:0]   e_tile_out    // Shared tile-level E8M0 exponent sum
);
    wire [15:0] a_wire [0:3][0:4];
    wire [15:0] w_wire [0:4][0:3];

    wire signed [8:0] exp_sum = {e_w_in[7], e_w_in} + {e_a_in[7], e_a_in};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            e_tile_out <= 9'sd0;
        end else if (acc_clear || en) begin
            e_tile_out <= exp_sum;
        end
    end

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gen_west
            assign a_wire[r][0] = a_west_flat[r*16 +: 16];
        end
        for (c = 0; c < 4; c = c + 1) begin : gen_north
            assign w_wire[0][c] = w_north_flat[c*16 +: 16];
        end

        for (r = 0; r < 4; r = r + 1) begin : gen_row
            for (c = 0; c < 4; c = c + 1) begin : gen_col
                wire signed [39:0] pe_acc;
                ucmc_int4_systolic_pe u_pe (
                    .clk        (clk),
                    .rst_n      (rst_n),
                    .en         (en),
                    .acc_clear  (acc_clear),
                    .weight_load(weight_load),
                    .a_signed   (a_signed),
                    .w_signed   (w_signed),
                    .a_in       (a_wire[r][c]),
                    .w_in       (w_wire[r][c]),
                    .slice_shift(slice_shift),
                    .a_out      (a_wire[r][c+1]),
                    .w_out      (w_wire[r+1][c]),
                    .acc_out    (pe_acc)
                );
                assign acc_flat[(r*4 + c)*40 +: 40] = pe_acc;
            end
        end
    endgenerate
endmodule
