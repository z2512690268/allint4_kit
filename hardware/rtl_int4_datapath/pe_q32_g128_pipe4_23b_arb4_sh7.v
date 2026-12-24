// 4-Stage Pipelined 1:4 Shared Group-128 Q32 Scale-Arbiter (Signed 23-bit d_g, Signed 7-bit Shift)
// Covers unrestricted signed INT8 group dot products (max |d_g| = 128 * 128^2 = 2^21, fits 23b signed)
// and full E5M3 exponent shift range [-12..+56] via 7-bit signed shift `sh[6:0]` ([-64..+63]).
// Exact sticky out-of-domain detection (`ood_flag`, cleared only on active-low `rst_n`) captures:
//   - `lsh_ovf`:     signed left-shift overflow (including +2^63 wrap and +2^64 zero-wrap)
//   - `rsh_inexact`: non-zero bit shifted out on negative shift
//   - `add_ovf`:     signed 64-bit Q32 accumulator overflow
module pe_q32_g128_pipe4_23b_arb4_sh7 (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               en,
    input  wire [1:0]         tile_sel,
    input  wire signed [22:0] d0, d1, d2, d3,
    input  wire [3:0]         mx0, mx1, mx2, mx3,
    input  wire [3:0]         mw0, mw1, mw2, mw3,
    input  wire signed [6:0]  sh0, sh1, sh2, sh3,
    input  wire signed [63:0] acc_in,
    output reg  signed [63:0] acc_out,
    output reg  [1:0]         tile_out,
    output reg                ood_flag
);
    // Stage 1: 4:1 input mux + 4x4 scale mantissa multiply
    reg signed [22:0] d_mux;
    reg [3:0]         mx_mux, mw_mux;
    reg signed [6:0]  sh_mux;
    always @(*) begin
        case (tile_sel)
            2'd0:    begin d_mux = d0; mx_mux = mx0; mw_mux = mw0; sh_mux = sh0; end
            2'd1:    begin d_mux = d1; mx_mux = mx1; mw_mux = mw1; sh_mux = sh1; end
            2'd2:    begin d_mux = d2; mx_mux = mx2; mw_mux = mw2; sh_mux = sh2; end
            default: begin d_mux = d3; mx_mux = mx3; mw_mux = mw3; sh_mux = sh3; end
        endcase
    end
    wire [7:0] m_prod = mx_mux * mw_mux;

    reg signed [22:0] s1_d;
    reg [7:0]         s1_m;
    reg signed [6:0]  s1_sh;
    reg [1:0]         s1_tile;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_d <= 23'sd0; s1_m <= 8'd0; s1_sh <= 7'sd0; s1_tile <= 2'd0;
        end else if (en) begin
            s1_d <= d_mux; s1_m <= m_prod; s1_sh <= sh_mux; s1_tile <= tile_sel;
        end
    end

    // Stage 2: Exact signed 23x8 multiply (fits signed 32-bit)
    wire signed [31:0] dm_prod = s1_d * $signed({1'b0, s1_m});
    reg signed [31:0]  s2_prod;
    reg signed [6:0]   s2_sh;
    reg [1:0]          s2_tile;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_prod <= 32'sd0; s2_sh <= 7'sd0; s2_tile <= 2'd0;
        end else if (en) begin
            s2_prod <= dm_prod; s2_sh <= s1_sh; s2_tile <= s1_tile;
        end
    end

    // Stage 3: Full 64-bit signed barrel shift + exact lsh_ovf / rsh_inexact OOD detection
    wire signed [63:0] prod_ext  = {{32{s2_prod[31]}}, s2_prod};
    wire               is_neg_sh = s2_sh[6];
    wire [5:0]         lsh_amt   = is_neg_sh ? 6'd0 : s2_sh[5:0];
    wire [6:0]         neg_sh    = -s2_sh;
    wire [5:0]         rsh_amt   = is_neg_sh ? (neg_sh[6] ? 6'd63 : neg_sh[5:0]) : 6'd0;
    wire signed [63:0] q_shifted = is_neg_sh ? (prod_ext >>> rsh_amt) : (prod_ext << lsh_amt);
    wire               prod_nz   = (s2_prod != 32'sd0);
    wire               rsh_inexact = is_neg_sh & prod_nz & ((neg_sh > 7'd63) | ((q_shifted << rsh_amt) != prod_ext));
    wire               lsh_ovf     = (~is_neg_sh) & prod_nz & ((q_shifted >>> lsh_amt) != prod_ext);
    wire               next_ood    = rsh_inexact | lsh_ovf;

    reg signed [63:0] s3_q;
    reg [1:0]         s3_tile;
    reg               s3_ood;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_q <= 64'sd0; s3_tile <= 2'd0; s3_ood <= 1'b0;
        end else if (en) begin
            s3_q <= q_shifted; s3_tile <= s2_tile; s3_ood <= next_ood;
        end
    end

    // Stage 4: Signed 64-bit Q32 integer accumulate + sticky signed add/shift OOD flag
    wire signed [63:0] sum_acc = acc_in + s3_q;
    wire               add_ovf = (~(acc_in[63] ^ s3_q[63])) & (sum_acc[63] ^ acc_in[63]);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out <= 64'sd0; tile_out <= 2'd0; ood_flag <= 1'b0;
        end else if (en) begin
            acc_out <= sum_acc; tile_out <= s3_tile; ood_flag <= ood_flag | s3_ood | add_ovf;
        end
    end
endmodule
