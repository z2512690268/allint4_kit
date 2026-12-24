// 16-Lane Signed Composable INT4 PE Tile with Deferred Offset Correction
// Uses pure 4x4 signed multipliers for INT8 composition via exact identity:
//   x = 16*a + (b + 8), y = 16*c + (d + 8) with a,b,c,d in [-8, +7]
//   x*y = 256*a*c + 16*(a*d + b*c) + b*d + 8*(x + y) - 64
module pe_tile_int4_defcorr (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               en,
    input  wire               acc_clear,
    input  wire [1:0]         shift_sel,   // 00: <<0, 01: <<4, 10: <<8
    input  wire               corr_en,     // apply deferred offset correction on final slice
    input  wire [15:0]        lane_mask,
    input  wire [63:0]        w_packed_in, // 16 x 4-bit signed nibbles
    input  wire [63:0]        a_packed_in, // 16 x 4-bit signed nibbles
    input  wire signed [16:0] offset_corr, // pre-summed 8*(sum_x + sum_y) - 64*active_lanes (range [-33792, +31488])
    output reg  signed [31:0] acc_out
);
    reg [63:0]        w_buf, a_buf;
    reg [15:0]        mask_r;
    reg [1:0]         sh_r;
    reg               en_r, clr_r, corr_r;
    reg signed [16:0] corr_val_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_buf <= 64'd0; a_buf <= 64'd0; mask_r <= 16'd0;
            sh_r  <= 2'd0;  en_r  <= 1'b0;  clr_r  <= 1'b0;
            corr_r <= 1'b0; corr_val_r <= 17'sd0;
        end else if (en) begin
            w_buf <= w_packed_in; a_buf <= a_packed_in; mask_r <= lane_mask;
            sh_r  <= shift_sel;   en_r  <= 1'b1;        clr_r  <= acc_clear;
            corr_r <= corr_en;    corr_val_r <= offset_corr;
        end else begin
            en_r <= 1'b0; clr_r <= acc_clear; corr_r <= 1'b0;
        end
    end

    wire signed [7:0] prod [0:15];
    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : gen_dc
            wire signed [3:0] wl = mask_r[i] ? w_buf[4 * i +: 4] : 4'sd0;
            wire signed [3:0] al = mask_r[i] ? a_buf[4 * i +: 4] : 4'sd0;
            assign prod[i] = wl * al;
        end
    endgenerate

    wire signed [11:0] dot_raw =
        (((prod[0] + prod[1]) + (prod[2] + prod[3])) + ((prod[4] + prod[5]) + (prod[6] + prod[7]))) +
        (((prod[8] + prod[9]) + (prod[10] + prod[11])) + ((prod[12] + prod[13]) + (prod[14] + prod[15])));

    wire signed [31:0] dot_ext   = {{20{dot_raw[11]}}, dot_raw};
    wire signed [31:0] dot_sh    = (sh_r == 2'd2) ? (dot_ext <<< 8) :
                                   (sh_r == 2'd1) ? (dot_ext <<< 4) : dot_ext;
    wire signed [31:0] corr_term = corr_r ? {{15{corr_val_r[16]}}, corr_val_r} : 32'sd0;
    wire signed [31:0] total_add = dot_sh + corr_term;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)     acc_out <= 32'sd0;
        else if (clr_r) acc_out <= en_r ? total_add : 32'sd0;
        else if (en_r)  acc_out <= acc_out + total_add;
    end
endmodule
