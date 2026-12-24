// Synthesizable 16-Lane Composable INT4 Processing Element (PE) Tile
// Supports native INT4xINT4 (1 cycle/16 lanes) and bit-exact multi-slice INT8/INT12
// composition via programmable sign-extension (`w_signed`, `a_signed`) and `slice_shift`.
module pe_tile_int4_comp_i8 (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               en,
    input  wire               acc_clear,
    input  wire               w_signed,
    input  wire               a_signed,
    input  wire [1:0]         slice_shift,  // 00: <<0, 01: <<4, 10: <<8
    input  wire [15:0]        lane_mask,
    input  wire [63:0]        w_packed_in,  // 16 x 4-bit nibbles
    input  wire [63:0]        a_packed_in,  // 16 x 4-bit nibbles
    output reg  signed [31:0] acc_out
);
    reg [63:0] w_buf, a_buf;
    reg [15:0] mask_r;
    reg        en_r, clr_r, ws_r, as_r;
    reg [1:0]  sh_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_buf  <= 64'd0; a_buf <= 64'd0; mask_r <= 16'd0;
            en_r   <= 1'b0;  clr_r <= 1'b0;  ws_r   <= 1'b1;
            as_r   <= 1'b1;  sh_r  <= 2'd0;
        end else begin
            w_buf  <= w_packed_in; a_buf <= a_packed_in; mask_r <= lane_mask;
            en_r   <= en;          clr_r <= acc_clear;   ws_r   <= w_signed;
            as_r   <= a_signed;    sh_r  <= slice_shift;
        end
    end

    wire signed [9:0] prod [0:15];
    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : gen_cmac
            wire [3:0] wn = mask_r[i] ? w_buf[(i + 1) * 4 - 1 : i * 4] : 4'd0;
            wire [3:0] an = mask_r[i] ? a_buf[(i + 1) * 4 - 1 : i * 4] : 4'd0;
            wire signed [4:0] w_ext = { (ws_r ? wn[3] : 1'b0), wn };
            wire signed [4:0] a_ext = { (as_r ? an[3] : 1'b0), an };
            assign prod[i] = w_ext * a_ext;
        end
    endgenerate

    wire signed [10:0] s0 [0:7];
    wire signed [11:0] s1 [0:3];
    wire signed [12:0] s2 [0:1];
    wire signed [13:0] s3;
    generate
        for (i = 0; i < 8; i = i + 1) begin : gen_s0
            assign s0[i] = prod[2 * i] + prod[2 * i + 1];
        end
        for (i = 0; i < 4; i = i + 1) begin : gen_s1
            assign s1[i] = s0[2 * i] + s0[2 * i + 1];
        end
        for (i = 0; i < 2; i = i + 1) begin : gen_s2
            assign s2[i] = s1[2 * i] + s1[2 * i + 1];
        end
    endgenerate
    assign s3 = s2[0] + s2[1];

    reg signed [31:0] shifted_dot;
    always @(*) begin
        case (sh_r)
            2'd0:    shifted_dot = {{18{s3[13]}}, s3};
            2'd1:    shifted_dot = {{14{s3[13]}}, s3, 4'd0};
            default: shifted_dot = {{10{s3[13]}}, s3, 8'd0};
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)    acc_out <= 32'sd0;
        else if (en_r) acc_out <= clr_r ? shifted_dot : (acc_out + shifted_dot);
    end
endmodule
