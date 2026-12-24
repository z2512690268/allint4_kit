// =============================================================================
// ucmc_h128_butterfly.v
// Multiplier-Free +/-1 Streaming 128-Point Fast Walsh-Hadamard Transform (H_128)
//
// Architecture:
//   7-stage Decoupled Radix-2 Decimation-in-Frequency Single-Path Delay Feedback
//   (R2SDF) pipeline with half-lengths D_k = {64, 32, 16, 8, 4, 2, 1}.
//   - ZERO multipliers, ZERO floating-point units, ZERO twiddle ROMs, ZERO mux trees.
//   - Strictly signed integer add/subtract butterflies on INT_W = DATA_W + 7 bits.
//   - Exact natural-order H_128 * x output (no bit-reversal required).
//   - Per-stage decoupled shift-register R2SDF (s_cnt, x_sr, d_sr, diff_cnt):
//       * Handles arbitrary mid-frame bubbles (in_valid=0 in either half) without
//         shifting sample positions or skipping output indices.
//       * Handles arbitrary inter-frame bubbles (0, 1, or N cycles) and clean
//         single-frame tail drain with exact multi-frame invariance.
//   - Optional scale_div128_en performs exact arithmetic right shift (>>> 7)
//     so H_128(H_128(x)) >>> 7 == x bit-for-bit.
//   - Throughput: 1 sample/cycle continuous streaming; latency: 134 cycles.
// =============================================================================

`timescale 1ns/1ps

module ucmc_fwht_sdf_stage #(
    parameter DATA_W    = 23,
    parameter STAGE_BIT = 6
) (
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     frame_sync,
    input  wire                     v_in,
    input  wire signed [DATA_W-1:0] x_in,
    output reg                      v_out,
    output reg  signed [DATA_W-1:0] y_out
);
    localparam DELAY = (1 << STAGE_BIT);

    generate
        if (STAGE_BIT == 0) begin : gen_d1
            reg                     s_cnt;
            reg signed [DATA_W-1:0] x_buf;
            reg signed [DATA_W-1:0] diff_buf;
            reg                     diff_v;

            always @(posedge clk) begin
                if (v_in && !s_cnt) begin
                    x_buf <= x_in;
                end
                if (v_in && s_cnt) begin
                    diff_buf <= x_buf - x_in;
                end
            end

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    s_cnt  <= 1'b0;
                    diff_v <= 1'b0;
                    v_out  <= 1'b0;
                    y_out  <= {DATA_W{1'b0}};
                end else if (frame_sync) begin
                    s_cnt  <= 1'b0;
                    diff_v <= 1'b0;
                    v_out  <= 1'b0;
                    y_out  <= {DATA_W{1'b0}};
                end else begin
                    if (v_in) s_cnt <= ~s_cnt;
                    if (v_in && s_cnt) begin
                        v_out  <= 1'b1;
                        y_out  <= x_buf + x_in;
                        diff_v <= 1'b1;
                    end else if (!s_cnt && diff_v) begin
                        v_out  <= 1'b1;
                        y_out  <= diff_buf;
                        diff_v <= 1'b0;
                    end else begin
                        v_out  <= 1'b0;
                    end
                end
            end
        end else begin : gen_dn
            reg [STAGE_BIT:0]       s_cnt;
            reg [STAGE_BIT:0]       diff_cnt;
            reg signed [DATA_W-1:0] x_sr [0:DELAY-1];
            reg signed [DATA_W-1:0] d_sr [0:DELAY-1];

            wire                    phase    = s_cnt[STAGE_BIT];
            wire                    diff_has = (diff_cnt != {(STAGE_BIT+1){1'b0}});
            wire signed [DATA_W-1:0] x_head  = x_sr[DELAY-1];
            wire signed [DATA_W-1:0] d_head  = d_sr[DELAY-1];

            // d_push (phase==1) and d_pop (phase==0) are strictly mutually exclusive:
            //   - x_sr shifts ONLY on valid input samples (v_in==1), holding exact first-half order across bubbles.
            //   - d_sr shifts in D diffs during phase==1 (v_in==1), then drains all D diffs in FIFO order during phase==0
            //     (whether next block's inputs arrive or during idle/tail drain).
            wire d_push     = v_in && phase;
            wire d_pop      = !phase && diff_has;
            wire d_shift_en = d_push || d_pop;

            integer i;
            always @(posedge clk) begin
                if (v_in) begin
                    for (i = DELAY - 1; i > 0; i = i - 1) begin
                        x_sr[i] <= x_sr[i - 1];
                    end
                    x_sr[0] <= x_in;
                end
            end

            integer j;
            always @(posedge clk) begin
                if (d_shift_en) begin
                    for (j = DELAY - 1; j > 0; j = j - 1) begin
                        d_sr[j] <= d_sr[j - 1];
                    end
                    d_sr[0] <= x_head - x_in;
                end
            end

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    s_cnt    <= {(STAGE_BIT+1){1'b0}};
                    diff_cnt <= {(STAGE_BIT+1){1'b0}};
                    v_out    <= 1'b0;
                    y_out    <= {DATA_W{1'b0}};
                end else if (frame_sync) begin
                    s_cnt    <= {(STAGE_BIT+1){1'b0}};
                    diff_cnt <= {(STAGE_BIT+1){1'b0}};
                    v_out    <= 1'b0;
                    y_out    <= {DATA_W{1'b0}};
                end else begin
                    if (v_in) s_cnt <= s_cnt + {{STAGE_BIT{1'b0}}, 1'b1};
                    if (d_push) begin
                        diff_cnt <= diff_cnt + {{STAGE_BIT{1'b0}}, 1'b1};
                        v_out    <= 1'b1;
                        y_out    <= x_head + x_in;
                    end else if (d_pop) begin
                        diff_cnt <= diff_cnt - {{STAGE_BIT{1'b0}}, 1'b1};
                        v_out    <= 1'b1;
                        y_out    <= d_head;
                    end else begin
                        v_out    <= 1'b0;
                    end
                end
            end
        end
    endgenerate
endmodule


module ucmc_h128_butterfly #(
    parameter DATA_W = 16,
    parameter OUT_W  = DATA_W + 7  // Full 23-bit signed output by default (lossless unscaled H_128 for all int16)
) (
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     in_valid,
    input  wire                     frame_sync,
    input  wire                     scale_div128_en,
    input  wire signed [DATA_W-1:0] x_in,
    output wire                     out_valid,
    output wire signed [OUT_W-1:0]  y_out,
    output wire                     out_ovf,
    output wire [6:0]               out_idx
);
    localparam INT_W = DATA_W + 7; // Signed 23-bit [22:0] for DATA_W=16 prevents overflow across all 7 +/- stages

    wire signed [INT_W-1:0] x_in_ext = {{7{x_in[DATA_W-1]}}, x_in};

    wire                    s6_v, s5_v, s4_v, s3_v, s2_v, s1_v, s0_v;
    wire signed [INT_W-1:0] s6_out;
    wire signed [INT_W-1:0] s5_out;
    wire signed [INT_W-1:0] s4_out;
    wire signed [INT_W-1:0] s3_out;
    wire signed [INT_W-1:0] s2_out;
    wire signed [INT_W-1:0] s1_out;
    wire signed [INT_W-1:0] s0_out;

    ucmc_fwht_sdf_stage #(.DATA_W(INT_W), .STAGE_BIT(6)) u_stg6 (
        .clk(clk), .rst_n(rst_n), .frame_sync(frame_sync),
        .v_in(in_valid), .x_in(x_in_ext), .v_out(s6_v), .y_out(s6_out)
    );
    ucmc_fwht_sdf_stage #(.DATA_W(INT_W), .STAGE_BIT(5)) u_stg5 (
        .clk(clk), .rst_n(rst_n), .frame_sync(frame_sync),
        .v_in(s6_v), .x_in(s6_out), .v_out(s5_v), .y_out(s5_out)
    );
    ucmc_fwht_sdf_stage #(.DATA_W(INT_W), .STAGE_BIT(4)) u_stg4 (
        .clk(clk), .rst_n(rst_n), .frame_sync(frame_sync),
        .v_in(s5_v), .x_in(s5_out), .v_out(s4_v), .y_out(s4_out)
    );
    ucmc_fwht_sdf_stage #(.DATA_W(INT_W), .STAGE_BIT(3)) u_stg3 (
        .clk(clk), .rst_n(rst_n), .frame_sync(frame_sync),
        .v_in(s4_v), .x_in(s4_out), .v_out(s3_v), .y_out(s3_out)
    );
    ucmc_fwht_sdf_stage #(.DATA_W(INT_W), .STAGE_BIT(2)) u_stg2 (
        .clk(clk), .rst_n(rst_n), .frame_sync(frame_sync),
        .v_in(s3_v), .x_in(s3_out), .v_out(s2_v), .y_out(s2_out)
    );
    ucmc_fwht_sdf_stage #(.DATA_W(INT_W), .STAGE_BIT(1)) u_stg1 (
        .clk(clk), .rst_n(rst_n), .frame_sync(frame_sync),
        .v_in(s2_v), .x_in(s2_out), .v_out(s1_v), .y_out(s1_out)
    );
    ucmc_fwht_sdf_stage #(.DATA_W(INT_W), .STAGE_BIT(0)) u_stg0 (
        .clk(clk), .rst_n(rst_n), .frame_sync(frame_sync),
        .v_in(s1_v), .x_in(s1_out), .v_out(s0_v), .y_out(s0_out)
    );

    // Output index advances mod 128 strictly on valid emitted outputs (never skips on bubbles)
    reg [6:0] out_idx_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_idx_r <= 7'd0;
        end else if (frame_sync) begin
            out_idx_r <= 7'd0;
        end else if (s0_v) begin
            out_idx_r <= out_idx_r + 7'd1;
        end
    end

    wire signed [INT_W-1:0] y_scaled = scale_div128_en ? (s0_out >>> 7) : s0_out;

    assign out_valid = s0_v;
    assign out_idx   = out_idx_r;

    generate
        if (OUT_W == INT_W) begin : gen_exact_out
            assign out_ovf = 1'b0;
            assign y_out   = y_scaled;
        end else if (OUT_W > INT_W) begin : gen_wide_out
            assign out_ovf = 1'b0;
            assign y_out   = {{(OUT_W - INT_W){y_scaled[INT_W-1]}}, y_scaled};
        end else begin : gen_narrow_sat_out
            // Caller explicitly narrowed OUT_W < DATA_W + 7: detect signed overflow and saturate cleanly
            wire [INT_W-OUT_W:0]    sign_ext_bits = y_scaled[INT_W-1 : OUT_W-1];
            wire                    ovf_now       = s0_v && !(
                                                      (sign_ext_bits == {(INT_W-OUT_W+1){1'b0}}) ||
                                                      (sign_ext_bits == {(INT_W-OUT_W+1){1'b1}})
                                                    );
            wire signed [OUT_W-1:0] y_sat         = y_scaled[INT_W-1]
                                                  ? {1'b1, {(OUT_W-1){1'b0}}}
                                                  : {1'b0, {(OUT_W-1){1'b1}}};
            assign out_ovf = ovf_now;
            assign y_out   = ovf_now ? y_sat : y_scaled[OUT_W-1:0];
        end
    endgenerate
endmodule
