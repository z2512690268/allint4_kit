// ============================================================================
// bp_wave_bucket_sched.v
// Hardware 3-Bucket Wave Scheduler for Homogeneous INT4 Systolic Arrays
//
// Each FIFO entry represents one assembled W-lane wave descriptor (e.g., W=16
// blocks). Matches the hole-free Two's-Complement Radix-16 prefix codec:
//   - Plane 0 (B0): signed 4-bit [-8, +7]   -> sa_w_signed = 1, slice_shift = 0
//   - Plane 1 (B1): unsigned 4-bit [0, 15]  -> sa_w_signed = 0, slice_shift = 4
//   - Plane 2 (B2): unsigned 4-bit [0, 15]  -> sa_w_signed = 0, slice_shift = 8
//   - Scalar midpoint offset 0.5 * 16^{-(t-1)} applied once per Group-128 block.
//
// Tracks exact mode transitions (`perf_mode_switches`) and end-to-end RCU
// quiescence (`all_buckets_empty`).
// ============================================================================
`timescale 1ns/1ps

module bp_wave_bucket_sched #(
    parameter BLK_W      = 16,
    parameter FIFO_DEPTH = 8,
    parameter PTR_W      = 3
) (
    input  wire              clk,
    input  wire              rst_n,

    input  wire              in_valid,
    output wire              in_ready,
    input  wire [BLK_W-1:0]  in_blk_id,
    input  wire [1:0]        in_tier,
    input  wire [1:0]        in_plane_mode, // 00=paired, 01=P0-only, 10=P1-only, 11=P2-only
    input  wire [7:0]        in_exp_e5m3,
    input  wire [7:0]        in_epoch_id,
    input  wire              flush_waves,

    output reg               sa_valid,
    input  wire              sa_ready,
    output reg  [BLK_W-1:0]  sa_blk_id,
    output reg  [1:0]        sa_plane_id,
    output reg  [3:0]        sa_slice_shift,
    output reg               sa_w_signed,      // 1 for P0 (signed [-8,7]); 0 for P1/P2 (unsigned [0,15])
    output reg  [1:0]        sa_midpoint_tier, // Active tier for scalar midpoint bias 0.5*16^{-(t-1)}
    output reg  [7:0]        sa_exp_e5m3,
    output reg  [7:0]        sa_epoch_id,

    output wire              all_buckets_empty,
    output reg               almost_full,
    output reg  [31:0]       perf_waves_p0,
    output reg  [31:0]       perf_waves_p1,
    output reg  [31:0]       perf_waves_p2,
    output reg  [31:0]       perf_mode_switches
);
    localparam DESC_W = BLK_W + 18; // {blk_id, in_tier[1:0], exp_e5m3, epoch_id}

    reg [DESC_W-1:0] b0_mem [0:FIFO_DEPTH-1];
    reg [DESC_W-1:0] b1_mem [0:FIFO_DEPTH-1];
    reg [DESC_W-1:0] b2_mem [0:FIFO_DEPTH-1];

    reg [PTR_W-1:0] b0_wr, b0_rd, b1_wr, b1_rd, b2_wr, b2_rd;
    reg [PTR_W:0]   b0_cnt, b1_cnt, b2_cnt;

    wire b0_full = (b0_cnt == FIFO_DEPTH);
    wire b1_full = (b1_cnt == FIFO_DEPTH);
    wire b2_full = (b2_cnt == FIFO_DEPTH);

    wire need_b0 = (in_tier >= 2'd1) && ((in_plane_mode == 2'b00) || (in_plane_mode == 2'b01));
    wire need_b1 = (in_tier >= 2'd2) && ((in_plane_mode == 2'b00) || (in_plane_mode == 2'b10));
    wire need_b2 = (in_tier == 2'd3) && ((in_plane_mode == 2'b00) || (in_plane_mode == 2'b11));

    assign in_ready = (!need_b0 || !b0_full) && (!need_b1 || !b1_full) && (!need_b2 || !b2_full);
    assign all_buckets_empty = (b0_cnt == 0) && (b1_cnt == 0) && (b2_cnt == 0) && (!sa_valid);

    reg [1:0] active_plane;
    reg       has_dispatched;
    wire b0_has = (b0_cnt != 0);
    wire b1_has = (b1_cnt != 0);
    wire b2_has = (b2_cnt != 0);

    wire b0_ready_wave = (b0_cnt >= 4) || (flush_waves && b0_has);
    wire b1_ready_wave = (b1_cnt >= 4) || (flush_waves && b1_has);
    wire b2_ready_wave = (b2_cnt >= 4) || (flush_waves && b2_has);

    reg       sel_valid;
    reg [1:0] sel_plane;
    always @(*) begin
        sel_valid = 1'b0;
        sel_plane = active_plane;
        if (active_plane == 2'd0 && b0_has) begin
            sel_valid = 1'b1; sel_plane = 2'd0;
        end else if (active_plane == 2'd1 && b1_has) begin
            sel_valid = 1'b1; sel_plane = 2'd1;
        end else if (active_plane == 2'd2 && b2_has) begin
            sel_valid = 1'b1; sel_plane = 2'd2;
        end else if (b0_ready_wave) begin
            sel_valid = 1'b1; sel_plane = 2'd0;
        end else if (b1_ready_wave) begin
            sel_valid = 1'b1; sel_plane = 2'd1;
        end else if (b2_ready_wave) begin
            sel_valid = 1'b1; sel_plane = 2'd2;
        end else if (b0_has) begin
            sel_valid = 1'b1; sel_plane = 2'd0;
        end else if (b1_has) begin
            sel_valid = 1'b1; sel_plane = 2'd1;
        end else if (b2_has) begin
            sel_valid = 1'b1; sel_plane = 2'd2;
        end
    end

    wire do_push_0 = in_valid && in_ready && need_b0;
    wire do_push_1 = in_valid && in_ready && need_b1;
    wire do_push_2 = in_valid && in_ready && need_b2;

    wire out_can_pop = (!sa_valid) || sa_ready;
    wire do_pop_0    = out_can_pop && sel_valid && (sel_plane == 2'd0);
    wire do_pop_1    = out_can_pop && sel_valid && (sel_plane == 2'd1);
    wire do_pop_2    = out_can_pop && sel_valid && (sel_plane == 2'd2);

    wire [DESC_W-1:0] in_desc = {in_blk_id, in_tier, in_exp_e5m3, in_epoch_id};
    reg  [DESC_W-1:0] pop_desc;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            b0_wr <= 0; b0_rd <= 0; b0_cnt <= 0;
            almost_full <= 1'b0;
            b1_wr <= 0; b1_rd <= 0; b1_cnt <= 0;
            b2_wr <= 0; b2_rd <= 0; b2_cnt <= 0;
            active_plane       <= 2'd0;
            has_dispatched     <= 1'b0;
            sa_valid           <= 1'b0;
            sa_blk_id          <= {BLK_W{1'b0}};
            sa_plane_id        <= 2'd0;
            sa_slice_shift     <= 4'd0;
            sa_w_signed        <= 1'b1;
            sa_midpoint_tier   <= 2'd1;
            sa_exp_e5m3        <= 8'd0;
            sa_epoch_id        <= 8'd0;
            perf_waves_p0      <= 32'd0;
            perf_waves_p1      <= 32'd0;
            perf_waves_p2      <= 32'd0;
            perf_mode_switches <= 32'd0;
        end else begin
            if (do_push_0) begin b0_mem[b0_wr] <= in_desc; b0_wr <= b0_wr + 1'b1; end
            if (do_push_1) begin b1_mem[b1_wr] <= in_desc; b1_wr <= b1_wr + 1'b1; end
            if (do_push_2) begin b2_mem[b2_wr] <= in_desc; b2_wr <= b2_wr + 1'b1; end

            b0_cnt <= b0_cnt + {{PTR_W{1'b0}}, do_push_0} - {{PTR_W{1'b0}}, do_pop_0};
            b1_cnt <= b1_cnt + {{PTR_W{1'b0}}, do_push_1} - {{PTR_W{1'b0}}, do_pop_1};
            b2_cnt <= b2_cnt + {{PTR_W{1'b0}}, do_push_2} - {{PTR_W{1'b0}}, do_pop_2};
            // Registered skid watermark (breaks cross-module host_ready timing path while leaving >=4 skid slots)
            almost_full <= (b0_cnt >= (FIFO_DEPTH - 5)) || (b1_cnt >= (FIFO_DEPTH - 5)) || (b2_cnt >= (FIFO_DEPTH - 5));

            if (out_can_pop) begin
                if (sel_valid) begin
                    if (has_dispatched && (sel_plane != active_plane)) begin
                        perf_mode_switches <= perf_mode_switches + 32'd1;
                    end
                    has_dispatched <= 1'b1;
                    active_plane   <= sel_plane;
                    sa_valid       <= 1'b1;
                    sa_plane_id    <= sel_plane;
                    // Hole-free Two's-Complement Radix-16: P0 signed [-8,7], P1/P2 unsigned [0,15]
                    sa_w_signed    <= (sel_plane == 2'd0) ? 1'b1 : 1'b0;
                    case (sel_plane)
                        2'd0: begin
                            pop_desc       = b0_mem[b0_rd];
                            b0_rd          <= b0_rd + 1'b1;
                            sa_slice_shift <= 4'd0;
                            perf_waves_p0  <= perf_waves_p0 + 32'd1;
                        end
                        2'd1: begin
                            pop_desc       = b1_mem[b1_rd];
                            b1_rd          <= b1_rd + 1'b1;
                            sa_slice_shift <= 4'd4;
                            perf_waves_p1  <= perf_waves_p1 + 32'd1;
                        end
                        default: begin
                            pop_desc       = b2_mem[b2_rd];
                            b2_rd          <= b2_rd + 1'b1;
                            sa_slice_shift <= 4'd8;
                            perf_waves_p2  <= perf_waves_p2 + 32'd1;
                        end
                    endcase
                    sa_blk_id        <= pop_desc[DESC_W-1:18];
                    sa_midpoint_tier <= pop_desc[17:16];
                    sa_exp_e5m3      <= pop_desc[15:8];
                    sa_epoch_id      <= pop_desc[7:0];
                end else begin
                    sa_valid <= 1'b0;
                end
            end
        end
    end
endmodule
