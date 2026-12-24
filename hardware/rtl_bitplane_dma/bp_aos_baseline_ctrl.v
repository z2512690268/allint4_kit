// ============================================================================
// bp_aos_baseline_ctrl.v
// Conventional Interleaved AoS DMA Memory Controller Baseline (48-bit HBM3E)
// ============================================================================
`timescale 1ns/1ps

module bp_aos_baseline_ctrl #(
    parameter ADDR_W     = 48,
    parameter BLK_W      = 16,
    parameter FIFO_DEPTH = 8,
    parameter PTR_W      = 3
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire [ADDR_W-1:0]  cfg_base_addr,
    input  wire               cfg_mode_16b,

    input  wire               req_valid,
    output wire               req_ready,
    input  wire [BLK_W-1:0]   req_blk_id,

    output reg                hbm_valid,
    input  wire               hbm_ready,
    output reg  [ADDR_W-1:0]  hbm_addr,
    output reg  [2:0]         hbm_slice_cnt,
    output reg  [4:0]         hbm_pc_id,
    output reg  [1:0]         hbm_bg_id,
    output reg  [1:0]         hbm_bank_id,

    output reg                sa_valid,
    input  wire               sa_ready,
    output reg  [BLK_W-1:0]   sa_blk_id,
    output reg  [31:0]        perf_issued_cmds
);
    reg [BLK_W-1:0] fifo [0:FIFO_DEPTH-1];
    reg [PTR_W-1:0] wr_ptr, rd_ptr;
    reg [PTR_W:0]   cnt;

    wire fifo_full  = (cnt == FIFO_DEPTH);
    wire fifo_empty = (cnt == 0);
    assign req_ready = !fifo_full;

    wire out_can_accept = (!hbm_valid || hbm_ready) && (!sa_valid || sa_ready);
    wire do_push = req_valid && req_ready;
    wire do_pop  = !fifo_empty && out_can_accept;

    wire [BLK_W-1:0] head_blk = fifo[rd_ptr];
    wire [ADDR_W-1:0] phys_addr = cfg_mode_16b
        ? {cfg_base_addr[ADDR_W-1:24], head_blk, 8'd0}
        : {cfg_base_addr[ADDR_W-1:23], head_blk, 7'd0};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr           <= 0;
            rd_ptr           <= 0;
            cnt              <= 0;
            hbm_valid        <= 1'b0;
            hbm_addr         <= {ADDR_W{1'b0}};
            hbm_slice_cnt    <= 3'd0;
            hbm_pc_id        <= 5'd0;
            hbm_bg_id        <= 2'd0;
            hbm_bank_id      <= 2'd0;
            sa_valid         <= 1'b0;
            sa_blk_id        <= {BLK_W{1'b0}};
            perf_issued_cmds <= 32'd0;
        end else begin
            if (do_push) begin
                fifo[wr_ptr] <= req_blk_id;
                wr_ptr       <= wr_ptr + 1'b1;
            end
            cnt <= cnt + {{PTR_W{1'b0}}, do_push} - {{PTR_W{1'b0}}, do_pop};

            if (hbm_valid && hbm_ready) hbm_valid <= 1'b0;
            if (sa_valid  && sa_ready)  sa_valid  <= 1'b0;

            if (do_pop) begin
                rd_ptr           <= rd_ptr + 1'b1;
                hbm_valid        <= 1'b1;
                hbm_addr         <= phys_addr;
                hbm_slice_cnt    <= cfg_mode_16b ? 3'd4 : 3'd2;
                hbm_bg_id        <= phys_addr[7:6];
                hbm_pc_id        <= phys_addr[12:8];
                hbm_bank_id      <= phys_addr[14:13];
                sa_valid         <= 1'b1;
                sa_blk_id        <= head_blk;
                perf_issued_cmds <= perf_issued_cmds + 32'd1;
            end
        end
    end
endmodule
