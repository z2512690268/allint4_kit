// ============================================================================
// bp_soa_dir_ctrl.v
// 64-Block L0 Register-File SoA Block Directory Controller
// with End-to-End RCU Quiescence Fence & Free-Slot Slab Allocator
// ============================================================================
`timescale 1ns/1ps

module bp_soa_dir_ctrl #(
    parameter NUM_BLOCKS   = 64,
    parameter BLK_W        = 6,
    parameter NUM_SLABS    = 32,
    parameter PTR_W        = 5,
    parameter MAX_INFLIGHT = 48
) (
    input  wire                clk,
    input  wire                rst_n,

    input  wire                cmd_valid,
    output wire                cmd_ready,
    input  wire [2:0]          cmd_op,
    input  wire [BLK_W-1:0]    cmd_blk_id,
    input  wire [7:0]          cmd_exp_in,
    input  wire [1:0]          cmd_target_tier,

    // End-to-end RCU quiescence & credit-conservation inputs (scheduler + coalescer + HBM queue)
    input  wire                coal_empty,
    input  wire                hbm_pending_zero,
    input  wire                wave_inflight_zero,
    input  wire [1:0]          tx_dispatch_cnt,
    input  wire                tx_commit_dec,

    output reg                 rsp_valid,
    output reg                 rsp_is_lookup,
    output reg  [BLK_W-1:0]    rsp_blk_id,
    output reg  [7:0]          rsp_exp,
    output reg  [1:0]          rsp_tier,
    output reg  [PTR_W-1:0]    rsp_ptr_p1,
    output reg  [PTR_W-1:0]    rsp_ptr_p2,
    output reg                 rsp_alloc_ok,
    output reg                 rsp_reclaim_done,
    output wire                rcu_fence_active,
    output wire                credit_stalled,
    output reg  [9:0]          inflight_tx_cnt,
    output reg  [7:0]          epoch_id,
    output wire [PTR_W:0]      free_p1_count,
    output wire [PTR_W:0]      free_p2_count
);
    localparam [9:0] CREDIT_LIMIT = MAX_INFLIGHT - 3;

    reg [7:0]        exp_arr  [0:NUM_BLOCKS-1];
    reg [1:0]        tier_arr [0:NUM_BLOCKS-1];
    reg [PTR_W-1:0]  ptr1_arr [0:NUM_BLOCKS-1];
    reg [PTR_W-1:0]  ptr2_arr [0:NUM_BLOCKS-1];

    reg [NUM_SLABS-1:0] free_bmp_p1;
    reg [NUM_SLABS-1:0] free_bmp_p2;
    reg [NUM_SLABS-1:0] pending_free_p1;
    reg [NUM_SLABS-1:0] pending_free_p2;
    reg                 rcu_reclaim_armed;
    reg                 end_to_end_quiescent_r;

    // Exact 10-bit slice credit conservation (+0..3 on lookup dispatch, -1 on SA retire)
    wire [9:0] eff_inflight_tx = inflight_tx_cnt + {8'd0, tx_dispatch_cnt};
    wire       credit_high     = (eff_inflight_tx > CREDIT_LIMIT);
    wire       is_lookup_cmd   = (cmd_op == 3'b001) || (cmd_op == 3'b111);
    wire       credit_stall    = is_lookup_cmd && credit_high;
    assign credit_stalled      = credit_high;
    assign rcu_fence_active    = rcu_reclaim_armed;
    assign cmd_ready           = !rcu_reclaim_armed && !credit_stall;

    wire [9:0] cnt_plus = inflight_tx_cnt + {8'd0, tx_dispatch_cnt};
    wire [9:0] cnt_next = (tx_commit_dec && (cnt_plus > 10'd0)) ? (cnt_plus - 10'd1) : cnt_plus;

    wire live_quiescent = (inflight_tx_cnt == 10'd0)
                       && (tx_dispatch_cnt == 2'd0)
                       && !(rsp_valid && rsp_is_lookup)
                       && coal_empty
                       && hbm_pending_zero
                       && wave_inflight_zero;

    reg [PTR_W-1:0] first_free_p1, first_free_p2;
    reg             has_free_p1, has_free_p2;

    integer k;
    always @(*) begin
        has_free_p1 = 1'b0; first_free_p1 = {PTR_W{1'b0}};
        has_free_p2 = 1'b0; first_free_p2 = {PTR_W{1'b0}};
        for (k = NUM_SLABS - 1; k >= 0; k = k - 1) begin
            if (free_bmp_p1[k]) begin has_free_p1 = 1'b1; first_free_p1 = k[PTR_W-1:0]; end
            if (free_bmp_p2[k]) begin has_free_p2 = 1'b1; first_free_p2 = k[PTR_W-1:0]; end
        end
    end

    reg [PTR_W:0] cnt_p1, cnt_p2;
    always @(*) begin
        cnt_p1 = {(PTR_W+1){1'b0}};
        cnt_p2 = {(PTR_W+1){1'b0}};
        for (k = 0; k < NUM_SLABS; k = k + 1) begin
            cnt_p1 = cnt_p1 + {{PTR_W{1'b0}}, free_bmp_p1[k]};
            cnt_p2 = cnt_p2 + {{PTR_W{1'b0}}, free_bmp_p2[k]};
        end
    end
    assign free_p1_count = cnt_p1;
    assign free_p2_count = cnt_p2;

    integer i;
    reg [1:0]       cur_t;
    reg [1:0]       s111_t;
    reg [PTR_W-1:0] alloc_p1_idx, alloc_p2_idx;
    reg             need_p1, need_p2, can_alloc;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (i = 0; i < NUM_BLOCKS; i = i + 1) begin
                exp_arr[i]  <= 8'd0;
                tier_arr[i] <= 2'd1;
                ptr1_arr[i] <= {PTR_W{1'b0}};
                ptr2_arr[i] <= {PTR_W{1'b0}};
            end
            free_bmp_p1            <= {NUM_SLABS{1'b1}};
            free_bmp_p2            <= {NUM_SLABS{1'b1}};
            pending_free_p1        <= {NUM_SLABS{1'b0}};
            pending_free_p2        <= {NUM_SLABS{1'b0}};
            rcu_reclaim_armed      <= 1'b0;
            end_to_end_quiescent_r <= 1'b0;
            inflight_tx_cnt        <= 10'd0;
            epoch_id               <= 8'd0;
            rsp_valid              <= 1'b0;
            rsp_is_lookup          <= 1'b0;
            rsp_blk_id             <= {BLK_W{1'b0}};
            rsp_exp                <= 8'd0;
            rsp_tier               <= 2'd0;
            rsp_ptr_p1             <= {PTR_W{1'b0}};
            rsp_ptr_p2             <= {PTR_W{1'b0}};
            rsp_alloc_ok           <= 1'b0;
            rsp_reclaim_done       <= 1'b0;
        end else begin
            rsp_valid              <= 1'b0;
            rsp_is_lookup          <= 1'b0;
            rsp_alloc_ok           <= 1'b0;
            rsp_reclaim_done       <= 1'b0;
            end_to_end_quiescent_r <= live_quiescent;
            inflight_tx_cnt        <= cnt_next;

            // Release pending slabs ONLY after both registered and live end-to-end quiescence
            if (rcu_reclaim_armed && end_to_end_quiescent_r && live_quiescent) begin
                free_bmp_p1       <= free_bmp_p1 | pending_free_p1;
                free_bmp_p2       <= free_bmp_p2 | pending_free_p2;
                pending_free_p1   <= {NUM_SLABS{1'b0}};
                pending_free_p2   <= {NUM_SLABS{1'b0}};
                rcu_reclaim_armed <= 1'b0;
                rsp_reclaim_done  <= 1'b1;
            end

            if (cmd_valid && cmd_ready) begin
                cur_t = tier_arr[cmd_blk_id];
                case (cmd_op)
                    3'b001: begin // LOOKUP: genuine data lookup response
                        rsp_valid     <= 1'b1;
                        rsp_is_lookup <= 1'b1;
                        rsp_blk_id    <= cmd_blk_id;
                        rsp_exp       <= exp_arr[cmd_blk_id];
                        rsp_tier      <= cur_t;
                        rsp_ptr_p1    <= ptr1_arr[cmd_blk_id];
                        rsp_ptr_p2    <= ptr2_arr[cmd_blk_id];
                    end
                    3'b010: begin // INIT_EXP: cold metadata load (NOT a data fetch)
                        exp_arr[cmd_blk_id]  <= cmd_exp_in;
                        tier_arr[cmd_blk_id] <= (cmd_target_tier == 2'd0) ? 2'd0 : 2'd1;
                        rsp_valid            <= 1'b1;
                        rsp_is_lookup        <= 1'b0;
                        rsp_blk_id           <= cmd_blk_id;
                        rsp_exp              <= cmd_exp_in;
                        rsp_tier             <= (cmd_target_tier == 2'd0) ? 2'd0 : 2'd1;
                        rsp_ptr_p1           <= {PTR_W{1'b0}};
                        rsp_ptr_p2           <= {PTR_W{1'b0}};
                    end
                    3'b011: begin // ESC_ALLOC: slab allocation control command (NOT a data fetch)
                        need_p1      = (cmd_target_tier >= 2'd2) && (cur_t < 2'd2);
                        need_p2      = (cmd_target_tier == 2'd3) && (cur_t < 2'd3);
                        can_alloc    = (cmd_target_tier >= 2'd1)
                                    && (!need_p1 || has_free_p1)
                                    && (!need_p2 || has_free_p2)
                                    && !rcu_reclaim_armed;
                        alloc_p1_idx = need_p1 ? first_free_p1 : ptr1_arr[cmd_blk_id];
                        alloc_p2_idx = need_p2 ? first_free_p2 : ptr2_arr[cmd_blk_id];

                        rsp_valid     <= 1'b1;
                        rsp_is_lookup <= 1'b0;
                        rsp_blk_id    <= cmd_blk_id;
                        rsp_exp       <= exp_arr[cmd_blk_id];
                        rsp_alloc_ok  <= can_alloc;
                        if (can_alloc) begin
                            if (need_p1) begin
                                ptr1_arr[cmd_blk_id]      <= alloc_p1_idx;
                                free_bmp_p1[alloc_p1_idx] <= 1'b0;
                            end
                            if (need_p2) begin
                                ptr2_arr[cmd_blk_id]      <= alloc_p2_idx;
                                free_bmp_p2[alloc_p2_idx] <= 1'b0;
                            end
                            tier_arr[cmd_blk_id] <= cmd_target_tier;
                            rsp_tier             <= cmd_target_tier;
                            rsp_ptr_p1           <= alloc_p1_idx;
                            rsp_ptr_p2           <= alloc_p2_idx;
                        end else begin
                            rsp_tier   <= 2'd0;
                            rsp_ptr_p1 <= {PTR_W{1'b0}};
                            rsp_ptr_p2 <= {PTR_W{1'b0}};
                        end
                    end
                    3'b100: begin // DOWNGRADE: control command (NOT a data fetch)
                        if (cur_t == 2'd3 && cmd_target_tier <= 2'd2) begin
                            pending_free_p2[ptr2_arr[cmd_blk_id]] <= 1'b1;
                            rcu_reclaim_armed <= 1'b1;
                        end
                        if (cur_t >= 2'd2 && cmd_target_tier <= 2'd1) begin
                            pending_free_p1[ptr1_arr[cmd_blk_id]] <= 1'b1;
                            rcu_reclaim_armed <= 1'b1;
                        end
                        tier_arr[cmd_blk_id] <= cmd_target_tier;
                        epoch_id             <= epoch_id + 8'd1;
                        rsp_valid            <= 1'b1;
                        rsp_is_lookup        <= 1'b0;
                        rsp_blk_id           <= cmd_blk_id;
                        rsp_exp              <= exp_arr[cmd_blk_id];
                        rsp_tier             <= cmd_target_tier;
                        rsp_ptr_p1           <= {PTR_W{1'b0}};
                        rsp_ptr_p2           <= {PTR_W{1'b0}};
                    end
                    3'b101: begin // BULK_P2 RECLAIM: arm RCU fence, ZERO data response
                        for (i = 0; i < NUM_BLOCKS; i = i + 1) begin
                            if (tier_arr[i] == 2'd3) tier_arr[i] <= 2'd2;
                        end
                        pending_free_p2   <= pending_free_p2 | (~free_bmp_p2);
                        rcu_reclaim_armed <= 1'b1;
                        epoch_id          <= epoch_id + 8'd1;
                        rsp_valid         <= 1'b0;
                        rsp_is_lookup     <= 1'b0;
                        rsp_tier          <= 2'd0;
                        rsp_ptr_p1        <= {PTR_W{1'b0}};
                        rsp_ptr_p2        <= {PTR_W{1'b0}};
                    end
                    3'b110: begin // BULK_P1P2 RECLAIM: arm RCU fence, ZERO data response
                        for (i = 0; i < NUM_BLOCKS; i = i + 1) begin
                            if (tier_arr[i] >= 2'd2) tier_arr[i] <= 2'd1;
                        end
                        pending_free_p1   <= pending_free_p1 | (~free_bmp_p1);
                        pending_free_p2   <= pending_free_p2 | (~free_bmp_p2);
                        rcu_reclaim_armed <= 1'b1;
                        epoch_id          <= epoch_id + 8'd1;
                        rsp_valid         <= 1'b0;
                        rsp_is_lookup     <= 1'b0;
                        rsp_tier          <= 2'd0;
                        rsp_ptr_p1        <= {PTR_W{1'b0}};
                        rsp_ptr_p2        <= {PTR_W{1'b0}};
                    end
                    3'b111: begin // INIT_STREAM_BYPASS: write-through init + lookup bypass
                        need_p1 = (cmd_target_tier >= 2'd2) && (cur_t < 2'd2);
                        need_p2 = (cmd_target_tier == 2'd3) && (cur_t < 2'd3);
                        if (cmd_target_tier == 2'd3) begin
                            if ((!need_p1 || has_free_p1) && (!need_p2 || has_free_p2)) s111_t = 2'd3;
                            else if (!need_p1 || has_free_p1)                           s111_t = 2'd2;
                            else                                                        s111_t = 2'd1;
                        end else if (cmd_target_tier == 2'd2) begin
                            s111_t = (!need_p1 || has_free_p1) ? 2'd2 : 2'd1;
                        end else begin
                            s111_t = cmd_target_tier;
                        end
                        alloc_p1_idx = ((s111_t >= 2'd2) && (cur_t < 2'd2)) ? first_free_p1 : ptr1_arr[cmd_blk_id];
                        alloc_p2_idx = ((s111_t == 2'd3) && (cur_t < 2'd3)) ? first_free_p2 : ptr2_arr[cmd_blk_id];

                        exp_arr[cmd_blk_id]  <= cmd_exp_in;
                        tier_arr[cmd_blk_id] <= s111_t;
                        if ((s111_t >= 2'd2) && (cur_t < 2'd2)) begin
                            ptr1_arr[cmd_blk_id]      <= alloc_p1_idx;
                            free_bmp_p1[alloc_p1_idx] <= 1'b0;
                        end
                        if ((s111_t == 2'd3) && (cur_t < 2'd3)) begin
                            ptr2_arr[cmd_blk_id]      <= alloc_p2_idx;
                            free_bmp_p2[alloc_p2_idx] <= 1'b0;
                        end
                        rsp_valid     <= 1'b1;
                        rsp_is_lookup <= 1'b1;
                        rsp_blk_id    <= cmd_blk_id;
                        rsp_exp       <= cmd_exp_in;
                        rsp_tier      <= s111_t;
                        rsp_ptr_p1    <= (s111_t >= 2'd2) ? alloc_p1_idx : {PTR_W{1'b0}};
                        rsp_ptr_p2    <= (s111_t == 2'd3) ? alloc_p2_idx : {PTR_W{1'b0}};
                    end
                    default: ;
                endcase
            end
        end
    end
endmodule
