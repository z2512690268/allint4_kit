// ============================================================================
// bp_dma_engine_top.v
// Integrated 64-Block L0 Register-File BitPlane-DMA Top (JEDEC HBM3E, 48b Addr)
// ============================================================================
`timescale 1ns/1ps

module bp_dma_engine_top #(
    parameter NUM_BLOCKS   = 64,
    parameter BLK_W        = 6,
    parameter NUM_SLABS    = 32,
    parameter PTR_W        = 5,
    parameter MAX_INFLIGHT = 48,
    parameter ADDR_W       = 48
) (
    input  wire               clk,
    input  wire               rst_n,

    input  wire [ADDR_W-1:0]  cfg_base_p0,
    input  wire [ADDR_W-1:0]  cfg_base_p1,
    input  wire [ADDR_W-1:0]  cfg_base_p2,
    input  wire [9:0]         cfg_tau_k_key,
    input  wire [3:0]         cfg_hyst_margin,
    input  wire [1:0]         cfg_mem_pressure,
    input  wire               cfg_allow_prune,
    input  wire               cfg_act_weight_en,
    input  wire               cfg_pc_local_en,
    input  wire [4:0]         cfg_tile_pc_id,

    input  wire               host_valid,
    output wire               host_ready,
    input  wire [2:0]         host_op,
    input  wire [BLK_W-1:0]   host_blk_id,
    input  wire [7:0]         host_exp_in,
    input  wire [7:0]         host_act_scale,
    input  wire               host_scale_ovf,
    input  wire [1:0]         host_tier_in,
    input  wire               host_auto_tau,
    input  wire               host_flush,

    output wire               hbm_valid,
    input  wire               hbm_ready,
    input  wire               hbm_pending_zero,
    output wire [ADDR_W-1:0]  hbm_addr,
    output wire [2:0]         hbm_slice_cnt,
    output wire [1:0]         hbm_plane_id,
    output wire [4:0]         hbm_pc_id,
    output wire [1:0]         hbm_bg_id,
    output wire [1:0]         hbm_bank_id,

    output wire               sa_valid,
    input  wire               sa_ready,
    output wire [15:0]        sa_blk_id,
    output wire [1:0]         sa_plane_id,
    output wire [3:0]         sa_slice_shift,
    output wire               sa_w_signed,
    output wire [1:0]         sa_midpoint_tier,
    output wire [7:0]         sa_exp_e5m3,
    output wire [7:0]         sa_epoch_id,

    output wire [7:0]         status_epoch_id,
    output wire               status_reclaim_done,
    output wire               status_ood_flag,
    output wire               status_pressure_clamped,
    output wire [PTR_W:0]     status_free_p1,
    output wire [PTR_W:0]     status_free_p2,
    output wire [31:0]        perf_merged_bursts,
    output wire [31:0]        perf_issued_cmds,
    output wire [31:0]        perf_waves_p0,
    output wire [31:0]        perf_waves_p1,
    output wire [31:0]        perf_waves_p2,
    output wire [31:0]        perf_mode_switches
);
    localparam [9:0] TOP_CREDIT_LIMIT = MAX_INFLIGHT - 3;

    wire               dir_cmd_ready;
    wire               dir_rsp_valid;
    wire               dir_rsp_is_lookup;
    wire [BLK_W-1:0]   dir_rsp_blk;
    wire [7:0]         dir_rsp_exp;
    wire [1:0]         dir_rsp_tier;
    wire [PTR_W-1:0]   dir_rsp_ptr1;
    wire [PTR_W-1:0]   dir_rsp_ptr2;
    wire               dir_alloc_ok;
    wire               dir_rcu_fence_active;
    wire               dir_credit_stalled;
    wire [9:0]         dir_inflight_tx;
    wire               coal_empty;
    wire               sf_empty;
    wire               sched_empty;
    wire               sched_in_ready;
    wire               sched_almost_full;
    wire               sched_skid_full;
    wire               coal_pipe_busy;
    reg                sched_v_r;

    wire       tau_valid;
    wire [1:0] tau_tier;
    wire       tau_esc;
    wire       tau_rec;

    // Strict lookup-only dispatch gating (NEVER dispatch on ESC_ALLOC, DOWNGRADE, INIT, or BULK reclaim!)
    wire is_lookup_rsp = dir_rsp_valid && dir_rsp_is_lookup && (dir_rsp_tier >= 2'd1);
    wire emit_p0 = is_lookup_rsp;
    wire emit_p1 = is_lookup_rsp && (dir_rsp_tier >= 2'd2);
    wire emit_p2 = is_lookup_rsp && (dir_rsp_tier == 2'd3);
    wire [1:0] tx_dispatch_cnt = {1'b0, emit_p0} + {1'b0, emit_p1} + {1'b0, emit_p2};

    // End-to-end credit reservation across u_tau, dir_rsp, and inflight_tx
    wire tau_is_lookup     = tau_valid && !tau_esc && !tau_rec;
    wire [9:0] host_eff_inflight = dir_inflight_tx
                                 + {8'd0, tx_dispatch_cnt}
                                 + (tau_is_lookup ? 10'd3 : 10'd0);
    wire host_credit_high  = (host_eff_inflight > TOP_CREDIT_LIMIT);
    wire host_needs_credit = host_auto_tau || (host_op == 3'b001) || (host_op == 3'b111);
    wire host_credit_stall = host_needs_credit && host_credit_high;

    assign host_ready = dir_cmd_ready && sched_in_ready && !sched_almost_full && !sched_skid_full
                     && !coal_pipe_busy && !tau_valid && !host_credit_stall;

    bp_tau_threshold_unit u_tau (
        .clk               (clk),
        .rst_n             (rst_n),
        .valid_in          (host_valid && host_ready && host_auto_tau),
        .act_weight_en     (cfg_act_weight_en),
        .w_scale_e5m3      (host_exp_in),
        .a_scale_e5m3      (host_act_scale),
        .scale_ovf_in      (host_scale_ovf),
        .cur_tier          (host_tier_in),
        .tau_k_key         (cfg_tau_k_key),
        .hyst_margin       (cfg_hyst_margin),
        .mem_pressure_lvl  (cfg_mem_pressure),
        .allow_tier0_prune (cfg_allow_prune),
        .valid_out         (tau_valid),
        .target_tier       (tau_tier),
        .escalate_req      (tau_esc),
        .reclaim_req       (tau_rec),
        .ood_flag          (status_ood_flag),
        .pressure_clamped  (status_pressure_clamped)
    );

    reg [BLK_W-1:0] auto_blk_d1;
    reg [7:0]       auto_exp_d1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            auto_blk_d1 <= {BLK_W{1'b0}};
            auto_exp_d1 <= 8'd0;
        end else if (host_valid && host_ready && host_auto_tau) begin
            auto_blk_d1 <= host_blk_id;
            auto_exp_d1 <= host_exp_in;
        end
    end

    wire             dir_cmd_valid  = tau_valid ? 1'b1 : (host_valid && host_ready && !host_auto_tau);
    wire [2:0]       dir_cmd_op     = tau_valid ? (tau_esc ? 3'b011 : (tau_rec ? 3'b100 : 3'b001)) : host_op;
    wire [BLK_W-1:0] dir_cmd_blk    = tau_valid ? auto_blk_d1 : host_blk_id;
    wire [7:0]       dir_cmd_exp    = tau_valid ? auto_exp_d1 : host_exp_in;
    wire [1:0]       dir_cmd_tier   = tau_valid ? tau_tier    : host_tier_in;

    bp_soa_dir_ctrl #(
        .NUM_BLOCKS   (NUM_BLOCKS),
        .BLK_W        (BLK_W),
        .NUM_SLABS    (NUM_SLABS),
        .PTR_W        (PTR_W),
        .MAX_INFLIGHT (MAX_INFLIGHT)
    ) u_dir (
        .clk                (clk),
        .rst_n              (rst_n),
        .cmd_valid          (dir_cmd_valid),
        .cmd_ready          (dir_cmd_ready),
        .cmd_op             (dir_cmd_op),
        .cmd_blk_id         (dir_cmd_blk),
        .cmd_exp_in         (dir_cmd_exp),
        .cmd_target_tier    (dir_cmd_tier),
        .coal_empty         (coal_empty && sf_empty),
        .hbm_pending_zero   (hbm_pending_zero),
        .wave_inflight_zero (sched_empty && !sched_v_r),
        .tx_dispatch_cnt    (tx_dispatch_cnt),
        .tx_commit_dec      (sa_valid && sa_ready),
        .rsp_valid          (dir_rsp_valid),
        .rsp_is_lookup      (dir_rsp_is_lookup),
        .rsp_blk_id         (dir_rsp_blk),
        .rsp_exp            (dir_rsp_exp),
        .rsp_tier           (dir_rsp_tier),
        .rsp_ptr_p1         (dir_rsp_ptr1),
        .rsp_ptr_p2         (dir_rsp_ptr2),
        .rsp_alloc_ok       (dir_alloc_ok),
        .rsp_reclaim_done   (status_reclaim_done),
        .rcu_fence_active   (dir_rcu_fence_active),
        .credit_stalled     (dir_credit_stalled),
        .inflight_tx_cnt    (dir_inflight_tx),
        .epoch_id           (status_epoch_id),
        .free_p1_count      (status_free_p1),
        .free_p2_count      (status_free_p2)
    );

    // 32-entry multi-push (0..3/cyc) / single-pop slice FIFO between directory responses
    // and HBM burst coalescer. Guarantees strict slice conservation across back-to-back
    // Tier-2/Tier-3 lookups and downstream HBM backpressure (stalls host_ready at sf_cnt >= 16).
    localparam SLICE_FIFO_DEPTH = 32;
    localparam SLICE_PTR_W      = 5;
    localparam SLICE_ENTRY_W    = 2 + BLK_W + PTR_W;

    reg [SLICE_ENTRY_W-1:0] sf_mem [0:SLICE_FIFO_DEPTH-1];
    reg [SLICE_PTR_W-1:0]   sf_wr, sf_rd;
    reg [SLICE_PTR_W:0]     sf_cnt;

    assign sf_empty       = (sf_cnt == {(SLICE_PTR_W+1){1'b0}});
    assign coal_pipe_busy = (sf_cnt >= 6'd16);

    wire coal_req_ready;
    wire coal_req_valid = !sf_empty;
    wire sf_pop         = coal_req_valid && coal_req_ready;

    wire [SLICE_ENTRY_W-1:0] sf_head = sf_mem[sf_rd];
    wire [1:0]  coal_plane_id  = sf_head[BLK_W+PTR_W+1 : BLK_W+PTR_W];
    // In PC-local bijective mode (cfg_pc_local_en=1), tag upper slot bits [15:14] with
    // plane_id so P0/P1/P2 map to strictly disjoint 32 MiB sub-regions (hbm_addr[26:25] = 0/1/2)
    // even when cfg_base_p0/p1/p2 share bits [47:27], while preserving PC invariance & coalescing.
    wire [1:0]  coal_plane_tag = cfg_pc_local_en ? coal_plane_id : 2'd0;
    wire [13:0] coal_blk_lo    = {{(14-BLK_W){1'b0}}, sf_head[BLK_W+PTR_W-1 : PTR_W]};
    wire [13:0] coal_ptr_lo    = {{(14-PTR_W){1'b0}}, sf_head[PTR_W-1:0]};
    wire [15:0] coal_blk_id    = {coal_plane_tag, coal_blk_lo};
    wire [15:0] coal_ptr       = (coal_plane_id == 2'd0)
                               ? 16'd0
                               : {coal_plane_tag, coal_ptr_lo};

    wire [SLICE_PTR_W-1:0] sf_wr0 = sf_wr;
    wire [SLICE_PTR_W-1:0] sf_wr1 = sf_wr + 5'd1;
    wire [SLICE_PTR_W-1:0] sf_wr2 = sf_wr + 5'd2;

    wire [SLICE_ENTRY_W-1:0] entry_p0 = {2'd0, dir_rsp_blk, {PTR_W{1'b0}}};
    wire [SLICE_ENTRY_W-1:0] entry_p1 = {2'd1, dir_rsp_blk, dir_rsp_ptr1};
    wire [SLICE_ENTRY_W-1:0] entry_p2 = {2'd2, dir_rsp_blk, dir_rsp_ptr2};

    integer sf_i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sf_wr  <= 5'd0;
            sf_rd  <= 5'd0;
            sf_cnt <= 6'd0;
            for (sf_i = 0; sf_i < SLICE_FIFO_DEPTH; sf_i = sf_i + 1) begin
                sf_mem[sf_i] <= {SLICE_ENTRY_W{1'b0}};
            end
        end else begin
            if (emit_p0) begin
                sf_mem[sf_wr0] <= entry_p0;
                if (emit_p1) begin
                    sf_mem[sf_wr1] <= entry_p1;
                    if (emit_p2) sf_mem[sf_wr2] <= entry_p2;
                end else if (emit_p2) begin
                    sf_mem[sf_wr1] <= entry_p2;
                end
            end else if (emit_p1) begin
                sf_mem[sf_wr0] <= entry_p1;
                if (emit_p2) sf_mem[sf_wr1] <= entry_p2;
            end else if (emit_p2) begin
                sf_mem[sf_wr0] <= entry_p2;
            end

            sf_wr  <= sf_wr + {3'd0, tx_dispatch_cnt};
            if (sf_pop) sf_rd <= sf_rd + 5'd1;
            sf_cnt <= sf_cnt + {4'd0, tx_dispatch_cnt} - {5'd0, sf_pop};
        end
    end

    // Track ANY request in flight upstream of the slice FIFO so single-cycle host_flush
    // pulses are NEVER dropped while commands are in u_tau, u_dir, or the slice FIFO!
    wire dir_pipe_busy      = (host_valid && host_ready)
                           || tau_valid
                           || (dir_rsp_valid && dir_rsp_is_lookup);
    wire any_coal_inflight  = dir_pipe_busy || !sf_empty || !coal_empty;
    wire any_sched_inflight = dir_pipe_busy || sched_v_r || !sched_empty;

    reg coal_flush_pend;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            coal_flush_pend <= 1'b0;
        end else if (host_flush && any_coal_inflight) begin
            coal_flush_pend <= 1'b1;
        end else if (!dir_pipe_busy && sf_empty && coal_empty) begin
            coal_flush_pend <= 1'b0;
        end
    end

    reg sched_flush_pend;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sched_flush_pend <= 1'b0;
        end else if (host_flush && any_sched_inflight) begin
            sched_flush_pend <= 1'b1;
        end else if (!dir_pipe_busy && !sched_v_r && sched_empty) begin
            sched_flush_pend <= 1'b0;
        end
    end

    // Fire coalescer flush ONLY once upstream pipeline and slice FIFO have drained,
    // clearing only once coal_empty holds; also auto-flush on RCU fence or credit stall.
    wire coal_flush_fire  = (host_flush || coal_flush_pend) && !dir_pipe_busy && sf_empty;
    wire coal_auto_flush  = coal_flush_fire
                         || ((dir_rcu_fence_active || dir_credit_stalled || host_credit_high) && !dir_pipe_busy && sf_empty);
    wire sched_auto_flush = ((host_flush || sched_flush_pend) && !dir_pipe_busy && !sched_v_r)
                         || dir_rcu_fence_active;

    bp_burst_coalescer #(
        .ADDR_W (ADDR_W),
        .BLK_W  (16),
        .PTR_W  (16)
    ) u_coal (
        .clk                (clk),
        .rst_n              (rst_n),
        .base_addr_p0       (cfg_base_p0),
        .base_addr_p1       (cfg_base_p1),
        .base_addr_p2       (cfg_base_p2),
        .cfg_pc_local_en    (cfg_pc_local_en),
        .cfg_tile_pc_id     (cfg_tile_pc_id),
        .req_valid          (coal_req_valid),
        .req_ready          (coal_req_ready),
        .req_blk_id         (coal_blk_id),
        .req_plane_id       (coal_plane_id),
        .req_slot_ptr       (coal_ptr),
        .req_flush          (coal_auto_flush),
        .hbm_valid          (hbm_valid),
        .hbm_ready          (hbm_ready),
        .hbm_addr           (hbm_addr),
        .hbm_slice_cnt      (hbm_slice_cnt),
        .hbm_plane_id       (hbm_plane_id),
        .hbm_pc_id          (hbm_pc_id),
        .hbm_bg_id          (hbm_bg_id),
        .hbm_bank_id        (hbm_bank_id),
        .coal_empty         (coal_empty),
        .perf_merged_bursts (perf_merged_bursts),
        .perf_issued_cmds   (perf_issued_cmds)
    );

    // 1-cycle pipeline register between directory lookup response and wave scheduler
    reg [BLK_W-1:0] sched_blk_r;
    reg [1:0]       sched_tier_r;
    reg [7:0]       sched_exp_r;
    reg [7:0]       sched_epoch_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sched_v_r     <= 1'b0;
            sched_blk_r   <= {BLK_W{1'b0}};
            sched_tier_r  <= 2'd1;
            sched_exp_r   <= 8'd0;
            sched_epoch_r <= 8'd0;
        end else begin
            sched_v_r     <= is_lookup_rsp;
            sched_blk_r   <= dir_rsp_blk;
            sched_tier_r  <= dir_rsp_tier;
            sched_exp_r   <= dir_rsp_exp;
            sched_epoch_r <= status_epoch_id;
        end
    end

    // Exact shadow occupancy of u_sched buckets (16-deep), stalling host_ready at >= 9
    // to guarantee >= 7 skid slots for all upstream pipeline stages (zero drops under backpressure)
    reg [4:0] sh_b0_cnt, sh_b1_cnt, sh_b2_cnt;
    wire sh_push_0 = sched_v_r && sched_in_ready && (sched_tier_r >= 2'd1);
    wire sh_push_1 = sched_v_r && sched_in_ready && (sched_tier_r >= 2'd2);
    wire sh_push_2 = sched_v_r && sched_in_ready && (sched_tier_r == 2'd3);
    wire sh_pop_0  = sa_valid && sa_ready && (sa_plane_id == 2'd0);
    wire sh_pop_1  = sa_valid && sa_ready && (sa_plane_id == 2'd1);
    wire sh_pop_2  = sa_valid && sa_ready && (sa_plane_id == 2'd2);
    assign sched_skid_full = (sh_b0_cnt >= 5'd9) || (sh_b1_cnt >= 5'd9) || (sh_b2_cnt >= 5'd9);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sh_b0_cnt <= 5'd0;
            sh_b1_cnt <= 5'd0;
            sh_b2_cnt <= 5'd0;
        end else begin
            sh_b0_cnt <= sh_b0_cnt + {4'd0, sh_push_0} - {4'd0, sh_pop_0};
            sh_b1_cnt <= sh_b1_cnt + {4'd0, sh_push_1} - {4'd0, sh_pop_1};
            sh_b2_cnt <= sh_b2_cnt + {4'd0, sh_push_2} - {4'd0, sh_pop_2};
        end
    end

    bp_wave_bucket_sched #(
        .BLK_W      (16),
        .FIFO_DEPTH (16),
        .PTR_W      (4)
    ) u_sched (
        .clk                (clk),
        .rst_n              (rst_n),
        .in_valid           (sched_v_r),
        .in_ready           (sched_in_ready),
        .in_blk_id          ({{(16-BLK_W){1'b0}}, sched_blk_r}),
        .in_tier            (sched_tier_r),
        .in_plane_mode      (2'b00),
        .in_exp_e5m3        (sched_exp_r),
        .in_epoch_id        (sched_epoch_r),
        .flush_waves        (sched_auto_flush),
        .sa_valid           (sa_valid),
        .sa_ready           (sa_ready),
        .sa_blk_id          (sa_blk_id),
        .sa_plane_id        (sa_plane_id),
        .sa_slice_shift     (sa_slice_shift),
        .sa_w_signed        (sa_w_signed),
        .sa_midpoint_tier   (sa_midpoint_tier),
        .sa_exp_e5m3        (sa_exp_e5m3),
        .sa_epoch_id        (sa_epoch_id),
        .all_buckets_empty  (sched_empty),
        .almost_full        (sched_almost_full),
        .perf_waves_p0      (perf_waves_p0),
        .perf_waves_p1      (perf_waves_p1),
        .perf_waves_p2      (perf_waves_p2),
        .perf_mode_switches (perf_mode_switches)
    );
endmodule
