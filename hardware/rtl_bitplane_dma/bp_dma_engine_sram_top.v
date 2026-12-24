// ============================================================================
// bp_dma_engine_sram_top.v
// Integrated 4,096-Block SRAM-Backed BitPlane-DMA Controller (JEDEC HBM3E)
//
// Integrates:
//   1. bp_tau_threshold_unit : 10-bit canonical E5M3 Theorem-1 comparator
//   2. bp_soa_dir_sram_ctrl  : 17.0 KiB 3-bank 12-bit SRAM dir + deadlock-free RCU
//   3. bp_burst_coalescer    : 48-bit JEDEC HBM3E (32-PC, BL8) coalescer
//   4. bp_wave_bucket_sched  : 3-bucket signed-P0 / unsigned-P1,P2 wave feeder
//
// Supports explicit per-plane admission (`cfg_plane_pass_mode`):
//   2'b00: Paired streaming mode (dispatches all active planes of a looked-up block)
//   2'b01: Plane-Major P0 pass (dispatches only P0 slice -> +1 credit, zero P1/P2 deadlock!)
//   2'b10: Plane-Major P1 pass (dispatches only P1 slice if tier>=2 -> +1 credit)
//   2'b11: Plane-Major P2 pass (dispatches only P2 slice if tier==3 -> +1 credit)
// ============================================================================
`timescale 1ns/1ps

module bp_dma_engine_sram_top #(
    parameter BLK_W        = 12,
    parameter SLOT_W       = 12,
    parameter MAX_INFLIGHT = 48,
    parameter ADDR_W       = 48
) (
    input  wire                   clk,
    input  wire                   rst_n,

    // Configuration CSRs (48-bit physical plane bases + 10-bit tau*(K))
    input  wire [ADDR_W-1:0]      cfg_base_p0,
    input  wire [ADDR_W-1:0]      cfg_base_p1,
    input  wire [ADDR_W-1:0]      cfg_base_p2,
    input  wire [9:0]             cfg_tau_k_key,
    input  wire [3:0]             cfg_hyst_margin,
    input  wire [1:0]             cfg_mem_pressure,
    input  wire                   cfg_allow_prune,
    input  wire                   cfg_act_weight_en,
    input  wire [1:0]             cfg_plane_pass_mode, // 00=paired, 01=P0-only, 10=P1-only, 11=P2-only
    input  wire                   cfg_pc_local_en,     // 1 = inverse-XOR PC invariance for tile-local PC
    input  wire [4:0]             cfg_tile_pc_id,

    // Host / Sequencer command port
    input  wire                   host_valid,
    output wire                   host_ready,
    input  wire [2:0]             host_op,
    input  wire [BLK_W-1:0]       host_blk_id,
    input  wire [7:0]             host_exp_in,
    input  wire [7:0]             host_act_scale,
    input  wire                   host_scale_ovf,
    input  wire [1:0]             host_tier_in,
    input  wire                   host_auto_tau,
    input  wire                   host_flush,

    // External 3-Bank Single-Port SRAM Interface (17.0 KiB total = 1.66% of 1 MiB)
    output wire                   exp_sram_ce,
    output wire                   exp_sram_we,
    output wire [BLK_W-1:0]       exp_sram_addr,
    output wire [7:0]             exp_sram_wdata,
    input  wire [7:0]             exp_sram_rdata,

    output wire                   tier_sram_ce,
    output wire                   tier_sram_we,
    output wire [BLK_W-1:0]       tier_sram_addr,
    output wire [1:0]             tier_sram_wdata,
    input  wire [1:0]             tier_sram_rdata,

    output wire                   ptr_sram_ce,
    output wire                   ptr_sram_we,
    output wire [BLK_W-1:0]       ptr_sram_addr,
    output wire [2*SLOT_W-1:0]    ptr_sram_wdata,
    input  wire [2*SLOT_W-1:0]    ptr_sram_rdata,

    // JEDEC HBM3E burst command port (32 PCs, 48-bit physical addr)
    output wire                   hbm_valid,
    input  wire                   hbm_ready,
    input  wire                   hbm_pending_zero,
    output wire [ADDR_W-1:0]      hbm_addr,
    output wire [2:0]             hbm_slice_cnt,
    output wire [1:0]             hbm_plane_id,
    output wire [4:0]             hbm_pc_id,
    output wire [1:0]             hbm_bg_id,
    output wire [1:0]             hbm_bank_id,

    // Homogeneous INT4 systolic array feed port
    output wire                   sa_valid,
    input  wire                   sa_ready,
    input  wire                   sa_commit_ack,
    output wire [15:0]            sa_blk_id,
    output wire [1:0]             sa_plane_id,
    output wire [3:0]             sa_slice_shift,
    output wire                   sa_w_signed,
    output wire [1:0]             sa_midpoint_tier,
    output wire [7:0]             sa_exp_e5m3,
    output wire [7:0]             sa_epoch_id,

    // Status & telemetry
    output wire [7:0]             status_epoch_id,
    output wire [1:0]             status_tier_cap,
    output wire                   status_reclaim_done,
    output wire                   status_rcu_fence_active,
    output wire                   status_ptr_overflow,
    output wire                   status_dirty_dyn_esc,
    output wire                   status_ood_flag,
    output wire                   status_pressure_clamped,
    output wire [9:0]             status_inflight_tx,
    output wire [SLOT_W:0]        status_used_p1,
    output wire [SLOT_W:0]        status_used_p2,
    output wire [31:0]            perf_merged_bursts,
    output wire [31:0]            perf_issued_cmds,
    output wire [31:0]            perf_waves_p0,
    output wire [31:0]            perf_waves_p1,
    output wire [31:0]            perf_waves_p2,
    output wire [31:0]            perf_mode_switches
);
    wire       tau_valid;
    wire [1:0] tau_tier;
    wire       tau_esc;
    wire       tau_rec;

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
            auto_blk_d1 <= 0;
            auto_exp_d1 <= 0;
        end else if (host_valid && host_ready && host_auto_tau) begin
            auto_blk_d1 <= host_blk_id;
            auto_exp_d1 <= host_exp_in;
        end
    end

    // Pipeline stage between tau unit and SRAM directory controller
    localparam [9:0] TOP_CREDIT_LIMIT = MAX_INFLIGHT - 3;

    reg             dir_cmd_valid_r;
    reg [2:0]       dir_cmd_op_r;
    reg [BLK_W-1:0] dir_cmd_blk_r;
    reg [7:0]       dir_cmd_exp_r;
    reg [1:0]       dir_cmd_tier_r;
    wire            dir_cmd_ready;
    wire            sched_ready;
    wire            sched_almost_full;
    wire            coal_pipe_busy;
    wire            sched_skid_full;
    wire            host_credit_stall;
    assign host_ready = dir_cmd_ready && sched_ready && !sched_almost_full && !sched_skid_full
                     && !coal_pipe_busy && !tau_valid && !host_credit_stall;
    wire   manual_fire = host_valid && host_ready && !host_auto_tau;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dir_cmd_valid_r <= 1'b0;
            dir_cmd_op_r    <= 3'd0;
            dir_cmd_blk_r   <= 0;
            dir_cmd_exp_r   <= 8'd0;
            dir_cmd_tier_r  <= 2'd1;
        end else if (dir_cmd_ready || !dir_cmd_valid_r) begin
            if (tau_valid) begin
                dir_cmd_valid_r <= 1'b1;
                dir_cmd_op_r    <= tau_esc ? 3'b011 : (tau_rec ? 3'b100 : 3'b001);
                dir_cmd_blk_r   <= auto_blk_d1;
                dir_cmd_exp_r   <= auto_exp_d1;
                dir_cmd_tier_r  <= tau_tier;
            end else if (manual_fire) begin
                dir_cmd_valid_r <= 1'b1;
                dir_cmd_op_r    <= host_op;
                dir_cmd_blk_r   <= host_blk_id;
                dir_cmd_exp_r   <= host_exp_in;
                dir_cmd_tier_r  <= host_tier_in;
            end else begin
                dir_cmd_valid_r <= 1'b0;
                dir_cmd_op_r    <= 3'd0;
            end
        end
    end

    // Exact shadow of u_dir's 2-stage synchronous SRAM read pipeline (for end-to-end
    // credit reservation and lossless host_flush tracking without modifying u_dir ports)
    reg dir_rd_s1_v;
    reg dir_rd_s2_v;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dir_rd_s1_v <= 1'b0;
            dir_rd_s2_v <= 1'b0;
        end else begin
            dir_rd_s1_v <= dir_cmd_valid_r && dir_cmd_ready && (dir_cmd_op_r == 3'b001);
            dir_rd_s2_v <= dir_rd_s1_v;
        end
    end

    wire                  dir_rsp_valid;
    wire [BLK_W-1:0]      dir_rsp_blk;
    wire [7:0]            dir_rsp_exp;
    wire [1:0]            dir_rsp_tier;
    wire [2*SLOT_W-1:0]   dir_rsp_ptr_raw;
    wire                  dir_alloc_ok;
    wire                  dir_rsp_is_lookup;
    wire                  coal_empty;
    wire                  sf_empty;
    wire                  sched_empty;
    wire                  dir_credit_stalled;
    reg                   sched_v_r;

    // Decoupled per-plane dispatch gating: ONLY dispatch genuine lookup/bypass responses
    // (never failed ESCALATE_ALLOC or DOWNGRADE acks!)
    wire is_lookup_rsp = dir_rsp_valid && dir_rsp_is_lookup && !dir_alloc_ok && (dir_rsp_tier >= 2'd1);
    wire emit_p0 = is_lookup_rsp && ((cfg_plane_pass_mode == 2'b00) || (cfg_plane_pass_mode == 2'b01));
    wire emit_p1 = is_lookup_rsp && (dir_rsp_tier >= 2'd2) && ((cfg_plane_pass_mode == 2'b00) || (cfg_plane_pass_mode == 2'b10));
    wire emit_p2 = is_lookup_rsp && (dir_rsp_tier == 2'd3) && ((cfg_plane_pass_mode == 2'b00) || (cfg_plane_pass_mode == 2'b11));
    wire [1:0] tx_dispatch_cnt = {1'b0, emit_p0} + {1'b0, emit_p1} + {1'b0, emit_p2};

    // Strict end-to-end credit reservation across u_tau, dir_cmd_valid_r, u_dir read pipeline,
    // dir_rsp_valid, and inflight_tx_cnt: guarantees status_inflight_tx <= MAX_INFLIGHT ALWAYS!
    wire dir_cmd_is_lookup = dir_cmd_valid_r && ((dir_cmd_op_r == 3'b001) || (dir_cmd_op_r == 3'b111));
    wire tau_is_lookup     = tau_valid && !tau_esc && !tau_rec;
    wire [9:0] host_eff_inflight = status_inflight_tx
                                 + {8'd0, tx_dispatch_cnt}
                                 + (dir_rd_s2_v       ? 10'd3 : 10'd0)
                                 + (dir_rd_s1_v       ? 10'd3 : 10'd0)
                                 + (dir_cmd_is_lookup ? 10'd3 : 10'd0)
                                 + (tau_is_lookup     ? 10'd3 : 10'd0);
    wire host_credit_high  = (host_eff_inflight > TOP_CREDIT_LIMIT);
    wire host_needs_credit = host_auto_tau || (host_op == 3'b001) || (host_op == 3'b111);
    assign host_credit_stall = host_needs_credit && host_credit_high;

    bp_soa_dir_sram_ctrl #(
        .BLK_W        (BLK_W),
        .SLOT_W       (SLOT_W),
        .MAX_INFLIGHT (MAX_INFLIGHT)
    ) u_dir (
        .clk                (clk),
        .rst_n              (rst_n),
        .cmd_valid          (dir_cmd_valid_r),
        .cmd_ready          (dir_cmd_ready),
        .cmd_op             (dir_cmd_op_r),
        .cmd_blk_id         (dir_cmd_blk_r),
        .cmd_exp_in         (dir_cmd_exp_r),
        .cmd_target_tier    (dir_cmd_tier_r),
        .coal_empty         (coal_empty && sf_empty),
        .hbm_pending_zero   (hbm_pending_zero),
        .wave_inflight_zero (sched_empty && !sched_v_r),
        .tx_dispatch_cnt    (tx_dispatch_cnt),
        .tx_commit_dec      (sa_commit_ack),
        .exp_sram_ce        (exp_sram_ce),
        .exp_sram_we        (exp_sram_we),
        .exp_sram_addr      (exp_sram_addr),
        .exp_sram_wdata     (exp_sram_wdata),
        .exp_sram_rdata     (exp_sram_rdata),
        .tier_sram_ce       (tier_sram_ce),
        .tier_sram_we       (tier_sram_we),
        .tier_sram_addr     (tier_sram_addr),
        .tier_sram_wdata    (tier_sram_wdata),
        .tier_sram_rdata    (tier_sram_rdata),
        .ptr_sram_ce        (ptr_sram_ce),
        .ptr_sram_we        (ptr_sram_we),
        .ptr_sram_addr      (ptr_sram_addr),
        .ptr_sram_wdata     (ptr_sram_wdata),
        .ptr_sram_rdata     (ptr_sram_rdata),
        .rsp_valid          (dir_rsp_valid),
        .rsp_blk_id         (dir_rsp_blk),
        .rsp_exp            (dir_rsp_exp),
        .rsp_tier           (dir_rsp_tier),
        .rsp_ptr_raw        (dir_rsp_ptr_raw),
        .rsp_alloc_ok       (dir_alloc_ok),
        .rsp_is_lookup      (dir_rsp_is_lookup),
        .ptr_overflow_err   (status_ptr_overflow),
        .dirty_dyn_esc      (status_dirty_dyn_esc),
        .rsp_reclaim_done   (status_reclaim_done),
        .rcu_fence_active   (status_rcu_fence_active),
        .credit_stalled     (dir_credit_stalled),
        .epoch_id           (status_epoch_id),
        .global_tier_cap    (status_tier_cap),
        .inflight_tx_cnt    (status_inflight_tx),
        .used_p1_slots      (status_used_p1),
        .used_p2_slots      (status_used_p2)
    );

    // 32-entry backpressured multi-push (0..3/cyc) / single-pop slice FIFO between
    // directory responses and HBM burst coalescer. Guarantees strict slice conservation:
    // host_ready stalls whenever sf_cnt >= 16 (leaving >= 16 free slots for worst-case
    // 5 in-flight Tier-3 commands x 3 slices = 15 slices, so sf_cnt never exceeds 31).
    localparam SLICE_FIFO_DEPTH = 32;
    localparam SLICE_PTR_W      = 5;
    localparam SLICE_ENTRY_W    = 2 + BLK_W + SLOT_W;

    reg [SLICE_ENTRY_W-1:0] sf_mem [0:SLICE_FIFO_DEPTH-1];
    reg [SLICE_PTR_W-1:0]   sf_wr, sf_rd;
    reg [SLICE_PTR_W:0]     sf_cnt;

    assign sf_empty       = (sf_cnt == {(SLICE_PTR_W+1){1'b0}});
    assign coal_pipe_busy = (sf_cnt >= 6'd16);

    wire coal_ready;
    wire coal_valid = !sf_empty;
    wire sf_pop     = coal_valid && coal_ready;

    wire [SLICE_ENTRY_W-1:0] sf_head = sf_mem[sf_rd];
    wire [1:0]  coal_plane = sf_head[BLK_W+SLOT_W+1 : BLK_W+SLOT_W];
    // In PC-local bijective mode (cfg_pc_local_en=1), bp_burst_coalescer uses base_addr[47:27]
    // and maps slot[15:2] into hbm_addr[26:13], dropping base_addr[26:22]. Tagging the unused
    // upper two slot bits [15:14] with coal_plane partitions each 128 MiB PC-local segment into
    // strictly disjoint 32 MiB plane sub-regions (hbm_addr[26:25] = 0/1/2 for P0/P1/P2),
    // preventing cross-plane HBM address collisions even when cfg_base_p0/p1/p2 share [47:27]
    // while preserving inverse-XOR PC invariance and contiguous 4-slice BG0..BG3 coalescing.
    wire [1:0]  coal_plane_tag = cfg_pc_local_en ? coal_plane : 2'd0;
    wire [13:0] coal_blk_lo    = {{(14-BLK_W){1'b0}}, sf_head[BLK_W+SLOT_W-1 : SLOT_W]};
    wire [13:0] coal_ptr_lo    = {{(14-SLOT_W){1'b0}}, sf_head[SLOT_W-1:0]};
    wire [15:0] coal_blk       = {coal_plane_tag, coal_blk_lo};
    wire [15:0] coal_ptr       = (coal_plane == 2'd0)
                               ? 16'd0
                               : {coal_plane_tag, coal_ptr_lo};

    wire [SLICE_PTR_W-1:0] sf_wr0 = sf_wr;
    wire [SLICE_PTR_W-1:0] sf_wr1 = sf_wr + 5'd1;
    wire [SLICE_PTR_W-1:0] sf_wr2 = sf_wr + 5'd2;

    wire [SLICE_ENTRY_W-1:0] entry_p0 = {2'd0, dir_rsp_blk, {SLOT_W{1'b0}}};
    wire [SLICE_ENTRY_W-1:0] entry_p1 = {2'd1, dir_rsp_blk, dir_rsp_ptr_raw[SLOT_W-1:0]};
    wire [SLICE_ENTRY_W-1:0] entry_p2 = {2'd2, dir_rsp_blk, dir_rsp_ptr_raw[2*SLOT_W-1:SLOT_W]};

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
    // pulses are NEVER dropped while commands are in u_tau, dir_cmd_valid_r, u_dir, or dir_rsp!
    wire dir_pipe_busy = (host_valid && host_ready)
                      || tau_valid
                      || dir_cmd_valid_r
                      || dir_rd_s1_v
                      || dir_rd_s2_v
                      || dir_rsp_valid;
    wire any_coal_inflight  = dir_pipe_busy || !sf_empty || !coal_empty;
    wire any_sched_inflight = dir_pipe_busy || sched_v_r || !sched_empty;

    // Latch single-cycle host_flush pulses until directory pipeline, slice FIFO, AND coalescer drain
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

    // Fire coalescer flush ONLY once directory pipeline and slice FIFO have drained (preserving
    // contiguous coalescing), and hold until coal_empty; also auto-flush on RCU fence or credit stall
    wire coal_flush_fire  = (host_flush || coal_flush_pend) && !dir_pipe_busy && sf_empty;
    wire coal_auto_flush  = coal_flush_fire || status_rcu_fence_active || dir_credit_stalled || host_credit_high;
    wire sched_auto_flush = ((host_flush || sched_flush_pend) && !dir_pipe_busy && !sched_v_r)
                         || status_rcu_fence_active;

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
        .req_valid          (coal_valid),
        .req_ready          (coal_ready),
        .req_blk_id         (coal_blk),
        .req_plane_id       (coal_plane),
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

    // 1-cycle pipeline register between directory response and wave scheduler
    reg [BLK_W-1:0] sched_blk_r;
    reg [1:0]       sched_tier_r;
    reg [1:0]       sched_mode_r;
    reg [7:0]       sched_exp_r;
    reg [7:0]       sched_epoch_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sched_v_r <= 1'b0; sched_blk_r <= 0; sched_tier_r <= 2'd1;
            sched_mode_r <= 2'b00; sched_exp_r <= 8'd0; sched_epoch_r <= 8'd0;
        end else begin
            sched_v_r     <= (emit_p0 || emit_p1 || emit_p2);
            sched_blk_r   <= dir_rsp_blk;
            sched_tier_r  <= dir_rsp_tier;
            sched_mode_r  <= cfg_plane_pass_mode;
            sched_exp_r   <= dir_rsp_exp;
            sched_epoch_r <= status_epoch_id;
        end
    end

    // Exact shadow occupancy of u_sched buckets (16-deep) leaving >=7 skid slots for all
    // in-flight commands across u_tau -> dir_cmd -> rd_s1 -> rd_s2 -> dir_rsp -> sched_v_r
    reg [4:0] sh_b0_cnt, sh_b1_cnt, sh_b2_cnt;
    wire sh_push_0 = sched_v_r && sched_ready && (sched_tier_r >= 2'd1)
                  && ((sched_mode_r == 2'b00) || (sched_mode_r == 2'b01));
    wire sh_push_1 = sched_v_r && sched_ready && (sched_tier_r >= 2'd2)
                  && ((sched_mode_r == 2'b00) || (sched_mode_r == 2'b10));
    wire sh_push_2 = sched_v_r && sched_ready && (sched_tier_r == 2'd3)
                  && ((sched_mode_r == 2'b00) || (sched_mode_r == 2'b11));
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
        .in_ready           (sched_ready),
        .in_blk_id          ({{(16-BLK_W){1'b0}}, sched_blk_r}),
        .in_tier            (sched_tier_r),
        .in_plane_mode      (sched_mode_r),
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
