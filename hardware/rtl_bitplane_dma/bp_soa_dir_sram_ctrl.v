// ============================================================================
// bp_soa_dir_sram_ctrl.v
// SRAM-Macro-Backed SoA Block Directory Controller (4,096-Block Working Tile)
// with Full 100% Tier-2/3 Capacity (12-Bit Pointers), Deadlock-Free Credit Cap
// (MAX_INFLIGHT=48 = 3*W for W=16), Dirty Dynamic-Append Tracking, & Bounded RCU
//
// Interfaces with three independent single-port 6T SRAM banks (17.0 KiB total
// per 4,096-block / 1.0 MiB BF16 working tile = 1.660% SRAM capacity):
//   Bank 0: exp_sram  [4096 x 8b]  =  4.0 KiB (E5M3 scales)
//   Bank 1: tier_sram [4096 x 2b]  =  1.0 KiB (2-bit resident tier)
//   Bank 2: ptr_sram  [4096 x 24b] = 12.0 KiB ({ptr2[11:0], ptr1[11:0]} dense slot IDs)
//
// Key Correctness & Liveness Invariants:
//   1. Full 100% residency: 12-bit residual pointers address all 4,096 P1 and
//      4,096 P2 compacted 64B slots per tile (explicit ptr_overflow_err guard).
//   2. Deadlock-free credit cap (MAX_INFLIGHT=48 = 3*W slices for W=16 lanes):
//      lookup admission requires inflight_tx_cnt <= MAX_INFLIGHT - 3 = 45,
//      guaranteeing a complete W=16 wave fits in EVERY mode (pure T1/T2/T3 in
//      paired mode 00 AND plane-major modes 01/10/11) while preventing 10-bit
//      counter wraparound and bounding worst-case HBM drain latency.
//   3. Single-port streaming write-through bypass (cmd_op=3'b111): during cold
//      tile load, writes (exp, tier, dense_ptr) to single-port SRAM at 1/cycle
//      while simultaneously forwarding Pass-0 metadata to coalescer/scheduler.
//   3. Dynamic compaction integrity: ESC_ALLOC sets dirty_dyn_esc=1 whenever a
//      block escalates out of ascending block order, signaling eviction logic
//      to persist the exact 12 KiB ptr_sram permutation table (0 corruption).
//   4. Post-fence admission block & race-free quiescence: rcu_armed stalls all
//      new admissions on cycle 1; release requires both registered and live
//      quiescence across directory, coalescer, HBM queue, and wave scheduler.
// ============================================================================
`timescale 1ns/1ps

module bp_soa_dir_sram_ctrl #(
    parameter BLK_W        = 12,   // 4,096 blocks per working tile
    parameter SLOT_W       = 12,   // Full 4,096 densely compacted residual slots/plane/tile
    parameter MAX_INFLIGHT = 48    // Deadlock-free 3*W credit cap (W=16 -> paired T3 fits 16*3=48 slices)
) (
    input  wire                clk,
    input  wire                rst_n,

    // Command interface with explicit single-port & RCU/credit arbitration
    input  wire                cmd_valid,
    output wire                cmd_ready,
    input  wire [2:0]          cmd_op,          // 001=LOOKUP, 010=INIT, 011=ESC_ALLOC, 100=DOWNGRADE, 101=BULK_P2, 110=BULK_P1P2, 111=INIT_STREAM_BYPASS
    input  wire [BLK_W-1:0]    cmd_blk_id,
    input  wire [7:0]          cmd_exp_in,
    input  wire [1:0]          cmd_target_tier,

    // End-to-end RCU quiescence signals across ALL downstream stages
    input  wire                coal_empty,
    input  wire                hbm_pending_zero,
    input  wire                wave_inflight_zero,
    input  wire [1:0]          tx_dispatch_cnt, // +0/+1/+2/+3 slices when lookup dispatches
    input  wire                tx_commit_dec,   // -1 slice when systolic array retires a plane wave

    // External Single-Port SRAM Bank 0: exp[4096 x 8b]
    output reg                 exp_sram_ce,
    output reg                 exp_sram_we,
    output reg  [BLK_W-1:0]    exp_sram_addr,
    output reg  [7:0]          exp_sram_wdata,
    input  wire [7:0]          exp_sram_rdata,

    // External Single-Port SRAM Bank 1: tier[4096 x 2b]
    output reg                 tier_sram_ce,
    output reg                 tier_sram_we,
    output reg  [BLK_W-1:0]    tier_sram_addr,
    output reg  [1:0]          tier_sram_wdata,
    input  wire [1:0]          tier_sram_rdata,

    // External Single-Port SRAM Bank 2: ptr[4096 x 24b] = {ptr2[11:0], ptr1[11:0]}
    output reg                 ptr_sram_ce,
    output reg                 ptr_sram_we,
    output reg  [BLK_W-1:0]    ptr_sram_addr,
    output reg  [2*SLOT_W-1:0] ptr_sram_wdata,
    input  wire [2*SLOT_W-1:0] ptr_sram_rdata,

    // Response & telemetry
    output reg                 rsp_valid,
    output reg  [BLK_W-1:0]    rsp_blk_id,
    output reg  [7:0]          rsp_exp,
    output reg  [1:0]          rsp_tier,
    output reg  [2*SLOT_W-1:0] rsp_ptr_raw,
    output reg                 rsp_alloc_ok,
    output reg                 rsp_is_lookup,
    output reg                 ptr_overflow_err,
    output wire                dirty_dyn_esc,   // 1 if out-of-order P1/P2 slot assignment occurred (persist ptr_sram on evict)
    output reg                 rsp_reclaim_done,
    output reg                 rcu_fence_active,
    output wire                credit_stalled,  // High when inflight_tx_cnt > CREDIT_LIMIT (flushes partial coalescer!)
    output reg  [7:0]          epoch_id,
    output reg  [1:0]          global_tier_cap,
    output reg  [9:0]          inflight_tx_cnt,
    output reg  [SLOT_W:0]     used_p1_slots,
    output reg  [SLOT_W:0]     used_p2_slots
);
    localparam            NUM_BLKS     = (1 << BLK_W);     // 4,096 blocks per working tile
    localparam [SLOT_W:0] MAX_SLOTS    = (1 << SLOT_W);    // 4,096 slots/plane/tile
    localparam [9:0]      CREDIT_LIMIT = MAX_INFLIGHT - 3; // 45 (= 3*W - 3 for W=16; reserves max +3 headroom)

    // O(1) 1-cycle bulk-clearable residency bitmaps prevent stale block resurrection/aliasing after bulk reclaim
    reg [NUM_BLKS-1:0] p1_valid_vec;
    reg [NUM_BLKS-1:0] p2_valid_vec;

    reg [SLOT_W:0]   pend_reclaim_p1;
    reg [SLOT_W:0]   pend_reclaim_p2;
    reg              rcu_armed;
    reg              sram_write_busy;
    reg [BLK_W-1:0]  last_p1_blk;
    reg              has_p1_alloc;
    reg [BLK_W-1:0]  last_p2_blk;
    reg              has_p2_alloc;
    reg              dirty_p1_esc;
    reg              dirty_p2_esc;
    assign dirty_dyn_esc = dirty_p1_esc || dirty_p2_esc;

    // 2-cycle pipeline tracking for true synchronous 1-cycle-read single-port SRAM latency:
    //   posedge T   : controller registers *_sram_ce=1, we=0, addr=blk and rd_s1_v<=1
    //   posedge T+1 : external synchronous SRAM latches addr & updates *_sram_rdata; rd_s2_v<=rd_s1_v
    //   posedge T+2 : controller consumes *_sram_rdata when rd_s2_v==1 and drives rsp_*
    reg             rd_s1_v;
    reg [BLK_W-1:0] rd_s1_blk;
    reg             rd_s1_p1_v;
    reg             rd_s1_p2_v;
    reg             rd_s2_v;
    reg [BLK_W-1:0] rd_s2_blk;
    reg             rd_s2_p1_v;
    reg             rd_s2_p2_v;

    // 2-cycle Read-Modify-Write tracking when upgrading an already-resident block (e.g. T2 -> T3):
    // aligns with exact external synchronous SRAM 1-cycle read latency (rmw_s1 -> rmw_s2) so
    // existing ptr1/ptr2 in ptr_sram is preserved without aliasing or duplicate slot allocation.
    reg             rmw_s1_v;
    reg [BLK_W-1:0] rmw_s1_blk;
    reg [1:0]       rmw_s1_tier;
    reg             rmw_s1_need_p1;
    reg             rmw_s1_need_p2;
    reg             rmw_s2_v;
    reg [BLK_W-1:0] rmw_s2_blk;
    reg [1:0]       rmw_s2_tier;
    reg             rmw_s2_need_p1;
    reg             rmw_s2_need_p2;

    // Registered 1-cycle end-to-end quiescence signal (breaks cross-module timing path)
    reg end_to_end_quiescent_r;

    // Allocation requirement checks respecting existing per-block residency bitmaps
    wire cur_has_p1   = p1_valid_vec[cmd_blk_id];
    wire cur_has_p2   = p2_valid_vec[cmd_blk_id];
    wire esc_need_p1  = (cmd_target_tier >= 2'd2) && !cur_has_p1;
    wire esc_need_p2  = (cmd_target_tier == 2'd3) && !cur_has_p2;
    wire esc_needs_rmw = (cmd_op == 3'b011) && (cur_has_p1 || cur_has_p2);

    // Admission control: block lookups/escalations/bulk cmds under RCU fence; enforce strict
    // MAX_INFLIGHT credit cap including all in-flight directory read stages + pending dispatch;
    // prevent SRAM read-data disturbance & response-port collision across all pipeline stages!
    wire is_lookup_cmd  = (cmd_op == 3'b001) || (cmd_op == 3'b111);
    wire is_imm_rsp_cmd = (cmd_op == 3'b011) || (cmd_op == 3'b100) || (cmd_op == 3'b101)
                       || (cmd_op == 3'b110) || (cmd_op == 3'b111);
    wire [9:0] dir_pipe_res = {8'd0, tx_dispatch_cnt}
                            + (rd_s1_v ? 10'd3 : 10'd0)
                            + (rd_s2_v ? 10'd3 : 10'd0);
    wire [9:0] eff_inflight_tx = inflight_tx_cnt + dir_pipe_res;
    wire credit_high    = (eff_inflight_tx > CREDIT_LIMIT);
    assign credit_stalled = credit_high;
    wire credit_stall   = is_lookup_cmd && credit_high;
    wire write_read_haz = sram_write_busy && ((cmd_op == 3'b001) || esc_needs_rmw);
    wire rsp_port_haz   = ((rd_s1_v || rd_s2_v) && (is_imm_rsp_cmd || (cmd_op == 3'b010)))
                       || rmw_s1_v || rmw_s2_v;
    assign cmd_ready    = !write_read_haz && !rsp_port_haz && !credit_stall && !(rcu_armed && cmd_valid);

    // O(1) per-block reclaim-valid + global tier cap clamp on SRAM lookup response (eliminates bulk-reclaim aliasing)
    wire [1:0]        blk_valid_cap = rd_s2_p1_v ? (rd_s2_p2_v ? 2'd3 : 2'd2) : 2'd1;
    wire [1:0]        eff_tier_cap  = (blk_valid_cap < global_tier_cap) ? blk_valid_cap : global_tier_cap;
    wire [1:0]        eff_read_tier = (tier_sram_rdata > eff_tier_cap) ? eff_tier_cap : tier_sram_rdata;
    wire [SLOT_W-1:0] eff_ptr1      = (eff_read_tier >= 2'd2) ? ptr_sram_rdata[SLOT_W-1:0] : {SLOT_W{1'b0}};
    wire [SLOT_W-1:0] eff_ptr2      = (eff_read_tier == 2'd3) ? ptr_sram_rdata[2*SLOT_W-1:SLOT_W] : {SLOT_W{1'b0}};

    wire has_p1_room = (used_p1_slots < MAX_SLOTS);
    wire has_p2_room = (used_p2_slots < MAX_SLOTS);
    // Allow T0 -> T1 auto-recovery (0 residual pointer slots needed) as well as T2/T3 allocations
    wire esc_can_alloc = (cmd_target_tier >= 2'd1)
                      && (!esc_need_p1 || has_p1_room)
                      && (!esc_need_p2 || has_p2_room);

    // Clamped tier for streaming write-through bypass (3'b111) when residual pools saturate
    wire [1:0] s111_tier = (cmd_target_tier == 2'd3)
                         ? (has_p1_room ? (has_p2_room ? 2'd3 : 2'd2) : 2'd1)
                         : ((cmd_target_tier == 2'd2) ? (has_p1_room ? 2'd2 : 2'd1) : cmd_target_tier);

    // Resolved pointers at rmw_s2 (when external synchronous SRAM presents valid ptr_sram_rdata)
    wire [SLOT_W-1:0] rmw_ptr1 = rmw_s2_need_p1 ? used_p1_slots[SLOT_W-1:0]
                               : ((rmw_s2_tier >= 2'd2) ? ptr_sram_rdata[SLOT_W-1:0] : {SLOT_W{1'b0}});
    wire [SLOT_W-1:0] rmw_ptr2 = rmw_s2_need_p2 ? used_p2_slots[SLOT_W-1:0]
                               : ((rmw_s2_tier == 2'd3) ? ptr_sram_rdata[2*SLOT_W-1:SLOT_W] : {SLOT_W{1'b0}});

    // Exact 10-bit slice conservation arithmetic (+0..3, -0..1, clamped >=0)
    wire [9:0] cnt_plus = inflight_tx_cnt + {8'd0, tx_dispatch_cnt};
    wire [9:0] cnt_next = (tx_commit_dec && (cnt_plus > 10'd0)) ? (cnt_plus - 10'd1) : cnt_plus;

    wire live_quiescent = (inflight_tx_cnt == 10'd0)
                       && (tx_dispatch_cnt == 2'd0)
                       && !rd_s1_v && !rd_s2_v
                       && !rmw_s1_v && !rmw_s2_v
                       && coal_empty
                       && hbm_pending_zero
                       && wave_inflight_zero;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            exp_sram_ce            <= 1'b0; exp_sram_we  <= 1'b0; exp_sram_addr  <= 0; exp_sram_wdata  <= 0;
            tier_sram_ce           <= 1'b0; tier_sram_we <= 1'b0; tier_sram_addr <= 0; tier_sram_wdata <= 0;
            ptr_sram_ce            <= 1'b0; ptr_sram_we  <= 1'b0; ptr_sram_addr  <= 0; ptr_sram_wdata  <= 0;
            used_p1_slots          <= 0;
            used_p2_slots          <= 0;
            pend_reclaim_p1        <= 0;
            pend_reclaim_p2        <= 0;
            rcu_armed              <= 1'b0;
            rcu_fence_active       <= 1'b0;
            sram_write_busy        <= 1'b0;
            last_p1_blk            <= 0;
            has_p1_alloc           <= 1'b0;
            last_p2_blk            <= 0;
            has_p2_alloc           <= 1'b0;
            dirty_p1_esc           <= 1'b0;
            dirty_p2_esc           <= 1'b0;
            rd_s1_v                <= 1'b0;
            rd_s1_blk              <= 0;
            rd_s1_p1_v             <= 1'b0;
            rd_s1_p2_v             <= 1'b0;
            rd_s2_v                <= 1'b0;
            rd_s2_blk              <= 0;
            rd_s2_p1_v             <= 1'b0;
            rd_s2_p2_v             <= 1'b0;
            rmw_s1_v               <= 1'b0;
            rmw_s1_blk             <= 0;
            rmw_s1_tier            <= 2'd0;
            rmw_s1_need_p1         <= 1'b0;
            rmw_s1_need_p2         <= 1'b0;
            rmw_s2_v               <= 1'b0;
            rmw_s2_blk             <= 0;
            rmw_s2_tier            <= 2'd0;
            rmw_s2_need_p1         <= 1'b0;
            rmw_s2_need_p2         <= 1'b0;
            p1_valid_vec           <= {NUM_BLKS{1'b0}};
            p2_valid_vec           <= {NUM_BLKS{1'b0}};
            rsp_valid              <= 1'b0;
            rsp_blk_id             <= 0;
            rsp_exp                <= 0;
            rsp_tier               <= 2'd0;
            rsp_ptr_raw            <= 0;
            rsp_alloc_ok           <= 1'b0;
            rsp_is_lookup          <= 1'b0;
            ptr_overflow_err       <= 1'b0;
            rsp_reclaim_done       <= 1'b0;
            epoch_id               <= 8'd0;
            global_tier_cap        <= 2'd3;
            inflight_tx_cnt        <= 10'd0;
            end_to_end_quiescent_r <= 1'b0;
        end else begin
            exp_sram_ce      <= 1'b0; exp_sram_we  <= 1'b0;
            tier_sram_ce     <= 1'b0; tier_sram_we <= 1'b0;
            ptr_sram_ce      <= 1'b0; ptr_sram_we  <= 1'b0;
            rd_s1_v          <= 1'b0;
            rd_s2_v          <= rd_s1_v;
            rd_s2_blk        <= rd_s1_blk;
            rd_s2_p1_v       <= rd_s1_p1_v;
            rd_s2_p2_v       <= rd_s1_p2_v;
            rmw_s1_v         <= 1'b0;
            rmw_s2_v         <= rmw_s1_v;
            rmw_s2_blk       <= rmw_s1_blk;
            rmw_s2_tier      <= rmw_s1_tier;
            rmw_s2_need_p1   <= rmw_s1_need_p1;
            rmw_s2_need_p2   <= rmw_s1_need_p2;
            sram_write_busy  <= 1'b0;
            rsp_valid        <= 1'b0;
            rsp_alloc_ok     <= 1'b0;
            rsp_is_lookup    <= 1'b0;
            ptr_overflow_err <= 1'b0;
            rsp_reclaim_done <= 1'b0;

            end_to_end_quiescent_r <= live_quiescent;
            inflight_tx_cnt        <= cnt_next;
            rcu_fence_active       <= rcu_armed;

            // Deferred zero-copy physical release ONLY when registered AND live quiescence hold
            if (rcu_armed && end_to_end_quiescent_r && live_quiescent) begin
                if (pend_reclaim_p1 != 0) begin
                    used_p1_slots <= 0;
                    dirty_p1_esc  <= 1'b0;
                    has_p1_alloc  <= 1'b0;
                    last_p1_blk   <= 0;
                end
                if (pend_reclaim_p2 != 0) begin
                    used_p2_slots <= 0;
                    dirty_p2_esc  <= 1'b0;
                    has_p2_alloc  <= 1'b0;
                    last_p2_blk   <= 0;
                end
                pend_reclaim_p1  <= 0;
                pend_reclaim_p2  <= 0;
                rcu_armed        <= 1'b0;
                rcu_fence_active <= 1'b0;
                rsp_reclaim_done <= 1'b1;
            end

            // Deliver synchronous SRAM lookup response at rd_s2 with O(1) reclaim-valid + tier cap clamp
            if (rd_s2_v) begin
                rsp_valid     <= 1'b1;
                rsp_blk_id    <= rd_s2_blk;
                rsp_exp       <= exp_sram_rdata;
                rsp_tier      <= eff_read_tier;
                rsp_ptr_raw   <= {eff_ptr2, eff_ptr1};
                rsp_alloc_ok  <= 1'b0;
                rsp_is_lookup <= 1'b1;
            end

            // Complete RMW upgrade at rmw_s2 (when external synchronous SRAM presents valid ptr_sram_rdata)
            if (rmw_s2_v) begin
                if (rmw_s2_need_p1) begin
                    used_p1_slots <= used_p1_slots + 1'b1;
                    if (has_p1_alloc && (rmw_s2_blk <= last_p1_blk))
                        dirty_p1_esc <= 1'b1;
                    last_p1_blk  <= rmw_s2_blk;
                    has_p1_alloc <= 1'b1;
                end
                if (rmw_s2_need_p2) begin
                    used_p2_slots <= used_p2_slots + 1'b1;
                    if (has_p2_alloc && (rmw_s2_blk <= last_p2_blk))
                        dirty_p2_esc <= 1'b1;
                    last_p2_blk  <= rmw_s2_blk;
                    has_p2_alloc <= 1'b1;
                end
                tier_sram_ce    <= 1'b1; tier_sram_we <= 1'b1; tier_sram_addr <= rmw_s2_blk; tier_sram_wdata <= rmw_s2_tier;
                ptr_sram_ce     <= 1'b1; ptr_sram_we  <= 1'b1; ptr_sram_addr  <= rmw_s2_blk;
                ptr_sram_wdata  <= {rmw_ptr2, rmw_ptr1};
                p1_valid_vec[rmw_s2_blk] <= (rmw_s2_tier >= 2'd2);
                p2_valid_vec[rmw_s2_blk] <= (rmw_s2_tier == 2'd3);
                global_tier_cap <= 2'd3;
                sram_write_busy <= 1'b1;
                rsp_valid       <= 1'b1;
                rsp_blk_id      <= rmw_s2_blk;
                rsp_exp         <= 8'd0;
                rsp_tier        <= rmw_s2_tier;
                rsp_ptr_raw     <= {rmw_ptr2, rmw_ptr1};
                rsp_alloc_ok    <= 1'b1;
                rsp_is_lookup   <= 1'b0;
            end

            if (cmd_valid && cmd_ready) begin
                case (cmd_op)
                    3'b001: begin // LOOKUP (3 parallel single-port synchronous SRAM reads)
                        exp_sram_ce    <= 1'b1; exp_sram_addr  <= cmd_blk_id;
                        tier_sram_ce   <= 1'b1; tier_sram_addr <= cmd_blk_id;
                        ptr_sram_ce    <= 1'b1; ptr_sram_addr  <= cmd_blk_id;
                        rd_s1_v        <= 1'b1;
                        rd_s1_blk      <= cmd_blk_id;
                        rd_s1_p1_v     <= p1_valid_vec[cmd_blk_id];
                        rd_s1_p2_v     <= p2_valid_vec[cmd_blk_id];
                    end
                    3'b010: begin // INIT_EXP (single-port write; asserts 1-cycle sram_write_busy)
                        exp_sram_ce     <= 1'b1; exp_sram_we  <= 1'b1; exp_sram_addr  <= cmd_blk_id; exp_sram_wdata  <= cmd_exp_in;
                        tier_sram_ce    <= 1'b1; tier_sram_we <= 1'b1; tier_sram_addr <= cmd_blk_id; tier_sram_wdata <= (cmd_target_tier == 2'd0) ? 2'd0 : 2'd1;
                        p1_valid_vec[cmd_blk_id] <= 1'b0;
                        p2_valid_vec[cmd_blk_id] <= 1'b0;
                        global_tier_cap <= 2'd3;
                        sram_write_busy <= 1'b1;
                    end
                    3'b011: begin // ESCALATE_ALLOC (supports T0->T1 recovery + dense 12-bit P1/P2 compaction)
                        if (esc_can_alloc) begin
                            if (cur_has_p1 || cur_has_p2) begin
                                // Block already holds a valid P1/P2 slot: read existing ptr_sram to preserve it!
                                ptr_sram_ce    <= 1'b1;
                                ptr_sram_we    <= 1'b0;
                                ptr_sram_addr  <= cmd_blk_id;
                                rmw_s1_v       <= 1'b1;
                                rmw_s1_blk     <= cmd_blk_id;
                                rmw_s1_tier    <= cmd_target_tier;
                                rmw_s1_need_p1 <= esc_need_p1;
                                rmw_s1_need_p2 <= esc_need_p2;
                            end else begin
                                if (esc_need_p1) begin
                                    used_p1_slots <= used_p1_slots + 1'b1;
                                    if (has_p1_alloc && (cmd_blk_id <= last_p1_blk))
                                        dirty_p1_esc <= 1'b1;
                                    last_p1_blk  <= cmd_blk_id;
                                    has_p1_alloc <= 1'b1;
                                end
                                if (esc_need_p2) begin
                                    used_p2_slots <= used_p2_slots + 1'b1;
                                    if (has_p2_alloc && (cmd_blk_id <= last_p2_blk))
                                        dirty_p2_esc <= 1'b1;
                                    last_p2_blk  <= cmd_blk_id;
                                    has_p2_alloc <= 1'b1;
                                end
                                tier_sram_ce    <= 1'b1; tier_sram_we <= 1'b1; tier_sram_addr <= cmd_blk_id; tier_sram_wdata <= cmd_target_tier;
                                ptr_sram_ce     <= 1'b1; ptr_sram_we  <= 1'b1; ptr_sram_addr  <= cmd_blk_id;
                                ptr_sram_wdata  <= {(cmd_target_tier == 2'd3) ? used_p2_slots[SLOT_W-1:0] : {SLOT_W{1'b0}},
                                                    (cmd_target_tier >= 2'd2) ? used_p1_slots[SLOT_W-1:0] : {SLOT_W{1'b0}}};
                                p1_valid_vec[cmd_blk_id] <= (cmd_target_tier >= 2'd2);
                                p2_valid_vec[cmd_blk_id] <= (cmd_target_tier == 2'd3);
                                global_tier_cap <= 2'd3;
                                sram_write_busy <= 1'b1;
                                rsp_valid       <= 1'b1;
                                rsp_blk_id      <= cmd_blk_id;
                                rsp_exp         <= 8'd0;
                                rsp_tier        <= cmd_target_tier;
                                rsp_ptr_raw     <= {(cmd_target_tier == 2'd3) ? used_p2_slots[SLOT_W-1:0] : {SLOT_W{1'b0}},
                                                    (cmd_target_tier >= 2'd2) ? used_p1_slots[SLOT_W-1:0] : {SLOT_W{1'b0}}};
                                rsp_alloc_ok    <= 1'b1;
                                rsp_is_lookup   <= 1'b0;
                            end
                        end else begin
                            // Cleanly zero response payload on allocation failure (zero stale-pointer leak!)
                            rsp_valid        <= 1'b1;
                            rsp_blk_id       <= cmd_blk_id;
                            rsp_exp          <= 8'd0;
                            rsp_tier         <= 2'd0;
                            rsp_ptr_raw      <= {(2*SLOT_W){1'b0}};
                            rsp_alloc_ok     <= 1'b0;
                            rsp_is_lookup    <= 1'b0;
                            ptr_overflow_err <= 1'b1;
                        end
                    end
                    3'b100: begin // DOWNGRADE / SET_TIER_DOWN (updates tier_sram + clears released residency bits)
                        tier_sram_ce    <= 1'b1; tier_sram_we <= 1'b1; tier_sram_addr <= cmd_blk_id; tier_sram_wdata <= cmd_target_tier;
                        if (cmd_target_tier <= 2'd2) begin
                            if (p2_valid_vec[cmd_blk_id]) dirty_p2_esc <= 1'b1;
                            p2_valid_vec[cmd_blk_id] <= 1'b0;
                        end
                        if (cmd_target_tier <= 2'd1) begin
                            if (p1_valid_vec[cmd_blk_id]) dirty_p1_esc <= 1'b1;
                            p1_valid_vec[cmd_blk_id] <= 1'b0;
                        end
                        epoch_id        <= epoch_id + 8'd1;
                        sram_write_busy <= 1'b1;
                        rsp_valid       <= 1'b1;
                        rsp_blk_id      <= cmd_blk_id;
                        rsp_exp         <= 8'd0;
                        rsp_tier        <= cmd_target_tier;
                        rsp_ptr_raw     <= {(2*SLOT_W){1'b0}};
                        rsp_alloc_ok    <= 1'b0;
                        rsp_is_lookup   <= 1'b0;
                    end
                    3'b101: begin // O(1) BULK RECLAIM P2 (arms RCU fence; invalidates all P2 entries in 1 cycle)
                        p2_valid_vec     <= {NUM_BLKS{1'b0}};
                        global_tier_cap  <= (global_tier_cap > 2'd2) ? 2'd2 : global_tier_cap;
                        pend_reclaim_p2  <= used_p2_slots;
                        rcu_armed        <= 1'b1;
                        rcu_fence_active <= 1'b1;
                        epoch_id         <= epoch_id + 8'd1;
                    end
                    3'b110: begin // O(1) BULK RECLAIM P1+P2 (arms RCU fence; invalidates all P1+P2 entries in 1 cycle)
                        p1_valid_vec     <= {NUM_BLKS{1'b0}};
                        p2_valid_vec     <= {NUM_BLKS{1'b0}};
                        global_tier_cap  <= 2'd1;
                        pend_reclaim_p1  <= used_p1_slots;
                        pend_reclaim_p2  <= used_p2_slots;
                        rcu_armed        <= 1'b1;
                        rcu_fence_active <= 1'b1;
                        epoch_id         <= epoch_id + 8'd1;
                    end
                    3'b111: begin // INIT_STREAM_BYPASS: 1-entry/cyc cold write-through (writes SRAM + emits lookup)
                        exp_sram_ce     <= 1'b1; exp_sram_we  <= 1'b1; exp_sram_addr  <= cmd_blk_id; exp_sram_wdata  <= cmd_exp_in;
                        tier_sram_ce    <= 1'b1; tier_sram_we <= 1'b1; tier_sram_addr <= cmd_blk_id; tier_sram_wdata <= s111_tier;
                        ptr_sram_ce     <= 1'b1; ptr_sram_we  <= 1'b1; ptr_sram_addr  <= cmd_blk_id;
                        ptr_sram_wdata  <= {(s111_tier == 2'd3) ? used_p2_slots[SLOT_W-1:0] : {SLOT_W{1'b0}},
                                            (s111_tier >= 2'd2) ? used_p1_slots[SLOT_W-1:0] : {SLOT_W{1'b0}}};
                        if (s111_tier >= 2'd2) begin
                            used_p1_slots <= used_p1_slots + 1'b1;
                            if (has_p1_alloc && (cmd_blk_id <= last_p1_blk))
                                dirty_p1_esc <= 1'b1;
                            last_p1_blk  <= cmd_blk_id;
                            has_p1_alloc <= 1'b1;
                        end
                        if (s111_tier == 2'd3) begin
                            used_p2_slots <= used_p2_slots + 1'b1;
                            if (has_p2_alloc && (cmd_blk_id <= last_p2_blk))
                                dirty_p2_esc <= 1'b1;
                            last_p2_blk  <= cmd_blk_id;
                            has_p2_alloc <= 1'b1;
                        end
                        if (s111_tier < cmd_target_tier) ptr_overflow_err <= 1'b1;
                        p1_valid_vec[cmd_blk_id] <= (s111_tier >= 2'd2);
                        p2_valid_vec[cmd_blk_id] <= (s111_tier == 2'd3);
                        global_tier_cap <= 2'd3;
                        sram_write_busy <= 1'b1;
                        // Simultaneous write-through bypass to coalescer + wave scheduler (0 extra SRAM ports!)
                        rsp_valid       <= 1'b1;
                        rsp_blk_id      <= cmd_blk_id;
                        rsp_exp         <= cmd_exp_in;
                        rsp_tier        <= s111_tier;
                        rsp_ptr_raw     <= {(s111_tier == 2'd3) ? used_p2_slots[SLOT_W-1:0] : {SLOT_W{1'b0}},
                                            (s111_tier >= 2'd2) ? used_p1_slots[SLOT_W-1:0] : {SLOT_W{1'b0}}};
                        rsp_alloc_ok    <= 1'b0;
                        rsp_is_lookup   <= 1'b1; // Marks as dispatchable lookup response
                    end
                    default: ;
                endcase
            end
        end
    end
endmodule
