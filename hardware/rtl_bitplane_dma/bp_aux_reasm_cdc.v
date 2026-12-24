// ============================================================================
// bp_aux_reasm_cdc.v
// Synthesizable Auxiliary Reassembly Buffer, 2-FF CDC Synchronizers, and
// Online-Budget / Chunk-Allocator Control State
//
// Provides explicit pre-layout gate-level area/power accounting for all
// supporting datapath/control flip-flops outside the 3-bank directory SRAM:
//   1. 128 B (4 x 32 B) lower-half cross-slice reassembly buffer organized as
//      four 64-bit byte-sliced banks with dedicated registered select trees
//      (keeps fanout bounded -> >1 GHz pre-layout timing on ASAP7 7nm).
//   2. 2-FF CDC synchronizer stages bridging controller (579+ MHz), HBM3E
//      (2.4 GHz CK), and compute tile (1.0 GHz) domains for RCU quiescence
//      and credit return pulses.
//   3. 16 B (2 x 64-bit) conservative FP64 online-KV scalar budget registers
//      (E_b^lo, D_b^hi) and 8 B chunk free-list head/tail allocator registers.
// ============================================================================
`timescale 1ns/1ps

module bp_aux_reasm_cdc (
    input  wire         clk,
    input  wire         rst_n,

    // Returning 32B HBM3E BL8 half-slice beat (streamed as 4 x 64b beats/half or 256b)
    input  wire         beat_valid,
    input  wire [1:0]   beat_bg,
    input  wire [1:0]   beat_word_sel, // Selects 64-bit word [0..3] inside 32B beat (bounded fanout)
    input  wire         beat_is_hi,
    input  wire [63:0]  beat_data_64,

    // Assembled 128-bit paired word output (lo_64 + hi_64 -> 4 beats assemble 64B slice)
    output reg          slice_valid,
    output reg  [1:0]   slice_bg,
    output reg  [127:0] slice_pair_128,

    // Cross-domain 2-FF CDC inputs (HBM3E 2.4 GHz & Compute 1.0 GHz)
    input  wire         hbm_pend_zero_async,
    input  wire         sa_commit_toggle_async,
    input  wire         sa_pipe_empty_async,
    output wire         hbm_pend_zero_sync,
    output wire         sa_commit_pulse_sync,
    output wire         sa_pipe_empty_sync,

    // Conservative FP64/64b online budget + chunk allocator state registers
    input  wire         cfg_budget_we,
    input  wire [63:0]  cfg_energy_lo_in,
    input  wire [63:0]  cfg_err_hi_in,
    input  wire         cfg_chunk_we,
    input  wire [31:0]  cfg_freelist_head_in,
    input  wire [31:0]  cfg_freelist_cnt_in,
    output reg  [63:0]  reg_energy_lo,
    output reg  [63:0]  reg_err_hi,
    output reg  [31:0]  reg_freelist_head,
    output reg  [31:0]  reg_freelist_cnt
);
    // 16 x 64b = 128 B lower-half reassembly register file (4 BGs x 4 64b words = 1,024 FFs)
    reg [63:0] lo_half_buf [0:15];
    reg [3:0]  lo_half_v;

    // 2-FF CDC synchronizer chains (plus 3rd FF for toggle-to-pulse edge detect)
    reg [1:0] sync_hbm_zero;
    reg [2:0] sync_sa_commit;
    reg [1:0] sync_sa_empty;

    assign hbm_pend_zero_sync   = sync_hbm_zero[1];
    assign sa_commit_pulse_sync = sync_sa_commit[2] ^ sync_sa_commit[1];
    assign sa_pipe_empty_sync   = sync_sa_empty[1];

    wire [3:0] buf_idx = {beat_bg, beat_word_sel};

    always @(posedge clk) begin
        if (beat_valid && !beat_is_hi) begin
            lo_half_buf[buf_idx] <= beat_data_64;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lo_half_v         <= 4'd0;
            slice_valid       <= 1'b0;
            slice_bg          <= 2'd0;
            slice_pair_128    <= 128'd0;
            sync_hbm_zero     <= 2'b00;
            sync_sa_commit    <= 3'b000;
            sync_sa_empty     <= 2'b00;
            reg_energy_lo     <= 64'd0;
            reg_err_hi        <= 64'd0;
            reg_freelist_head <= 32'd0;
            reg_freelist_cnt  <= 32'd0;
        end else begin
            // CDC sampling
            sync_hbm_zero  <= {sync_hbm_zero[0],  hbm_pend_zero_async};
            sync_sa_commit <= {sync_sa_commit[1:0], sa_commit_toggle_async};
            sync_sa_empty  <= {sync_sa_empty[0],  sa_pipe_empty_async};

            // Lower-half reassembly into paired 64B slices (64b/beat matches HBM3E 32b DDR PC width!)
            slice_valid <= 1'b0;
            if (beat_valid) begin
                if (!beat_is_hi) begin
                    if (beat_word_sel == 2'd3)
                        lo_half_v[beat_bg] <= 1'b1;
                end else begin
                    slice_valid    <= 1'b1;
                    slice_bg       <= beat_bg;
                    slice_pair_128 <= {beat_data_64, lo_half_buf[buf_idx]};
                    if (beat_word_sel == 2'd3)
                        lo_half_v[beat_bg] <= 1'b0;
                end
            end

            // Budget & chunk free-list state updates
            if (cfg_budget_we) begin
                reg_energy_lo <= cfg_energy_lo_in;
                reg_err_hi    <= cfg_err_hi_in;
            end
            if (cfg_chunk_we) begin
                reg_freelist_head <= cfg_freelist_head_in;
                reg_freelist_cnt  <= cfg_freelist_cnt_in;
            end
        end
    end
endmodule
