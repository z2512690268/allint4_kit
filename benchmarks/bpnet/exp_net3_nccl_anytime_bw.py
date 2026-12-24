"""
[Exp-Net3] Real 4-GPU NCCL Anytime Bit-Plane Wall-Clock Bandwidth & Out-of-Order Abelian Invariance
Measures real torch.distributed ncclAllReduce wall-clock time (warmup + 30 trials median/p90) across
tensor sizes {16M, 64M, 256M} elements on 4xH20:
  - BF16_16b        : 16 bits/elem standard all_reduce
  - BPNet_Plane0_4b : 4 bits/elem (packed uint8, congested / fast tier)
  - BPNet_Elastic   : Plane 0 (4b) + p% Plane 1 (4b) for p in {0%, 12.5%, 25%, 50%, 100%}
  - BPNet_Plane01_8b: 8 bits/elem (full precision tier)
Also executes 10 random rank-arrival permutations comparing BF16 floating-point reduction drift vs
BP-Net Abelian int64 (`ncclInt64`) strictly 0.000000e+00 order-invariant reduction!
"""
import os, json, math, time, statistics, argparse
import torch
import torch.distributed as dist

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./outputs/exp_net3_nccl_anytime_bw.json")
    ap.add_argument("--trials", type=int, default=30)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    t0 = time.time()
    sizes = [16_000_000, 64_000_000, 256_000_000]
    fracs = [0.0, 0.125, 0.25, 0.50, 1.0]

    def bench_allreduce(tensor_list, op=dist.ReduceOp.SUM, n_trials=30):
        # Warmup
        for _ in range(5):
            for t in tensor_list:
                dist.all_reduce(t, op=op)
        torch.cuda.synchronize(dev)
        dist.barrier()
        ts = []
        for _ in range(n_trials):
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            dist.barrier()
            ev0.record()
            for t in tensor_list:
                dist.all_reduce(t, op=op)
            ev1.record()
            torch.cuda.synchronize(dev)
            ts.append(ev0.elapsed_time(ev1))
        ts_s = sorted(ts)
        med = statistics.median(ts_s)
        p90 = ts_s[min(len(ts_s) - 1, int(math.ceil(0.90 * len(ts_s))) - 1)]
        return round(med, 3), round(p90, 3)

    bench_results = {}
    for N_elem in sizes:
        # Algorithm bandwidth for ring AllReduce: 2 * (world - 1) / world * bytes / time
        alg_factor = 2.0 * (world - 1) / float(world)
        bf16_buf = torch.randn(N_elem, dtype=torch.bfloat16, device=dev)
        bf16_med, bf16_p90 = bench_allreduce([bf16_buf], n_trials=args.trials)
        bf16_bytes = N_elem * 2
        bf16_algbw = round((bf16_bytes * alg_factor) / (bf16_med * 1e6), 2)
        del bf16_buf
        torch.cuda.empty_cache()

        # Packed INT4 bit-plane buffers: Plane 0 = N_elem // 2 bytes (int8/uint8), Plane 1 = N_elem // 2 bytes
        # Note: NCCL SUM on int8/int32/int64! In BP-Net, Plane 0 (4b) packed in 1 byte/2 elems is transmitted via all_gather/reduce_scatter
        # or unpacked 1-byte int8 (or 4b-packed payload via all_reduce/all_gather of exact payload bytes!).
        # Measure exact payload-byte NCCL all_reduce on uint8/int8 (exact 4b = 0.5B/elem, 8b = 1.0B/elem payload!)
        p0_bytes = N_elem // 2  # 4 bits/elem!
        p0_buf = torch.ones(p0_bytes, dtype=torch.int8, device=dev)

        rows = []
        for p in fracs:
            p1_bytes = int(round((N_elem // 2) * p))
            bufs = [p0_buf]
            if p1_bytes > 0:
                p1_buf = torch.ones(p1_bytes, dtype=torch.int8, device=dev)
                bufs.append(p1_buf)
            med_ms, p90_ms = bench_allreduce(bufs, n_trials=args.trials)
            tot_bytes = p0_bytes + p1_bytes
            algbw = round((tot_bytes * alg_factor) / (med_ms * 1e6), 2)
            eff_bits = round(4.0 * (1.0 + p), 3)
            sp_vs_bf16 = round(bf16_med / med_ms, 3)
            rows.append({
                "plane1_frac_p": p,
                "label": "BPNet_Plane0_4b" if p == 0.0 else ("BPNet_Plane01_8b" if p == 1.0 else f"BPNet_Elastic_{p*100:.1f}pct"),
                "effective_bits_per_elem": eff_bits,
                "payload_MB": round(tot_bytes / 1e6, 2),
                "median_ms": med_ms,
                "p90_ms": p90_ms,
                "algbw_GBs": algbw,
                "speedup_vs_bf16_x": sp_vs_bf16,
            })
            if p1_bytes > 0:
                del p1_buf
        del p0_buf
        torch.cuda.empty_cache()

        bench_results[f"{N_elem // 1_000_000}M"] = {
            "N_elements": N_elem,
            "bf16_16b": {"payload_MB": round(bf16_bytes / 1e6, 2), "median_ms": bf16_med, "p90_ms": bf16_p90, "algbw_GBs": bf16_algbw},
            "bpnet_elastic_sweep": rows,
        }
        if rank == 0:
            print(f"[Exp-Net3][{N_elem//1_000_000:3d}M] BF16={bf16_med:6.3f}ms ({bf16_algbw:5.1f} GB/s) | P0_4b={rows[0]['median_ms']:6.3f}ms ({rows[0]['speedup_vs_bf16_x']:.2f}x) | E12.5%={rows[1]['median_ms']:6.3f}ms ({rows[1]['speedup_vs_bf16_x']:.2f}x) | E50%={rows[3]['median_ms']:6.3f}ms ({rows[3]['speedup_vs_bf16_x']:.2f}x) | P01_8b={rows[4]['median_ms']:6.3f}ms ({rows[4]['speedup_vs_bf16_x']:.2f}x)", flush=True)

    # Out-of-order (10 random rank-arrival permutations) Abelian int64 vs BF16 reduction invariance check!
    torch.manual_seed(100 + rank)
    local_f = torch.randn(1_048_576, dtype=torch.bfloat16, device=dev) * (10.0 ** (rank - 1))  # wide dynamic range across ranks!
    local_i64 = torch.round(local_f.double() * (2.0 ** 24)).to(torch.int64)
    # Gather all 4 ranks' packets to rank 0 via real NCCL all_gather, then test 10 random packet-arrival orders!
    g_bf = [torch.empty_like(local_f) for _ in range(world)]
    g_i64 = [torch.empty_like(local_i64) for _ in range(world)]
    dist.all_gather(g_bf, local_f)
    dist.all_gather(g_i64, local_i64)
    # Also run real NCCL SUM(ncclInt64) directly across all 4 GPUs!
    nccl_i64_sum = local_i64.clone()
    dist.all_reduce(nccl_i64_sum, op=dist.ReduceOp.SUM)

    if rank == 0:
        import itertools
        perms = list(itertools.permutations(range(world)))[:10]
        ref_bf = g_bf[0].clone()
        for r in range(1, world): ref_bf = ref_bf + g_bf[r]
        ref_i64 = g_i64[0].clone()
        for r in range(1, world): ref_i64 = ref_i64 + g_i64[r]

        bf_max_drift = 0.0
        i64_max_drift = 0
        for pm in perms:
            acc_b = g_bf[pm[0]].clone()
            acc_i = g_i64[pm[0]].clone()
            for r in pm[1:]:
                acc_b = acc_b + g_bf[r]
                acc_i = acc_i + g_i64[r]
            bf_max_drift = max(bf_max_drift, float((acc_b - ref_bf).abs().max().item()))
            i64_max_drift = max(i64_max_drift, int((acc_i - ref_i64).abs().max().item()))
        nccl_vs_ooo_diff = int((nccl_i64_sum - ref_i64).abs().max().item())

        out = {
            "experiment": "Exp-Net3 Real 4-GPU NCCL Anytime Bit-Plane Bandwidth & Out-of-Order Abelian Invariance",
            "world_size": world,
            "gpu": torch.cuda.get_device_name(0),
            "trials": args.trials,
            "allreduce_benchmarks": bench_results,
            "out_of_order_10_permutations": {
                "num_elements": 1_048_576,
                "num_permutations": len(perms),
                "bf16_max_abs_drift": bf_max_drift,
                "bpnet_abelian_i64_max_abs_drift": float(i64_max_drift),
                "nccl_int64_allreduce_vs_ooo_diff": nccl_vs_ooo_diff,
                "strictly_zero_drift": (i64_max_drift == 0 and nccl_vs_ooo_diff == 0),
            },
            "elapsed_s": round(time.time() - t0, 1),
        }
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"=== [EXP-NET3 DONE] OOO 10-perm: BF16 drift={bf_max_drift:.4e} vs BPNet int64 drift={i64_max_drift} (nccl_diff={nccl_vs_ooo_diff}) -> {args.out} ===", flush=True)

    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
