#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

# Auto-select Python interpreter (respects $PYTHON, else local .venv, else python3)
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$DIR/.venv/bin/python" ]]; then
  PY="$DIR/.venv/bin/python"
else
  PY="python3"
fi

has_pkg() { "$PY" -c "import $1" >/dev/null 2>&1; }

cmd="${1:-list}"
if [[ $# -gt 0 ]]; then
  shift
fi
case "$cmd" in
  list|-h|--help)
    printf '%s\n' \
      '========================================================================' \
      '  AllINT4 One-Click Reproduction Suite (github.com/z2512690268/allint4_kit)' \
      '  Live Demo: https://z2512690268.github.io/allint4-live-demo/' \
      '========================================================================' \
      'Usage: ./reproduce.sh <target> [args...]   (override interpreter via PYTHON=/path/to/python)' \
      '' \
      '[Zero-Dependency Pure Python Stdlib — Works Immediately on Any Bare Laptop]' \
      '  stdlib-tests  Run 100% zero-dependency stdlib suites (Core + Comm + DMA + ZKML + Type + NPU + VR)' \
      '  all-cpu-tests Run ALL CPU suites (stdlib + automatically runs 11 NumPy HPC tests if NumPy is installed)' \
      '  core-5tracks  Run standalone self-tests for all 5 core modules (KV, PET, FP64-IR, RTL, Q32)' \
      '  v2-tests      Run 3-pillar bootstrap + 5-track core unit tests + Radix-16 codec' \
      '  cpu-sim       Run audited Pure-INT4 Space-Time Chip Simulator (N=17 & 20/20 physics)' \
      '  archive-query Show summary of all 196 sanitized raw benchmark JSONs in data/archive/' \
      '  web-demo      Launch local 100% offline 3-Tab Interactive Web Demo (port 8765)' \
      '' \
      '[PyTorch / safetensors / transformers / CUDA / DomAccel Modules]' \
      '  v22-tests     Run dynamic multi-slice INT4 + E8M0 OrthFisher + UCMC-Omega v2 + exact FP64 tests (pip install -r requirements-core.txt)' \
      '  v2-exact-test Verify Radix-16 bijective exact codec (all 65,536 BF16 bit patterns; requires torch + safetensors)' \
      '  infer-verify  Run full-stack pure-INT4 inference verification suite (pass --ckpt <DIR> [...]; requires torch + safetensors + transformers)' \
      '' \
      '[CUDA GPU Benchmarks (parameterized scripts forward extra flags; run with no args to view usage)]' \
      '  gpu-smoke     30-second CUDA GPU smoke test across Training + HPC + KKT (3/3 PASS)' \
      '  demo-a        Reproduce Demo A: Exp-S3 Pure-INT4 Embodied World Flip (98.0% vs 0.7%)' \
      '  demo-b        Reproduce Demo B: Exp-S1 Elastic 4.5b<->8.06b (--arm/--out; needs local GSM8K JSONL + HF model) & T5 GRPO (--t5-only; needs GSM8K + ./train/)' \
      '  demo-c        Reproduce Demo C: HPC-4 1024-Body Chaos (--mode/--shards/--out) & HPC-6/7/8 (--hpc678)' \
      '  train         Reproduce T2 Full-Stack INT4 Training (--mode/--out; needs local GSM8K JSONL + HF model) & G1 Zero-Magic KKT (--g1 --model/--tag/--out)' \
      '  hpc           Reproduce HPC-1 Super-FP64 DGEMM (--platform/--out), HPC-2 LU-IR (--hpc2), HPC-5 Math (--hpc5)'
    ;;
  stdlib-tests)
    "$PY" -m unittest \
      tests/test_auto_bootstrap.py \
      tests/test_core_5tracks.py \
      tests/test_bitplane_comm.py \
      tests/test_bitplane_dma.py \
      tests/test_zerofloat_zkml.py \
      tests/test_precision_type_checker.py \
      tests/test_ucmc_silicon.py \
      tests/test_bitplane_vr.py \
      tests/test_pure_int_lib_and_rls.py \
      tests/test_moe_bitplane_l3.py -v
    "$PY" tests/test_bitplane_3dgs.py
    "$PY" allint4/experimental/universal_radix16_multimodal_proto.py --mode codec-test
    ;;
  all-cpu-tests)
    "$PY" -m unittest \
      tests/test_auto_bootstrap.py \
      tests/test_core_5tracks.py \
      tests/test_bitplane_comm.py \
      tests/test_bitplane_dma.py \
      tests/test_zerofloat_zkml.py \
      tests/test_precision_type_checker.py \
      tests/test_ucmc_silicon.py \
      tests/test_bitplane_vr.py \
      tests/test_pure_int_lib_and_rls.py \
      tests/test_moe_bitplane_l3.py -v
    "$PY" tests/test_bitplane_3dgs.py
    "$PY" allint4/experimental/universal_radix16_multimodal_proto.py --mode codec-test
    if has_pkg numpy; then
      "$PY" -m unittest tests/test_allint4_hpc.py -v
    else
      echo ""
      echo "[INFO] Pure stdlib suites (including 3DGS) PASSED! Skipped NumPy HPC suite because 'numpy' is not installed in '$PY'."
      echo "       To run HPC suite too:  pip install numpy   (or: uv run --with numpy ./reproduce.sh all-cpu-tests)"
    fi
    ;;
  archive-query) "$PY" data/archive/query_archive.py --summary ;;
  cpu-sim)       "$PY" demo/spacetime_intel_sim.py ;;
  web-demo)      exec bash demo/launch_demo.sh ;;
  v2-tests)
    "$PY" -m unittest tests/test_auto_bootstrap.py tests/test_core_5tracks.py -v
    "$PY" allint4/experimental/universal_radix16_multimodal_proto.py --mode codec-test
    ;;
  core-5tracks)
    "$PY" -m unittest tests/test_core_5tracks.py -v
    ;;
  v22-tests)
    if ! has_pkg torch; then
      echo "[ERROR] 'torch' not found in '$PY'. Install lightweight core deps first:"
      echo "        pip install -r requirements-core.txt   (or: uv run --with numpy --with torch ./reproduce.sh v22-tests)"
      exit 1
    fi
    "$PY" allint4/core/zero_magic_slicing.py
    "$PY" allint4/core/orthfisher_e8m0_adamw.py
    "$PY" allint4/core/ucmc_omega_v2.py
    "$PY" -m unittest tests/test_v22_training_and_ucmc.py -v
    ;;
  v2-exact-test)
    if ! has_pkg torch || ! has_pkg safetensors; then
      echo "[ERROR] 'v2-exact-test' requires BOTH 'torch' and 'safetensors' in '$PY'."
      echo "        Install via: pip install -r requirements-core.txt safetensors"
      exit 1
    fi
    if [[ $# -eq 0 ]]; then
      "$PY" allint4/ucmc/ucmc_dual_mode_codec.py --mode self-test
    else
      "$PY" allint4/ucmc/ucmc_dual_mode_codec.py "$@"
    fi
    ;;
  infer-verify)
    if [[ $# -eq 0 ]]; then
      printf '%s\n' \
        'Usage: ./reproduce.sh infer-verify --ckpt <PACKED_CKPT_DIR> [--device auto|cuda|cpu] [--skip-batch-inv]' \
        'Requires: torch, safetensors, transformers (pip install -r requirements.txt)' \
        '' \
        'Example:' \
        '  ./reproduce.sh infer-verify --ckpt ./packed_qwen3_8b --device auto'
      exit 0
    fi
    if ! has_pkg torch || ! has_pkg safetensors || ! has_pkg transformers; then
      echo "[ERROR] 'infer-verify' requires 'torch', 'safetensors', and 'transformers' in '$PY'."
      echo "        Install via: pip install -r requirements.txt"
      exit 1
    fi
    PYTHONPATH=allint4/inference "$PY" allint4/inference/verify.py "$@"
    ;;
  gpu-smoke)     "$PY" benchmarks/smoke_test.py "$@" ;;
  demo-a)        "$PY" benchmarks/surprise_and_kkt/s3_embodied_int4_world.py "$@" ;;
  demo-b)
    if [[ $# -eq 0 ]]; then
      printf '%s\n' \
        'Usage (parameterized GPU benchmark — forwards flags to Exp-S1, or runs T5 GRPO):' \
        '  ./reproduce.sh demo-b --arm <ARM> --out <OUT_JSON> [--model <MODEL_DIR>] [--n-test 128]' \
        '  ./reproduce.sh demo-b --t5-only   # requires external GSM8K JSONL dataset and ./train/ directory' \
        '' \
        'Prerequisites:' \
        '  - Exp-S1 reads local GSM8K JSONL files at ./datasets/gsm8k/train/train-00000-of-00001.jsonl and ./datasets/gsm8k/eval/test-00000-of-00001.jsonl, plus a local Hugging Face model directory (--model).' \
        '  - T5 GRPO (--t5-only) requires external GSM8K JSONL data and a local ./train/ directory.' \
        '' \
        'Examples:' \
        '  mkdir -p ./outputs && ./reproduce.sh demo-b --arm surprise_10pct --model ./models/Llama-3.1-8B-Instruct --out ./outputs/s1_surprise_10pct.json' \
        '  ./reproduce.sh demo-b --t5-only   # runs benchmarks/train/t5_grpo_zero_drift.py (needs external GSM8K data)'
      exit 0
    fi
    mkdir -p ./outputs
    if [[ "${1:-}" == "--t5-only" ]]; then
      shift
      "$PY" benchmarks/train/t5_grpo_zero_drift.py "$@"
    else
      "$PY" benchmarks/surprise_and_kkt/s1_surprise_fwd_elastic.py "$@"
    fi
    ;;
  demo-c)
    if [[ $# -eq 0 ]]; then
      printf '%s\n' \
        'Usage (parameterized HPC GPU benchmark — forwards flags to HPC-4, or runs HPC-6/7/8):' \
        '  ./reproduce.sh demo-c --mode <fp64|int4_abelian> --shards <1|4> --out <OUT_JSON> [--n-bodies 1024] [--steps 10000]' \
        '  ./reproduce.sh demo-c --hpc678' \
        '' \
        'Examples:' \
        '  mkdir -p ./outputs && ./reproduce.sh demo-c --mode int4_abelian --shards 1 --out ./outputs/hpc4_1gpu.json' \
        '  ./reproduce.sh demo-c --hpc678   # runs benchmarks/hpc/hpc6_7_8_quad_fsm_bitplane.py'
      exit 0
    fi
    mkdir -p ./outputs
    if [[ "${1:-}" == "--hpc678" ]]; then
      shift
      "$PY" benchmarks/hpc/hpc6_7_8_quad_fsm_bitplane.py "$@"
    else
      "$PY" benchmarks/hpc/exp_hpc4_chaos_nbody_repro.py "$@"
    fi
    ;;
  train)
    if [[ $# -eq 0 ]]; then
      printf '%s\n' \
        'Usage (parameterized Training / KKT GPU benchmark — forwards flags):' \
        '  ./reproduce.sh train --mode <MODE> --out <OUT_JSON> [--src <MODEL_DIR>] [--steps 400]' \
        '  ./reproduce.sh train --g1 --model <MODEL_DIR> --tag <TAG> --out <OUT_JSON>' \
        '' \
        'Prerequisites:' \
        '  - T2 training reads local GSM8K JSONL files at ./datasets/gsm8k/train/train-00000-of-00001.jsonl and ./datasets/gsm8k/eval/test-00000-of-00001.jsonl, plus a local Hugging Face model directory (--src).' \
        '  - G1 KKT (--g1) requires a local Hugging Face model directory (--model).' \
        '' \
        'Examples:' \
        '  mkdir -p ./outputs && ./reproduce.sh train --mode allint4_pure_int_opt --src ./models/Qwen3-4B-Instruct-2507 --out ./outputs/t2_train.json' \
        '  mkdir -p ./outputs && ./reproduce.sh train --g1 --model ./models/Qwen3-4B-Instruct-2507 --tag qwen3_4b --out ./outputs/g1_kkt.json'
      exit 0
    fi
    mkdir -p ./outputs
    if [[ "${1:-}" == "--g1" ]]; then
      shift
      "$PY" benchmarks/surprise_and_kkt/g1_zero_magic_kkt.py "$@"
    else
      "$PY" benchmarks/train/t2_allint4_train_engine.py "$@"
    fi
    ;;
  hpc)
    if [[ $# -eq 0 ]]; then
      printf '%s\n' \
        'Usage (parameterized Super-FP64 HPC GPU benchmark — forwards flags):' \
        '  ./reproduce.sh hpc --platform <NAME> --out <OUT_JSON>           # HPC-1 Super-FP64 DGEMM' \
        '  ./reproduce.sh hpc --hpc2 --platform <NAME> --out <OUT_JSON>    # HPC-2 LU-IR' \
        '  ./reproduce.sh hpc --hpc5                                       # HPC-5 Elementary Math' \
        '' \
        'Examples:' \
        '  mkdir -p ./outputs && ./reproduce.sh hpc --platform h20 --out ./outputs/hpc1_dgemm.json' \
        '  mkdir -p ./outputs && ./reproduce.sh hpc --hpc2 --platform h20 --out ./outputs/hpc2_lu_ir.json' \
        '  ./reproduce.sh hpc --hpc5'
      exit 0
    fi
    mkdir -p ./outputs
    if [[ "${1:-}" == "--hpc2" ]]; then
      shift
      "$PY" benchmarks/hpc/exp_hpc2_hpl_int4_lu_ir.py "$@"
    elif [[ "${1:-}" == "--hpc5" ]]; then
      shift
      "$PY" benchmarks/hpc/exp_hpc5_universal_func_approx.py "$@"
    else
      "$PY" benchmarks/hpc/exp_hpc1_int4_dgemm_superfp64.py "$@"
    fi
    ;;
  *)
    echo "Unknown target: $cmd. Run './reproduce.sh list' to see options."
    exit 1
    ;;
esac
