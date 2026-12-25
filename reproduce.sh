#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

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
      '  allint4_kit — Cleaned Verification & Reproduction Runner' \
      '========================================================================' \
      'Usage: ./reproduce.sh <target> [args...]   (override via PYTHON=/path/to/python)' \
      '' \
      '[Zero-Dependency Pure Python Stdlib — Runs on Any Machine]' \
      '  stdlib-tests   Run all zero-dependency unit tests (Core, DMA, ZKML, Type, PureInt, MoE, Self-Audit, Archive)' \
      '  all-cpu-tests  Run stdlib-tests + NumPy HPC & BitPlane-ANN tests (when numpy is installed)' \
      '  archive-verify Bidirectionally verify MANIFEST.json across all 118 retained JSONs (10 domains)' \
      '  archive-query  Print domain breakdown of data/archive/' \
      '' \
      '[PyTorch / CUDA Modules]' \
      '  torch-tests    Run PyTorch unit tests (slicing, E8M0 optimizer, KV cache, SDPA, nonlinearities)' \
      '  infer-verify   Verify a packed NVIDIA CUDA checkpoint (--ckpt <DIR> [--device auto|cuda|cpu])' \
      '  three-term     Reproduce Term 1/2/3 analytical & MMLU flip-law analysis script' \
      '  gpu-smoke      CUDA GPU smoke benchmark'
    ;;
  stdlib-tests)
    "$PY" -m unittest \
      tests/test_core_5tracks.py \
      tests/test_bitplane_dma.py \
      tests/test_zerofloat_zkml.py \
      tests/test_precision_type_checker.py \
      tests/test_pure_int_lib.py \
      tests/test_moe_bitplane_l3.py \
      tests/test_self_audit_fixes.py \
      tests/test_r10_groupC_archive_theory.py -v
    ;;
  all-cpu-tests)
    "$PY" -m unittest \
      tests/test_core_5tracks.py \
      tests/test_bitplane_dma.py \
      tests/test_zerofloat_zkml.py \
      tests/test_precision_type_checker.py \
      tests/test_pure_int_lib.py \
      tests/test_moe_bitplane_l3.py \
      tests/test_self_audit_fixes.py \
      tests/test_r10_groupC_archive_theory.py -v
    if has_pkg numpy; then
      "$PY" -m unittest tests/test_allint4_hpc.py -v
      "$PY" tests/test_bitplane_ann.py
    else
      echo "[INFO] Stdlib suites PASSED. Install numpy to also run test_allint4_hpc.py and test_bitplane_ann.py."
    fi
    ;;
  torch-tests)
    if ! has_pkg torch; then
      echo "[ERROR] 'torch' not found in '$PY'. Install requirements.txt first."
      exit 1
    fi
    "$PY" -m pytest -v \
      tests/test_core.py \
      tests/test_bitplane_and_q32.py \
      tests/test_core_torch.py \
      tests/test_exact_integer_nonlinear.py \
      tests/test_r9_group3_inference_cache.py \
      tests/test_r9_group4_attention_backends.py \
      tests/test_r10_groupB_inference_attention.py
    ;;
  archive-verify) "$PY" data/archive/query_archive.py --verify ;;
  archive-query)  "$PY" data/archive/query_archive.py --summary ;;
  three-term)     "$PY" benchmarks/reproduce_three_term_law.py "$@" ;;
  infer-verify)
    if [[ $# -eq 0 ]]; then
      echo "Usage: ./reproduce.sh infer-verify --ckpt <PACKED_CKPT_DIR> [--device auto|cuda|cpu]"
      exit 0
    fi
    PYTHONPATH=allint4/inference "$PY" allint4/inference/verify.py "$@"
    ;;
  gpu-smoke)      "$PY" benchmarks/smoke_test.py "$@" ;;
  *)
    echo "Unknown target: $cmd. Run './reproduce.sh list' to see options."
    exit 1
    ;;
esac
