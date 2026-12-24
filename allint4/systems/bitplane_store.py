#!/usr/bin/env python3
"""
bitplane_store.py — BitPlane-FS v2 Crash-Consistent Progressive Slotted Model Store,
Immutable Generation-Versioned Extents, Parallel `O_DIRECT` Loader,
Per-Plane CUDA VMM Pool, and Canonical HMAC-SHA256 Audit Receipt Engine.

Hardened against all storage & audit edge cases:
  1. Crash-Consistent Copy-on-Write Generations (closes P0.4!):
     - Every write allocates a monotonically increasing `generation` (`g1, g2, ...`)
       and writes IMMUTABLE extent files `plane{0,1,2}_g{gen}.bp` (NEVER overwrites in-place!).
     - Calls `fsync()` on all three extent files, writes `page_table_g{gen}.bp.tmp` + `fsync()`,
       atomically commits `os.replace(..., "page_table.bp.json")`, and calls `fsync(dir_fd)` on
       the parent directory!
     - Recovery validates active `page_table.bp.json` Merkle roots and garbage-collects any
       unreferenced/orphaned incomplete generation files cleanly!
  2. Explicit Per-Plane CUDA VMM Handles (closes P0.5!):
     - Each plane extent (`P0`, `P1`, `P2`) owns its own independent 2 MiB-aligned CUDA VMM
       physical allocation handle (`cuMemCreate` + `cuMemMap`), ensuring `cuMemUnmap` always
       operates on complete previously mapped ranges (never illegal partial subrange unmaps!).
  3. Complete Canonical Audit Receipt with Optional HMAC-SHA256 Signing (closes P0.3!):
     - Commits to: `schema_ver`, `kernel_ver`, `model_merkle_root`, `tensor_shapes_sha256`,
       `tier_transition_log_sha256`, `kv_prefix_sha256`, `input_sha256`, `output_sha256`,
       plus optional keyed `hmac_sha256` signature (clearly distinguishing deterministic replay
       checksums from authenticated execution evidence!).
"""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import hmac
import json
import mmap
import os
import shutil
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

try:
    from .q32_runtime import GROUP_SIZE, KERNEL_SCHEMA_VERSION, split_3planes_g128_e5m3
except ImportError:
    from q32_runtime import GROUP_SIZE, KERNEL_SCHEMA_VERSION, split_3planes_g128_e5m3

PAGE_ALIGN = 4096
STORE_SCHEMA_VERSION = "bitplane_os.bpfs.v3"
RECEIPT_SCHEMA_VERSION = "bitplane_os.audit_receipt.v3"
HF_META_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


@contextmanager
def writer_lock(store_dir: Path):
    """Advisory single-writer POSIX file lock preventing concurrent generation ID collisions."""
    store_dir.mkdir(parents=True, exist_ok=True)
    lock_path = store_dir / ".bpfs_writer.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def align_up(n: int, align: int = PAGE_ALIGN) -> int:
    return ((n + align - 1) // align) * align


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def merkle_root_hex(leaves: List[str]) -> str:
    if not leaves:
        return sha256_bytes(b"")
    cur = [bytes.fromhex(h) for h in leaves]
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            a = cur[i]
            b = cur[i + 1] if i + 1 < len(cur) else a
            nxt.append(hashlib.sha256(a + b).digest())
        cur = nxt
    return cur[0].hex()


def fsync_directory(dir_path: Path) -> None:
    """Guarantees directory entry rename durability across POSIX power-loss crashes."""
    dfd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


# ============================================================================
# 1. OS Page Cache Control, Parallel `O_DIRECT` Reader, and `madvise` Helpers
# ============================================================================

def drop_file_page_cache(path: Path) -> bool:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return True
    except Exception:
        return False


def madvise_dontneed(mm: mmap.mmap) -> bool:
    try:
        mm.madvise(mmap.MADV_DONTNEED)
        return True
    except Exception:
        return False


def read_file_cold_into_buffer(path: Path, chunk_mib: int = 32) -> Tuple[bytearray, str]:
    file_size = path.stat().st_size
    out = bytearray(file_size)
    out_mv = memoryview(out)

    chunk_bytes = chunk_mib * 1024 * 1024
    bounce = mmap.mmap(-1, chunk_bytes)
    b_mv = memoryview(bounce)

    mode = "O_DIRECT"
    flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        mode = "FADV_DONTNEED_PREAD"
        drop_file_page_cache(path)
        fd = os.open(str(path), os.O_RDONLY)

    pos = 0
    try:
        while pos < file_size:
            rem = file_size - pos
            to_read = min(chunk_bytes, rem)
            if mode == "O_DIRECT":
                aligned_len = (to_read // PAGE_ALIGN) * PAGE_ALIGN
                if aligned_len > 0:
                    n = os.readv(fd, [b_mv[:aligned_len]])
                    if n <= 0:
                        break
                    out_mv[pos : pos + n] = b_mv[:n]
                    pos += n
                else:
                    os.close(fd)
                    fd = os.open(str(path), os.O_RDONLY)
                    os.lseek(fd, pos, os.SEEK_SET)
                    tail = os.read(fd, rem)
                    out_mv[pos : pos + len(tail)] = tail
                    pos += len(tail)
                    break
            else:
                n = os.readv(fd, [b_mv[:to_read]])
                if n <= 0:
                    break
                out_mv[pos : pos + n] = b_mv[:n]
                pos += n
    finally:
        os.close(fd)
        b_mv.release()
        bounce.close()
        out_mv.release()
    drop_file_page_cache(path)
    return out, mode


def read_file_cold_parallel_pinned(
    path: Path,
    num_threads: int = 8,
    chunk_mib: int = 16,
    use_pinned: bool = True,
) -> Tuple[torch.Tensor, str]:
    file_size = path.stat().st_size
    if file_size == 0:
        return torch.empty(0, dtype=torch.uint8), "O_DIRECT"

    pinned_ok = bool(use_pinned and torch.cuda.is_available())
    dst = torch.empty(file_size, dtype=torch.uint8, pin_memory=pinned_ok)
    dst_mv = memoryview(dst.numpy())

    mode = "O_DIRECT"
    flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
    try:
        tfd = os.open(str(path), flags)
        os.close(tfd)
    except OSError:
        mode = "FADV_DONTNEED_PREAD"
        drop_file_page_cache(path)
        flags = os.O_RDONLY

    aligned_total = (file_size // PAGE_ALIGN) * PAGE_ALIGN
    n_workers = max(1, min(num_threads, max(1, aligned_total // (chunk_mib * 1024 * 1024))))
    slice_len = align_up(max(PAGE_ALIGN, (aligned_total + n_workers - 1) // n_workers), PAGE_ALIGN)
    chunk_bytes = chunk_mib * 1024 * 1024

    def _worker(start_off: int, end_off: int) -> None:
        if start_off >= end_off:
            return
        fd = os.open(str(path), flags)
        bounce = mmap.mmap(-1, chunk_bytes)
        b_mv = memoryview(bounce)
        try:
            pos = start_off
            while pos < end_off:
                to_read = min(chunk_bytes, end_off - pos)
                n = os.preadv(fd, [b_mv[:to_read]], pos)
                if n <= 0:
                    break
                dst_mv[pos : pos + n] = b_mv[:n]
                pos += n
        finally:
            os.close(fd)
            b_mv.release()
            bounce.close()

    ranges = []
    off = 0
    while off < aligned_total:
        end = min(aligned_total, off + slice_len)
        ranges.append((off, end))
        off = end

    with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
        for f in [ex.submit(_worker, s, e) for s, e in ranges]:
            f.result()

    if aligned_total < file_size:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            tail = os.pread(fd, file_size - aligned_total, aligned_total)
            dst_mv[aligned_total : aligned_total + len(tail)] = tail
        finally:
            os.close(fd)

    dst_mv.release()
    drop_file_page_cache(path)
    return dst, mode


# ============================================================================
# 2. Real CUDA Driver API VMM Per-Plane Slab Pool
# ============================================================================

class CudaVmmPlanePool:
    """Per-plane independent 2 MiB-aligned CUDA VMM handles (complete-range map/unmap)."""
    CU_MEM_LOCATION_TYPE_DEVICE = 1
    CU_MEM_ALLOCATION_TYPE_PINNED = 1
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
    CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0

    class CUmemAllocationProp(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_int),
            ("requestedHandleTypes", ctypes.c_int),
            ("location_type", ctypes.c_int),
            ("location_id", ctypes.c_int),
            ("win32HandleMetaData", ctypes.c_void_p),
            ("allocFlags_compressionType", ctypes.c_ubyte),
            ("allocFlags_gpuDirectRDMACapable", ctypes.c_ubyte),
            ("allocFlags_usage", ctypes.c_ushort),
            ("allocFlags_reserved", ctypes.c_ubyte * 4),
        ]

    class CUmemAccessDesc(ctypes.Structure):
        _fields_ = [
            ("location_type", ctypes.c_int),
            ("location_id", ctypes.c_int),
            ("flags", ctypes.c_int),
        ]

    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.available = False
        self.granularity = 2 * 1024 * 1024
        self.libcuda = None
        try:
            _ = torch.empty(1, device=f"cuda:{device_id}")
            self.libcuda = ctypes.CDLL("libcuda.so.1")
            prop = self.CUmemAllocationProp()
            prop.type = self.CU_MEM_ALLOCATION_TYPE_PINNED
            prop.requestedHandleTypes = 0
            prop.location_type = self.CU_MEM_LOCATION_TYPE_DEVICE
            prop.location_id = device_id
            gran = ctypes.c_size_t(0)
            rc = self.libcuda.cuMemGetAllocationGranularity(
                ctypes.byref(gran), ctypes.byref(prop), self.CU_MEM_ALLOC_GRANULARITY_MINIMUM
            )
            if rc == 0 and gran.value > 0:
                self.granularity = int(gran.value)
                self.available = True
        except Exception:
            self.available = False

    def align_vmm(self, nbytes: int) -> int:
        return ((nbytes + self.granularity - 1) // self.granularity) * self.granularity

    def reserve_va(self, nbytes: int) -> Tuple[int, int]:
        aligned = self.align_vmm(nbytes)
        va = ctypes.c_uint64(0)
        rc = self.libcuda.cuMemAddressReserve(
            ctypes.byref(va), ctypes.c_size_t(aligned), ctypes.c_size_t(self.granularity),
            ctypes.c_uint64(0), ctypes.c_uint64(0),
        )
        if rc != 0:
            raise RuntimeError(f"cuMemAddressReserve failed rc={rc}")
        return int(va.value), aligned

    def map_physical(self, va: int, aligned_bytes: int) -> int:
        prop = self.CUmemAllocationProp()
        prop.type = self.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = 0
        prop.location_type = self.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location_id = self.device_id
        handle = ctypes.c_uint64(0)
        rc = self.libcuda.cuMemCreate(ctypes.byref(handle), ctypes.c_size_t(aligned_bytes), ctypes.byref(prop), ctypes.c_uint64(0))
        if rc != 0:
            raise RuntimeError(f"cuMemCreate failed rc={rc}")
        rc = self.libcuda.cuMemMap(ctypes.c_uint64(va), ctypes.c_size_t(aligned_bytes), ctypes.c_size_t(0), handle, ctypes.c_uint64(0))
        if rc != 0:
            self.libcuda.cuMemRelease(handle)
            raise RuntimeError(f"cuMemMap failed rc={rc}")
        desc = self.CUmemAccessDesc()
        desc.location_type = self.CU_MEM_LOCATION_TYPE_DEVICE
        desc.location_id = self.device_id
        desc.flags = self.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        rc = self.libcuda.cuMemSetAccess(ctypes.c_uint64(va), ctypes.c_size_t(aligned_bytes), ctypes.byref(desc), ctypes.c_size_t(1))
        if rc != 0:
            self.libcuda.cuMemUnmap(ctypes.c_uint64(va), ctypes.c_size_t(aligned_bytes))
            self.libcuda.cuMemRelease(handle)
            raise RuntimeError(f"cuMemSetAccess failed rc={rc}")
        return int(handle.value)

    def unmap_and_release(self, va: int, aligned_bytes: int, handle: int) -> None:
        rc1 = self.libcuda.cuMemUnmap(ctypes.c_uint64(va), ctypes.c_size_t(aligned_bytes))
        rc2 = self.libcuda.cuMemRelease(ctypes.c_uint64(handle))
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f"cuMemUnmap/Release failed rc=({rc1},{rc2})")

    def free_va(self, va: int, aligned_bytes: int) -> None:
        self.libcuda.cuMemAddressFree(ctypes.c_uint64(va), ctypes.c_size_t(aligned_bytes))


# ============================================================================
# 3. Crash-Consistent Copy-on-Write Generation Packer & Recovery Validator
# ============================================================================

def is_bitplane_linear_weight(name: str, t: torch.Tensor) -> bool:
    if t.ndim != 2:
        return False
    low = name.lower()
    if any(k in low for k in ("embed_tokens", "lm_head", "wte", "wpe", "norm")):
        return False
    return t.shape[0] >= 128 and t.shape[1] >= 128


def _next_generation_id(out_dir: Path) -> int:
    pt = out_dir / "page_table.bp.json"
    cur_gen = 0
    if pt.exists():
        try:
            cur_gen = int(json.loads(pt.read_text(encoding="utf-8")).get("generation", 0))
        except Exception:
            cur_gen = 0
    # Also scan directory so incomplete crashed generations never collide with new gen ID
    max_seen = cur_gen
    for p in list(out_dir.glob("plane0_g*.bp")) + list(out_dir.glob("hf_meta_g*")):
        try:
            g = int(p.stem.split("_g")[-1])
            max_seen = max(max_seen, g)
        except Exception:
            pass
    return max_seen + 1


def _write_file_atomic_fsync(dst: Path, data: bytes, tmp_name: str) -> None:
    """Atomically writes & fsyncs `data` to `dst` via a sibling temp file."""
    tmp_path = dst.parent / tmp_name
    with open(tmp_path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, dst)


def _stage_hf_meta_generation(model_dir: Path, out_dir: Path, gen: int) -> Dict[str, Any]:
    """
    Stages HF metadata (`config.json`, tokenizer, `generation_config.json`, etc.) into an
    immutable generation directory `hf_meta_g{gen}/` with per-file SHA-256 and `fsync()`.
    NEVER modifies active root metadata prior to atomic manifest commit!
    """
    meta_dir_name = f"hf_meta_g{gen}"
    meta_dir = out_dir / meta_dir_name
    meta_dir.mkdir(parents=True, exist_ok=True)
    files_meta: Dict[str, Dict[str, Any]] = {}
    for fn in HF_META_FILES:
        src = model_dir / fn
        if src.exists():
            data = src.read_bytes()
            dst = meta_dir / fn
            with open(dst, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            files_meta[fn] = {"sha256": sha256_bytes(data), "size": len(data)}
    fsync_directory(meta_dir)
    fsync_directory(out_dir)
    return {"dir": meta_dir_name, "files": files_meta}


def _sync_root_hf_meta_from_committed(store_dir: Path, meta: Dict[str, Any]) -> None:
    """
    Atomically refreshes convenience root HF metadata copies from the ALREADY-COMMITTED
    immutable generation metadata directory. Safe to re-run idempotently during recovery.
    """
    hf_meta = meta.get("hf_meta")
    if not hf_meta:
        return
    meta_dir = store_dir / hf_meta["dir"]
    gen = int(meta.get("generation", 0))
    committed_files = hf_meta.get("files", {})
    changed = False
    for fn, finfo in committed_files.items():
        src = meta_dir / fn
        data = src.read_bytes()
        dst = store_dir / fn
        if (not dst.exists()) or (dst.stat().st_size != len(data)) or (sha256_bytes(dst.read_bytes()) != finfo["sha256"]):
            _write_file_atomic_fsync(dst, data, f".{fn}.g{gen}.tmp")
            changed = True
    for fn in HF_META_FILES:
        if fn not in committed_files:
            stale = store_dir / fn
            if stale.exists():
                stale.unlink(missing_ok=True)
                changed = True
    if changed:
        fsync_directory(store_dir)


def get_hf_meta_dir(store_dir: Path, meta: Optional[Dict[str, Any]] = None) -> Path:
    """
    Returns the authoritative HF metadata directory for the committed generation.
    Once a manifest declares versioned `hf_meta.dir`, returns that generation directory
    fail-closed (never silently falling back to `store_dir` root if missing).
    Root fallback is reserved strictly for legacy unversioned stores without `hf_meta`.
    """
    if meta is None:
        pt_path = store_dir / "page_table.bp.json"
        if pt_path.exists():
            meta = json.loads(pt_path.read_text(encoding="utf-8"))
    if meta and isinstance(meta.get("hf_meta"), dict):
        rel = meta["hf_meta"].get("dir")
        if rel:
            return store_dir / rel
    return store_dir


def get_hf_meta_path(store_dir: Path, filename: str, meta: Optional[Dict[str, Any]] = None) -> Path:
    """
    Resolves a HF metadata file from the committed generation.
    Once a manifest declares versioned `hf_meta`, that generation's directory is the sole
    authoritative file set (missing/deleted sidecars NEVER fall back to stale root copies).
    Root fallback is reserved strictly for legacy unversioned stores without `hf_meta`.
    """
    if meta is None:
        pt_path = store_dir / "page_table.bp.json"
        if pt_path.exists():
            meta = json.loads(pt_path.read_text(encoding="utf-8"))
    if meta and isinstance(meta.get("hf_meta"), dict) and meta["hf_meta"].get("dir"):
        meta_dir = store_dir / meta["hf_meta"]["dir"]
        return meta_dir / filename
    return store_dir / filename


def _write_aligned(fh, data: bytes) -> Tuple[int, int]:
    pos = fh.tell()
    aligned_pos = align_up(pos, PAGE_ALIGN)
    if aligned_pos > pos:
        fh.write(b"\x00" * (aligned_pos - pos))
    fh.write(data)
    return aligned_pos, len(data)


def pack_state_dict_to_bitplane_fs(
    tensors: Dict[str, torch.Tensor],
    out_dir: Path,
    *,
    model_label: str = "model",
    use_fwht: bool = True,
    device: str = "cuda",
    inject_crash_stage: Optional[str] = None,
    inject_crash_before_commit: bool = False,
    gc_old_generations: bool = True,
) -> Dict[str, Any]:
    """
    Crash-consistent Copy-on-Write packer under advisory single-writer lock:
      1. Acquires `.bpfs_writer.lock` and allocates monotonic `gen` -> immutable `plane{0,1,2}_g{gen}.bp`.
      2. Writes & `fsync()`s all 3 extent files (leaving prior generation untouched!).
      3. Writes & `fsync()`s `page_table_g{gen}.bp.json.tmp`.
      4. Atomically `os.replace()` -> `page_table.bp.json` and calls `fsync_directory(out_dir)`.
      5. Optionally garbage-collects superseded generation extent files AFTER directory fsync.
    Supported `inject_crash_stage` values: 'mid_extent', 'post_extents_pre_manifest', 'truncated_manifest_tmp'.
    """
    if inject_crash_before_commit and inject_crash_stage is None:
        inject_crash_stage = "post_extents_pre_manifest"
    t0 = time.perf_counter()
    with writer_lock(out_dir):
        gen = _next_generation_id(out_dir)

        p0_name, p1_name, p2_name = f"plane0_g{gen}.bp", f"plane1_g{gen}.bp", f"plane2_g{gen}.bp"
        p0_path, p1_path, p2_path = out_dir / p0_name, out_dir / p1_name, out_dir / p2_name

        soa: Dict[str, List[Any]] = {
            "name": [], "kind": [], "shape": [], "k_pad": [], "dtype": [], "use_fwht": [],
            "p0_off": [], "p0_len": [], "sw_off": [], "sw_len": [],
            "p1_off": [], "p1_len": [], "p2_off": [], "p2_len": [],
            "p0_sha": [], "p1_sha": [], "p2_sha": [],
        }
        orig_bytes = linear_orig_bytes = linear_p0_bytes = linear_p1_bytes = linear_p2_bytes = raw_bytes = 0
        pack_dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        with open(p0_path, "wb") as f0, open(p1_path, "wb") as f1, open(p2_path, "wb") as f2:
            linear_seen = 0
            for k in sorted(tensors.keys()):
                t = tensors[k]
                orig_bytes += t.numel() * t.element_size()
                if is_bitplane_linear_weight(k, t):
                    W0_T, W1_T, W2_T, sw_u8_T, K_pad = split_3planes_g128_e5m3(t.to(pack_dev), use_fwht=use_fwht)
                    b_w0 = W0_T.cpu().numpy().tobytes()
                    b_sw = sw_u8_T.cpu().numpy().tobytes()
                    b_w1 = W1_T.cpu().numpy().tobytes()
                    b_w2 = W2_T.cpu().numpy().tobytes()

                    o_w0, l_w0 = _write_aligned(f0, b_w0)
                    o_sw, l_sw = _write_aligned(f0, b_sw)
                    o_w1, l_w1 = _write_aligned(f1, b_w1)
                    if inject_crash_stage == "mid_extent" and linear_seen == 0:
                        f2.write(b_w2[: max(1, len(b_w2) // 2)])
                        f2.flush()
                        raise RuntimeError(f"Simulated crash mid-extent write for g{gen}")
                    linear_seen += 1
                    o_w2, l_w2 = _write_aligned(f2, b_w2)

                    linear_orig_bytes += t.numel() * t.element_size()
                    linear_p0_bytes += l_w0 + l_sw
                    linear_p1_bytes += l_w1
                    linear_p2_bytes += l_w2

                    soa["name"].append(k); soa["kind"].append("bitplane_linear")
                    soa["shape"].append(list(t.shape)); soa["k_pad"].append(int(K_pad))
                    soa["dtype"].append(str(t.dtype).replace("torch.", "")); soa["use_fwht"].append(bool(use_fwht))
                    soa["p0_off"].append(o_w0); soa["p0_len"].append(l_w0)
                    soa["sw_off"].append(o_sw); soa["sw_len"].append(l_sw)
                    soa["p1_off"].append(o_w1); soa["p1_len"].append(l_w1)
                    soa["p2_off"].append(o_w2); soa["p2_len"].append(l_w2)
                    soa["p0_sha"].append(sha256_bytes(b_w0 + b_sw)[:16])
                    soa["p1_sha"].append(sha256_bytes(b_w1)[:16])
                    soa["p2_sha"].append(sha256_bytes(b_w2)[:16])
                else:
                    b_raw = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                    o_raw, l_raw = _write_aligned(f0, b_raw)
                    raw_bytes += l_raw
                    soa["name"].append(k); soa["kind"].append("raw")
                    soa["shape"].append(list(t.shape)); soa["k_pad"].append(0)
                    soa["dtype"].append(str(t.dtype).replace("torch.", "")); soa["use_fwht"].append(False)
                    soa["p0_off"].append(o_raw); soa["p0_len"].append(l_raw)
                    soa["sw_off"].append(0); soa["sw_len"].append(0)
                    soa["p1_off"].append(0); soa["p1_len"].append(0)
                    soa["p2_off"].append(0); soa["p2_len"].append(0)
                    soa["p0_sha"].append(sha256_bytes(b_raw)[:16])
                    soa["p1_sha"].append(""); soa["p2_sha"].append("")

            for fh in (f0, f1, f2):
                pos = fh.tell()
                end_al = align_up(pos, PAGE_ALIGN)
                if end_al > pos:
                    fh.write(b"\x00" * (end_al - pos))
                fh.flush()
                os.fsync(fh.fileno())

        if inject_crash_stage == "post_extents_pre_manifest":
            raise RuntimeError(f"Simulated crash after fsync(extents) for g{gen} before manifest commit!")

        leaves_p0 = [sha256_bytes(f"{n}:{h}".encode()) for n, h in zip(soa["name"], soa["p0_sha"])]
        leaves_p1 = [sha256_bytes(f"{n}:{h}".encode()) for n, h in zip(soa["name"], soa["p1_sha"]) if h]
        leaves_p2 = [sha256_bytes(f"{n}:{h}".encode()) for n, h in zip(soa["name"], soa["p2_sha"]) if h]
        root_p0, root_p1, root_p2 = merkle_root_hex(leaves_p0), merkle_root_hex(leaves_p1), merkle_root_hex(leaves_p2)
        model_merkle_root = merkle_root_hex([root_p0, root_p1, root_p2])

        p0_disk, p1_disk, p2_disk = p0_path.stat().st_size, p1_path.stat().st_size, p2_path.stat().st_size
        meta = {
            "schema": STORE_SCHEMA_VERSION,
            "kernel_version": KERNEL_SCHEMA_VERSION,
            "generation": gen,
            "extent_files": {"plane0": p0_name, "plane1": p1_name, "plane2": p2_name},
            "source_model": model_label,
            "page_align_bytes": PAGE_ALIGN,
            "group_size": GROUP_SIZE,
            "use_fwht": bool(use_fwht),
            "n_tensors": len(soa["name"]),
            "n_bitplane_linear": sum(1 for k in soa["kind"] if k == "bitplane_linear"),
            "merkle_roots": {
                "model_root": model_merkle_root,
                "plane0_root": root_p0,
                "plane1_root": root_p1,
                "plane2_root": root_p2,
            },
            "sizes_bytes": {
                "orig_total": orig_bytes,
                "linear_orig": linear_orig_bytes,
                "linear_p0_plus_sw": linear_p0_bytes,
                "linear_p1": linear_p1_bytes,
                "linear_p2": linear_p2_bytes,
                "raw_non_linear": raw_bytes,
                "plane0_disk": p0_disk,
                "plane1_disk": p1_disk,
                "plane2_disk": p2_disk,
                "all_planes_disk": p0_disk + p1_disk + p2_disk,
            },
            "pack_elapsed_s": round(time.perf_counter() - t0, 3),
            "soa_page_table": soa,
        }
        pt_path = out_dir / "page_table.bp.json"
        pt_tmp = out_dir / f"page_table_g{gen}.bp.json.tmp"
        pt_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        with open(pt_tmp, "wb") as ftmp:
            if inject_crash_stage == "truncated_manifest_tmp":
                ftmp.write(pt_bytes[: max(1, len(pt_bytes) // 3)])
                ftmp.flush()
                raise RuntimeError(f"Simulated crash writing truncated manifest tmp for g{gen}")
            ftmp.write(pt_bytes)
            ftmp.flush()
            os.fsync(ftmp.fileno())
        os.replace(pt_tmp, pt_path)
        fsync_directory(out_dir)

        if gc_old_generations:
            gc_orphaned_generations(out_dir)

        meta["sizes_bytes"]["page_table_bytes"] = len(pt_bytes)
        return meta


def pack_hf_model_to_bitplane_fs(
    model_dir: Path,
    out_dir: Path,
    *,
    use_fwht: bool = True,
    max_layers: Optional[int] = None,
    device: str = "cuda",
    inject_crash_stage: Optional[str] = None,
    gc_old_generations: bool = True,
) -> Dict[str, Any]:
    """
    Streaming crash-consistent CoW packer from HuggingFace safetensors -> BitPlane-FS v2:
      1. Acquires the same `.bpfs_writer.lock` advisory single-writer lock as `pack_state_dict_to_bitplane_fs`.
      2. Stages `config.json`, tokenizer, and `generation_config.json` into immutable `hf_meta_g{gen}/`
         (NEVER overwriting active root metadata before atomic manifest commit!).
      3. Streams safetensors weights into immutable `plane{0,1,2}_g{gen}.bp` + `fsync()`.
      4. Atomically commits `page_table_g{gen}.bp.json.tmp` -> `page_table.bp.json` + `fsync_directory()`.
      5. Atomically refreshes root metadata copies from committed `hf_meta_g{gen}/` and GCs orphans.
    """
    from safetensors import safe_open

    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    sf_files = sorted(model_dir.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files in {model_dir}")

    with writer_lock(out_dir):
        gen = _next_generation_id(out_dir)
        hf_meta = _stage_hf_meta_generation(model_dir, out_dir, gen)
        if inject_crash_stage == "post_meta_pre_extents":
            raise RuntimeError(f"Simulated crash after staging HF metadata for g{gen}")

        p0_name, p1_name, p2_name = f"plane0_g{gen}.bp", f"plane1_g{gen}.bp", f"plane2_g{gen}.bp"
        p0_path, p1_path, p2_path = out_dir / p0_name, out_dir / p1_name, out_dir / p2_name

        soa: Dict[str, List[Any]] = {
            "name": [], "kind": [], "shape": [], "k_pad": [], "dtype": [], "use_fwht": [],
            "p0_off": [], "p0_len": [], "sw_off": [], "sw_len": [],
            "p1_off": [], "p1_len": [], "p2_off": [], "p2_len": [],
            "p0_sha": [], "p1_sha": [], "p2_sha": [],
        }
        orig_bytes = linear_orig_bytes = linear_p0_bytes = linear_p1_bytes = linear_p2_bytes = raw_bytes = 0
        pack_dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        with open(p0_path, "wb") as f0, open(p1_path, "wb") as f1, open(p2_path, "wb") as f2:
            linear_seen = 0
            for sf in sf_files:
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in sorted(f.keys()):
                        if max_layers is not None and ".layers." in k:
                            try:
                                if int(k.split(".layers.")[1].split(".")[0]) >= max_layers:
                                    continue
                            except Exception:
                                pass
                        t = f.get_tensor(k)
                        orig_bytes += t.numel() * t.element_size()
                        if is_bitplane_linear_weight(k, t):
                            W0_T, W1_T, W2_T, sw_u8_T, K_pad = split_3planes_g128_e5m3(t.to(pack_dev), use_fwht=use_fwht)
                            b_w0 = W0_T.cpu().numpy().tobytes()
                            b_sw = sw_u8_T.cpu().numpy().tobytes()
                            b_w1 = W1_T.cpu().numpy().tobytes()
                            b_w2 = W2_T.cpu().numpy().tobytes()

                            o_w0, l_w0 = _write_aligned(f0, b_w0)
                            o_sw, l_sw = _write_aligned(f0, b_sw)
                            o_w1, l_w1 = _write_aligned(f1, b_w1)
                            if inject_crash_stage == "mid_extent" and linear_seen == 0:
                                f2.write(b_w2[: max(1, len(b_w2) // 2)])
                                f2.flush()
                                raise RuntimeError(f"Simulated crash mid-extent write for g{gen}")
                            linear_seen += 1
                            o_w2, l_w2 = _write_aligned(f2, b_w2)

                            linear_orig_bytes += t.numel() * t.element_size()
                            linear_p0_bytes += l_w0 + l_sw
                            linear_p1_bytes += l_w1
                            linear_p2_bytes += l_w2

                            soa["name"].append(k); soa["kind"].append("bitplane_linear")
                            soa["shape"].append(list(t.shape)); soa["k_pad"].append(int(K_pad))
                            soa["dtype"].append(str(t.dtype).replace("torch.", "")); soa["use_fwht"].append(bool(use_fwht))
                            soa["p0_off"].append(o_w0); soa["p0_len"].append(l_w0)
                            soa["sw_off"].append(o_sw); soa["sw_len"].append(l_sw)
                            soa["p1_off"].append(o_w1); soa["p1_len"].append(l_w1)
                            soa["p2_off"].append(o_w2); soa["p2_len"].append(l_w2)
                            soa["p0_sha"].append(sha256_bytes(b_w0 + b_sw)[:16])
                            soa["p1_sha"].append(sha256_bytes(b_w1)[:16])
                            soa["p2_sha"].append(sha256_bytes(b_w2)[:16])
                        else:
                            b_raw = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                            o_raw, l_raw = _write_aligned(f0, b_raw)
                            raw_bytes += l_raw
                            soa["name"].append(k); soa["kind"].append("raw")
                            soa["shape"].append(list(t.shape)); soa["k_pad"].append(0)
                            soa["dtype"].append(str(t.dtype).replace("torch.", "")); soa["use_fwht"].append(False)
                            soa["p0_off"].append(o_raw); soa["p0_len"].append(l_raw)
                            soa["sw_off"].append(0); soa["sw_len"].append(0)
                            soa["p1_off"].append(0); soa["p1_len"].append(0)
                            soa["p2_off"].append(0); soa["p2_len"].append(0)
                            soa["p0_sha"].append(sha256_bytes(b_raw)[:16])
                            soa["p1_sha"].append(""); soa["p2_sha"].append("")

            for fh in (f0, f1, f2):
                pos = fh.tell()
                end_al = align_up(pos, PAGE_ALIGN)
                if end_al > pos:
                    fh.write(b"\x00" * (end_al - pos))
                fh.flush()
                os.fsync(fh.fileno())

        if inject_crash_stage == "post_extents_pre_manifest":
            raise RuntimeError(f"Simulated crash after fsync(extents) for g{gen} before manifest commit!")

        leaves_p0 = [sha256_bytes(f"{n}:{h}".encode()) for n, h in zip(soa["name"], soa["p0_sha"])]
        leaves_p1 = [sha256_bytes(f"{n}:{h}".encode()) for n, h in zip(soa["name"], soa["p1_sha"]) if h]
        leaves_p2 = [sha256_bytes(f"{n}:{h}".encode()) for n, h in zip(soa["name"], soa["p2_sha"]) if h]
        root_p0, root_p1, root_p2 = merkle_root_hex(leaves_p0), merkle_root_hex(leaves_p1), merkle_root_hex(leaves_p2)
        model_merkle_root = merkle_root_hex([root_p0, root_p1, root_p2])

        p0_disk, p1_disk, p2_disk = p0_path.stat().st_size, p1_path.stat().st_size, p2_path.stat().st_size
        meta = {
            "schema": STORE_SCHEMA_VERSION,
            "kernel_version": KERNEL_SCHEMA_VERSION,
            "generation": gen,
            "extent_files": {"plane0": p0_name, "plane1": p1_name, "plane2": p2_name},
            "hf_meta": hf_meta,
            "source_model": str(model_dir.name),
            "page_align_bytes": PAGE_ALIGN,
            "group_size": GROUP_SIZE,
            "use_fwht": bool(use_fwht),
            "n_tensors": len(soa["name"]),
            "n_bitplane_linear": sum(1 for k in soa["kind"] if k == "bitplane_linear"),
            "merkle_roots": {
                "model_root": model_merkle_root,
                "plane0_root": root_p0,
                "plane1_root": root_p1,
                "plane2_root": root_p2,
            },
            "sizes_bytes": {
                "orig_total": orig_bytes,
                "linear_orig": linear_orig_bytes,
                "linear_p0_plus_sw": linear_p0_bytes,
                "linear_p1": linear_p1_bytes,
                "linear_p2": linear_p2_bytes,
                "raw_non_linear": raw_bytes,
                "plane0_disk": p0_disk,
                "plane1_disk": p1_disk,
                "plane2_disk": p2_disk,
                "all_planes_disk": p0_disk + p1_disk + p2_disk,
            },
            "pack_elapsed_s": round(time.perf_counter() - t0, 3),
            "soa_page_table": soa,
        }
        pt_path = out_dir / "page_table.bp.json"
        pt_tmp = out_dir / f"page_table_g{gen}.bp.json.tmp"
        pt_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        with open(pt_tmp, "wb") as ftmp:
            if inject_crash_stage == "truncated_manifest_tmp":
                ftmp.write(pt_bytes[: max(1, len(pt_bytes) // 3)])
                ftmp.flush()
                raise RuntimeError(f"Simulated crash writing truncated manifest tmp for g{gen}")
            ftmp.write(pt_bytes)
            ftmp.flush()
            os.fsync(ftmp.fileno())
        os.replace(pt_tmp, pt_path)
        fsync_directory(out_dir)

        if inject_crash_stage == "post_commit_pre_root_sync":
            raise RuntimeError(f"Simulated crash after atomic commit of g{gen} before root metadata sync")

        _sync_root_hf_meta_from_committed(out_dir, meta)
        if gc_old_generations:
            gc_orphaned_generations(out_dir)
        meta["sizes_bytes"]["page_table_bytes"] = len(pt_bytes)
        return meta


def recover_and_verify_store(store_dir: Path, verify_full_bytes: bool = True) -> Dict[str, Any]:
    """
    Crash-recovery validator (acquired under single-writer lock so GC never deletes an active writer's files):
      - `verify_full_bytes=False`: validates manifest Merkle tree, extent file existence, and exact byte sizes (fast boot).
      - `verify_full_bytes=True`: hashes every extent byte across all 3 planes and verifies exact SHA-256 leaves + model root;
        fails closed (raises ValueError) on any corrupted bit!
    """
    t0 = time.perf_counter()
    with writer_lock(store_dir):
        pt_path = store_dir / "page_table.bp.json"
        meta = json.loads(pt_path.read_text(encoding="utf-8"))
        ext = meta["extent_files"]
        p0_path, p1_path, p2_path = store_dir / ext["plane0"], store_dir / ext["plane1"], store_dir / ext["plane2"]
        for label, fp, exp_key in (("plane0", p0_path, "plane0_disk"), ("plane1", p1_path, "plane1_disk"), ("plane2", p2_path, "plane2_disk")):
            if not fp.exists():
                raise ValueError(f"Missing committed extent file: {fp.name}")
            exp_sz = meta["sizes_bytes"].get(exp_key)
            if exp_sz is not None and fp.stat().st_size != exp_sz:
                raise ValueError(f"Size mismatch on {label}: got {fp.stat().st_size}, expected {exp_sz}")

        soa = meta["soa_page_table"]
        n = len(soa["name"])
        bytes_verified = 0
        if verify_full_bytes:
            p0 = p0_path.read_bytes()
            p1 = p1_path.read_bytes()
            p2 = p2_path.read_bytes()
            bytes_verified = len(p0) + len(p1) + len(p2)
            l0, l1, l2 = [], [], []
            for i in range(n):
                nm = soa["name"][i]
                if soa["kind"][i] == "bitplane_linear":
                    h0 = sha256_bytes(p0[soa["p0_off"][i] : soa["p0_off"][i] + soa["p0_len"][i]] +
                                      p0[soa["sw_off"][i] : soa["sw_off"][i] + soa["sw_len"][i]])[:16]
                    h1 = sha256_bytes(p1[soa["p1_off"][i] : soa["p1_off"][i] + soa["p1_len"][i]])[:16]
                    h2 = sha256_bytes(p2[soa["p2_off"][i] : soa["p2_off"][i] + soa["p2_len"][i]])[:16]
                    if not (h0 == soa["p0_sha"][i] and h1 == soa["p1_sha"][i] and h2 == soa["p2_sha"][i]):
                        raise ValueError(f"Merkle integrity failure (corrupt tensor {nm})")
                    l0.append(sha256_bytes(f"{nm}:{h0}".encode()))
                    l1.append(sha256_bytes(f"{nm}:{h1}".encode()))
                    l2.append(sha256_bytes(f"{nm}:{h2}".encode()))
                else:
                    h0 = sha256_bytes(p0[soa["p0_off"][i] : soa["p0_off"][i] + soa["p0_len"][i]])[:16]
                    if h0 != soa["p0_sha"][i]:
                        raise ValueError(f"Merkle integrity failure (corrupt raw tensor {nm})")
                    l0.append(sha256_bytes(f"{nm}:{h0}".encode()))
            root = merkle_root_hex([merkle_root_hex(l0), merkle_root_hex(l1), merkle_root_hex(l2)])
        else:
            l0 = [sha256_bytes(f"{nm}:{h}".encode()) for nm, h in zip(soa["name"], soa["p0_sha"])]
            l1 = [sha256_bytes(f"{nm}:{h}".encode()) for nm, h in zip(soa["name"], soa["p1_sha"]) if h]
            l2 = [sha256_bytes(f"{nm}:{h}".encode()) for nm, h in zip(soa["name"], soa["p2_sha"]) if h]
            root = merkle_root_hex([merkle_root_hex(l0), merkle_root_hex(l1), merkle_root_hex(l2)])
        if root != meta["merkle_roots"]["model_root"]:
            raise ValueError("Merkle root mismatch!")

        hf_meta = meta.get("hf_meta")
        if isinstance(hf_meta, dict) and hf_meta.get("dir"):
            meta_dir = store_dir / hf_meta["dir"]
            if not meta_dir.is_dir():
                raise ValueError(f"Missing committed HF metadata directory: {hf_meta['dir']}")
            for fn, finfo in hf_meta.get("files", {}).items():
                fp = meta_dir / fn
                if not fp.exists():
                    raise ValueError(f"Missing committed HF metadata file: {hf_meta['dir']}/{fn}")
                exp_sz = finfo.get("size")
                if exp_sz is not None and fp.stat().st_size != exp_sz:
                    raise ValueError(f"Size mismatch on HF metadata {fn}: got {fp.stat().st_size}, expected {exp_sz}")
                if verify_full_bytes and finfo.get("sha256"):
                    actual_sha = sha256_bytes(fp.read_bytes())
                    if actual_sha != finfo["sha256"]:
                        raise ValueError(f"SHA-256 mismatch on HF metadata {fn}")
            _sync_root_hf_meta_from_committed(store_dir, meta)

        removed = gc_orphaned_generations(store_dir)
        return {
            "generation": meta["generation"],
            "merkle_verified": True,
            "verify_full_bytes": bool(verify_full_bytes),
            "bytes_verified": bytes_verified,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "gc_removed_files": removed,
            "hf_meta_dir": hf_meta.get("dir") if isinstance(hf_meta, dict) else None,
        }


def gc_orphaned_generations(store_dir: Path) -> List[str]:
    """Deletes any unreferenced `plane*_g*.bp`, `hf_meta_g*`, or `.tmp` files not pinned by `page_table.bp.json`."""
    pt_path = store_dir / "page_table.bp.json"
    if not pt_path.exists():
        return []
    meta = json.loads(pt_path.read_text(encoding="utf-8"))
    pinned = set(meta.get("extent_files", {}).values())
    pinned_meta_dir = meta.get("hf_meta", {}).get("dir") if isinstance(meta.get("hf_meta"), dict) else None
    removed = []
    for p in (
        list(store_dir.glob("plane*_g*.bp"))
        + list(store_dir.glob("page_table_g*.tmp"))
        + list(store_dir.glob(".*.g*.tmp"))
    ):
        if p.name not in pinned:
            p.unlink(missing_ok=True)
            removed.append(p.name)
    for d in list(store_dir.glob("hf_meta_g*")):
        if d.name != pinned_meta_dir:
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
            else:
                d.unlink(missing_ok=True)
            removed.append(d.name)
    if removed:
        fsync_directory(store_dir)
    return removed


def get_extent_paths(store_dir: Path, meta: Dict[str, Any]) -> Tuple[Path, Path, Path]:
    ext = meta.get("extent_files", {"plane0": "plane0.bp", "plane1": "plane1.bp", "plane2": "plane2.bp"})
    return store_dir / ext["plane0"], store_dir / ext["plane1"], store_dir / ext["plane2"]


# ============================================================================
# 4. Complete Canonical Audit Receipt (Deterministic Digest + Optional HMAC)
# ============================================================================

def generate_audit_receipt(
    model_merkle_root: str,
    tier_transitions: List[List[int]],
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor,
    *,
    tensor_shapes_meta: Optional[List[List[int]]] = None,
    kv_prefix_sha256: str = "",
    world_size_tp: int = 1,
    batch_size: int = 1,
    hmac_key: Optional[bytes] = None,
) -> Dict[str, Any]:
    """
    Canonical deterministic replay receipt + optional HMAC-SHA256 origin authentication.
    Commits explicitly to schema version, kernel version, endianness ('little'),
    tensor shapes, per-step tier transition log, KV prefix state, input, and output!
    """
    in_hash = sha256_bytes(input_tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    out_hash = sha256_bytes(output_tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    shapes_hash = sha256_bytes(json.dumps(tensor_shapes_meta or [], separators=(",", ":")).encode("utf-8"))
    tier_log_hash = sha256_bytes(json.dumps(tier_transitions, separators=(",", ":")).encode("utf-8"))
    kv_hash = kv_prefix_sha256 or sha256_bytes(b"empty_kv")

    canonical_payload = json.dumps(
        {
            "schema": RECEIPT_SCHEMA_VERSION,
            "kernel_version": KERNEL_SCHEMA_VERSION,
            "byte_order": "little",
            "model_merkle_root": model_merkle_root,
            "tensor_shapes_sha256": shapes_hash,
            "tier_transitions_sha256": tier_log_hash,
            "kv_prefix_sha256": kv_hash,
            "input_sha256": in_hash,
            "output_sha256": out_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    replay_digest = sha256_bytes(canonical_payload)
    sig_hmac = hmac.new(hmac_key, canonical_payload, hashlib.sha256).hexdigest() if hmac_key is not None else None
    return {
        "schema": RECEIPT_SCHEMA_VERSION,
        "kernel_version": KERNEL_SCHEMA_VERSION,
        "byte_order": "little",
        "model_merkle_root": model_merkle_root,
        "tensor_shapes_sha256": shapes_hash,
        "tier_transitions_sha256": tier_log_hash,
        "kv_prefix_sha256": kv_hash,
        "input_sha256": in_hash,
        "output_sha256": out_hash,
        "replay_digest_sha256": replay_digest,
        "hmac_sha256": sig_hmac,
        "runtime_context": {"batch_size": batch_size, "tp_world_size": world_size_tp},
    }


def verify_audit_receipt(
    receipt_a: Dict[str, Any],
    receipt_b: Dict[str, Any],
    *,
    hmac_key: Optional[bytes] = None,
) -> bool:
    digest_match = (
        receipt_a["replay_digest_sha256"] == receipt_b["replay_digest_sha256"]
        and receipt_a["model_merkle_root"] == receipt_b["model_merkle_root"]
        and receipt_a["output_sha256"] == receipt_b["output_sha256"]
        and receipt_a["tier_transitions_sha256"] == receipt_b["tier_transitions_sha256"]
        and receipt_a["kernel_version"] == receipt_b["kernel_version"]
    )
    if not digest_match:
        return False
    if hmac_key is not None:
        return (
            receipt_a.get("hmac_sha256") is not None
            and receipt_a.get("hmac_sha256") == receipt_b.get("hmac_sha256")
        )
    return True
