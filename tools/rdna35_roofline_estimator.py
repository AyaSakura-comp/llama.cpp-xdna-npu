#!/usr/bin/env python3
"""
RDNA 3.5 (gfx1151 / Radeon 8060S Strix Halo) Microarchitectural Roofline
& Instruction-Scheduling Estimator for LLM Prefill & Decode Kernels.

Calibrated against direct silicon microbenchmarks on AMD Radeon 8060S
(20 WGPs / 40 CUs / 80 SIMD32s, 32 MiB MALL, 2 MiB L2, 256-bit LPDDR5X-8000
with 16 x 256 B sub-channels / 4 KiB interleave period) and grounded in the
RDNA 3.5 ISA & LLVM AMDGPU scheduling model.

Usage:
  # 1. Prefill compute-bound schedule study
  python3 rdna35_roofline_estimator.py --schedule-study

  # 2. Decode memory-bound + compute-overlap roofline study (DRAM/Bank/MALL/DMA)
  python3 rdna35_roofline_estimator.py --decode-study

  # 3. Audit a real rocprofv3 Prefill trace
  python3 rdna35_roofline_estimator.py --db /path/to/prefill_results.db --slice auto --tokens 21151

  # 4. Audit a real rocprofv3 Decode trace (No-MTP or MTP)
  python3 rdna35_roofline_estimator.py --decode-db /path/to/decode_results.db [--mtp]

  # 5. Simulate a custom Prefill GEMM tile / schedule
  python3 rdna35_roofline_estimator.py --simulate --name "My Q4_K WMMA" \
      --tile 64x128x64 --waves 2x4 --dtype f16 --wbytes 0.5625 --abytes 2.0 \
      --double-buf --dequant-valu 55

  # 6. Compare two exported roofline JSON snapshots side-by-side
  python3 rdna35_roofline_estimator.py --compare BASE.json OPT.json
"""

import argparse
import collections
import dataclasses
import json
import math
import sqlite3
import sys
from typing import Dict, List, Optional, Tuple


def _interp_curve(x: float, pts: Tuple[Tuple[float, float], ...]) -> float:
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


# =============================================================================
# 1. RDNA 3.5 (gfx1151 / Radeon 8060S) Hardware Specification & Silicon Roofs
# =============================================================================
@dataclasses.dataclass(frozen=True)
class RDNA35Arch:
    name: str = "AMD Radeon 8060S (gfx1151 / RDNA 3.5 Strix Halo)"
    # [Official ISA / Topology]
    num_wgp: int = 20
    num_cu: int = 40
    num_simd32: int = 80
    wave_size: int = 32
    max_waves_per_simd: int = 16
    # [Official ISA / Compiler: Feature1_5xVGPRs on gfx1151]
    vgpr_file_kb_per_simd: int = 192
    vgpr_slots_per_simd: int = 1536        # 192 KiB / (32 lanes * 4 B)
    vgpr_alloc_granularity: int = 24       # wave32 VGPR granularity
    vgpr_max_per_thread: int = 256
    # [Official ISA / Topology]
    lds_bytes_per_wgp: int = 128 * 1024    # 128 KiB / WGP (2x 32-bank groups)
    lds_max_bytes_per_wg: int = 64 * 1024  # 64 KiB max per work-group
    lds_banks_per_group: int = 32
    l2_bytes: int = 2 * 1024 * 1024        # 2 MiB L2
    mall_bytes: int = 32 * 1024 * 1024     # 32 MiB MALL / Infinity Cache
    # [Measured Silicon on Radeon 8060S @ 2.90 GHz DPM2, ~2.64 GHz full-chip TDP]
    boost_clk_ghz: float = 2.90
    sustained_clk_ghz: float = 2.64
    wmma_f16_tflops: float = 54.06         # v_wmma_f32_16x16x16_f16 (32 cyc/inst/SIMD32)
    wmma_bf16_tflops: float = 54.53        # v_wmma_f32_16x16x16_bf16 (32 cyc/inst/SIMD32)
    wmma_iu8_tops: float = 55.14           # v_wmma_i32_16x16x16_iu8 (32 cyc/inst/SIMD32)
    wmma_iu4_tops: float = 109.32          # v_wmma_i32_16x16x16_iu4 (16 cyc/inst/SIMD32)
    valu_dot4_tops: float = 29.06          # v_dot4_i32_iu8 (2 cyc/inst/SIMD32)
    valu_fma_tflops: float = 14.38         # v_fmac_f32 single-issue (1 cyc/inst/SIMD32)
    valu_vopd_tflops: float = 27.50        # v_dual_fmac_f32 conflict-free dual-issue ceiling
    # [Measured Silicon Memory Hierarchy Bandwidth Roofs, GB/s]
    lds_bw_gbs: float = 9878.0             # 0-conflict ds_load_b128 co-issued (~10 TB/s)
    l2_bw_gbs: float = 6117.0              # 1 MiB working set read
    mall_bw_gbs: float = 978.6             # 16-32 MiB working set read (direct peak)
    mall_retained_nt_gbs: float = 830.6    # 24 MiB hot set after 128 MiB NT(slc/dlc) weight stream (97.9% retained)
    mall_evicted_def_gbs: float = 220.3    # 24 MiB hot set after 128 MiB default weight stream (evicted to DRAM!)
    dram_read_gbs: float = 242.8           # 256 MiB LPDDR5X-8000 NT b128 peak read
    dram_write_gbs: float = 216.6          # 256 MiB LPDDR5X-8000 NT b128 peak write
    dram_copy_gbs: float = 215.4           # 256 MiB 1R:1W NT turnaround
    dram_rw41_gbs: float = 241.4           # 256 MiB 4R:1W NT turnaround
    # [Inferred LPDDR5X-8000 Channel/Bank Geometry from Stride & Permutation Probes]
    cacheline_bytes: int = 128             # sector/line coalescing granule (16B->128B drops 8x, flat at 256B)
    subchannel_granule_bytes: int = 256    # sub-channel interleave granule (bit 8)
    num_subchannels: int = 16              # 16 x 16-bit LPDDR5X sub-channels (256-bit bus)
    subchannel_period_bytes: int = 4096    # 16 * 256 B = 4 KiB aliasing & DRAM page boundary (7.0x penalty)
    # [Measured Silicon Pointer-Chase Latencies (ns & cycles @ 2.90 GHz)]
    lat_l0_ns: float = 15.4
    lat_l1_ns: float = 41.6
    lat_l2_ns: float = 79.0
    lat_mall_16m_ns: float = 143.1
    lat_mall_28m_ns: float = 206.1
    lat_dram_ns: float = 274.7             # ~797 cyc @ 2.90 GHz (256B stride)
    lat_dram_4kb_tlb_ns: float = 531.1     # ~1540 cyc @ 2.90 GHz (4KB page/row-buffer miss)
    # [Measured Silicon WMMA + LDS co-issue derating: (ds_load_b128 / WMMA) -> TFLOP/s]
    wmma_lds_curve: Tuple[Tuple[float, float], ...] = (
        (0.0, 54.06),
        (1.0, 48.06),
        (2.0, 42.27),
        (4.0, 39.51),
    )
    # [Measured Silicon Little's Law MLP Saturation Curve: (KiB in-flight) -> DRAM GB/s]
    mlp_curve: Tuple[Tuple[float, float], ...] = (
        (4.0,    6.7),
        (16.0,  24.3),
        (32.0,  53.0),
        (40.0,  70.9),
        (80.0, 141.6),
        (160.0, 234.8),
        (320.0, 242.8),
    )
    # [Measured Silicon Full-256MiB Random-Row Burst Curve: (contiguous bytes/wave) -> DRAM GB/s]
    random_burst_curve: Tuple[Tuple[float, float], ...] = (
        (512.0,   155.6),
        (1024.0,  165.8),
        (2048.0,  183.3),
        (4096.0,  237.2),
        (8192.0,  235.1),
        (16384.0, 210.4),
    )
    # [Measured UMA / SDMA / Dispatch Floors]
    uma_host_pinned_read_gbs: float = 216.6
    sdma_h2d_gbs: float = 76.5             # 64 MiB H2D SDMA ceiling (84% serialized with GPU DRAM!)
    sdma_d2d_mall_gbs: float = 674.1       # 16 MiB D2D inside MALL
    sdma_d2d_dram_gbs: float = 215.4       # 64 MiB D2D in DRAM
    sdma_fixed_us: float = 5.0             # small H2D/D2H fixed DMA latency
    sdma_gpu_overlap: float = 0.16         # only 16% overlap during concurrent GPU DRAM streaming
    dispatch_floor_us: float = 1.74        # back-to-back empty HIP dispatch gap
    # [Derived Prefill Microarchitectural Latencies (cycles @ ~2.7 GHz)]
    lat_wmma_cycles: float = 32.0
    lat_wmma_d_to_a_penalty: float = 12.0
    lat_lds_cycles: float = 24.0
    lat_l2_cycles: float = 140.0
    lat_mall_cycles: float = 220.0
    lat_dram_cycles: float = 380.0
    lat_barrier_cycles: float = 40.0

    def vgpr_occupancy_waves_per_simd(self, vgprs: int) -> int:
        if vgprs <= 0:
            return self.max_waves_per_simd
        alloc = ((vgprs + self.vgpr_alloc_granularity - 1) // self.vgpr_alloc_granularity) * self.vgpr_alloc_granularity
        return min(self.max_waves_per_simd, self.vgpr_slots_per_simd // alloc)

    def wg_occupancy_per_wgp(self, vgprs: int, lds_bytes: int, wg_threads: int) -> Tuple[int, int, str]:
        """Return (wgs_per_wgp, waves_per_simd, limiter)."""
        waves_per_wg = max(1, (wg_threads + self.wave_size - 1) // self.wave_size)
        max_waves_wgp_vgpr = self.vgpr_occupancy_waves_per_simd(vgprs) * 4
        max_wgs_vgpr = max_waves_wgp_vgpr // waves_per_wg
        max_wgs_lds = (self.lds_bytes_per_wgp // lds_bytes) if lds_bytes > 0 else 32
        max_wgs_slot = (self.max_waves_per_simd * 4) // waves_per_wg
        wgs = max(1, min(max_wgs_vgpr, max_wgs_lds, max_wgs_slot, 32))
        waves_per_simd = (wgs * waves_per_wg) / 4.0
        if wgs == max_wgs_lds and max_wgs_lds < max_wgs_vgpr:
            lim = "LDS"
        elif wgs == max_wgs_vgpr and max_wgs_vgpr < max_wgs_slot:
            lim = "VGPR"
        else:
            lim = "WaveSlot"
        return wgs, int(round(waves_per_simd)), lim

    def wmma_effective_tflops(self, ds_b128_per_wmma: float, dtype: str = "f16") -> float:
        scale = 1.0
        if dtype == "bf16":
            scale = self.wmma_bf16_tflops / self.wmma_f16_tflops
        elif dtype == "iu8":
            scale = self.wmma_iu8_tops / self.wmma_f16_tflops
        elif dtype == "iu4":
            scale = self.wmma_iu4_tops / self.wmma_f16_tflops
        return _interp_curve(ds_b128_per_wmma, self.wmma_lds_curve) * scale

    def mlp_effective_dram_gbs(self, in_flight_kb: float) -> float:
        return _interp_curve(in_flight_kb, self.mlp_curve)

    def burst_effective_dram_gbs(self, burst_bytes_per_wave: float) -> float:
        if burst_bytes_per_wave <= 0:
            return self.dram_read_gbs
        return _interp_curve(burst_bytes_per_wave, self.random_burst_curve)

    def ridge_point(self, compute_tflops: float, bw_gbs: float) -> float:
        return (compute_tflops * 1e3) / bw_gbs


ARCH = RDNA35Arch()


# =============================================================================
# 2. Prefill Compute-Bound Instruction-Scheduling Estimator
# =============================================================================
@dataclasses.dataclass
class GEMMScheduleConfig:
    name: str
    BM: int
    BN: int
    BK: int
    waves_m: int
    waves_n: int
    wmma_dtype: str          # "f16", "bf16", "iu8", "iu4"
    weight_bytes_per_elem: float
    act_bytes_per_elem: float
    double_buf_lds: bool
    sw_pipelined: bool
    dequant_valu_per_thread_per_slab: int
    rescale_valu_per_wave_per_slab: int
    lds_pad_elems: int = 8
    act_in_mall: bool = True
    weights_in_mall: bool = False
    barriers_per_slab: Optional[int] = None
    extra_vgprs: int = 24
    spill_bytes: int = 0


def analyze_gemm_schedule(cfg: GEMMScheduleConfig, arch: RDNA35Arch = ARCH) -> Dict:
    nw = cfg.waves_m * cfg.waves_n
    wg_threads = nw * arch.wave_size
    wm = cfg.BM // cfg.waves_m
    wn = cfg.BN // cfg.waves_n
    tm = max(1, wm // 16)
    tn = max(1, wn // 16)
    tk = max(1, cfg.BK // 16)

    wmmas_per_ks = tm * tn
    wmmas_per_slab_per_wave = wmmas_per_ks * tk
    flops_per_wg_slab = 2.0 * cfg.BM * cfg.BN * cfg.BK

    lds_elem_b = 1 if cfg.wmma_dtype == "iu8" else (0.5 if cfg.wmma_dtype == "iu4" else 2)
    lds_single = int((cfg.BM + cfg.BN) * (cfg.BK + cfg.lds_pad_elems) * lds_elem_b)
    lds_total = lds_single * (2 if cfg.double_buf_lds else 1)

    frag_vgprs = 4 if cfg.wmma_dtype == "iu8" else (2 if cfg.wmma_dtype == "iu4" else 8)
    ds_b128_per_frag = frag_vgprs / 4.0
    ds_b128_per_ks = (tm + tn) * ds_b128_per_frag
    ds_b128_per_wmma = ds_b128_per_ks / max(1, wmmas_per_ks)

    acc_vgprs = tm * tn * 8
    ab_vgprs = (tm + min(2, tn)) * frag_vgprs
    if cfg.sw_pipelined and not cfg.double_buf_lds:
        a_prefetch_regs = math.ceil((cfg.BM * cfg.BK * cfg.act_bytes_per_elem) / (wg_threads * 4.0))
        w_prefetch_regs = math.ceil((cfg.BN * cfg.BK * cfg.weight_bytes_per_elem) / (wg_threads * 4.0))
        prefetch_vgprs = a_prefetch_regs + w_prefetch_regs
    else:
        prefetch_vgprs = 8
    vgpr_est = acc_vgprs + ab_vgprs + prefetch_vgprs + cfg.extra_vgprs
    spill_risk = vgpr_est > arch.vgpr_max_per_thread
    vgpr_clamped = min(vgpr_est, arch.vgpr_max_per_thread)

    wgs_per_wgp, waves_per_simd, occ_lim = arch.wg_occupancy_per_wgp(vgpr_clamped, lds_total, wg_threads)

    waves_per_simd_per_wg = nw / 4.0
    wmma_cyc_per_inst = 16.0 if cfg.wmma_dtype == "iu4" else 32.0
    t_wmma_cyc = wmmas_per_slab_per_wave * waves_per_simd_per_wg * wmma_cyc_per_inst

    peak_wmma = arch.wmma_iu4_tops if cfg.wmma_dtype == "iu4" else (
        arch.wmma_iu8_tops if cfg.wmma_dtype == "iu8" else (
            arch.wmma_bf16_tflops if cfg.wmma_dtype == "bf16" else arch.wmma_f16_tflops))
    eff_wmma = arch.wmma_effective_tflops(ds_b128_per_wmma, cfg.wmma_dtype)
    coissue_overhead = peak_wmma / eff_wmma
    t_compute_cyc = t_wmma_cyc * coissue_overhead

    dequant_cyc = cfg.dequant_valu_per_thread_per_slab * waves_per_simd_per_wg * 0.85
    rescale_cyc = cfg.rescale_valu_per_wave_per_slab * waves_per_simd_per_wg * 0.85

    if cfg.barriers_per_slab is not None:
        n_bar = cfg.barriers_per_slab
    elif cfg.double_buf_lds:
        n_bar = 1
    else:
        n_bar = 2
    barrier_cyc = n_bar * arch.lat_barrier_cycles * (1.0 if wgs_per_wgp == 1 else 0.5)

    bytes_w = cfg.BN * cfg.BK * cfg.weight_bytes_per_elem
    bytes_a = cfg.BM * cfg.BK * cfg.act_bytes_per_elem
    bw_w_wgp = (arch.mall_bw_gbs if cfg.weights_in_mall else arch.dram_read_gbs) / arch.num_wgp
    bw_a_wgp = (arch.mall_bw_gbs if cfg.act_in_mall else arch.dram_read_gbs) / arch.num_wgp
    t_mem_bw_cyc = (bytes_w / (bw_w_wgp / arch.sustained_clk_ghz)) + (bytes_a / (bw_a_wgp / arch.sustained_clk_ghz))
    mem_lat = arch.lat_mall_cycles if (cfg.act_in_mall and cfg.weights_in_mall) else arch.lat_dram_cycles

    if cfg.sw_pipelined:
        dequant_serialized = dequant_cyc * (0.35 if cfg.double_buf_lds else 0.90)
        spill_cyc = cfg.spill_bytes * 4.0 * waves_per_simd_per_wg
        slab_cyc = max(t_compute_cyc + rescale_cyc, t_mem_bw_cyc) + dequant_serialized + barrier_cyc + spill_cyc
    else:
        lat_exposed = mem_lat / max(1, wgs_per_wgp)
        slab_cyc = t_compute_cyc + rescale_cyc + dequant_cyc + max(t_mem_bw_cyc, lat_exposed) + barrier_cyc

    slab_time_s = slab_cyc / (arch.sustained_clk_ghz * 1e9)
    pred_tflops = min(peak_wmma, (flops_per_wg_slab * arch.num_wgp) / slab_time_s / 1e12)
    pct_roof = 100.0 * pred_tflops / peak_wmma

    return {
        "name": cfg.name,
        "tile": f"{cfg.BM}x{cfg.BN}x{cfg.BK} ({nw}w, {tm}x{tn}/w)",
        "lds_kb": round(lds_total / 1024.0, 1),
        "vgpr_est": vgpr_est,
        "spill_risk": spill_risk or (cfg.spill_bytes > 0),
        "wgs_per_wgp": wgs_per_wgp,
        "waves_per_simd": waves_per_simd,
        "occ_lim": occ_lim,
        "ds_b128_per_wmma": round(ds_b128_per_wmma, 2),
        "wmmas_per_wave_slab": wmmas_per_slab_per_wave,
        "t_wmma_cyc": round(t_wmma_cyc, 0),
        "t_mem_bw_cyc": round(t_mem_bw_cyc, 0),
        "slab_cyc": round(slab_cyc, 0),
        "pred_tflops": round(pred_tflops, 1),
        "pct_roof": round(pct_roof, 1),
    }


# =============================================================================
# 3. Decode Memory-Bound + Compute-Overlap Roofline Simulator
#    Models DRAM sub-channel aliasing, LPDDR5X row-buffer bursts, Little's Law
#    MLP saturation, MALL NT-protection, and simultaneous VALU compute overlap.
# =============================================================================
@dataclasses.dataclass
class DecodeKernelConfig:
    name: str
    total_mb_per_step: float          # total DRAM/MALL payload bytes per step (MB)
    calls_per_step: int               # number of dispatches per decode step
    grid_wgs: int                     # workgroups per dispatch
    wg_threads: int                   # threads per workgroup
    vgprs: int                        # VGPR count per thread
    lds_bytes: int                    # LDS bytes per workgroup
    load_width_bytes: int             # 16 (b128), 8 (b64), 4 (b32), 2 (b16)
    prefetch_u: int                   # in-flight loads per thread (1, 2, 4)
    valu_ops_per_16b: float           # VALU ops (dequant + FMA/dot4) per 16B loaded
    sw_pipelined: bool                # true if next load overlaps current VALU
    random_burst_bytes: float = 0.0   # contiguous burst bytes/wave (0 = sequential)
    thread_stride_bytes: int = 16     # adjacent-lane stride (16 = coalesced b128)
    mall_hit_frac: float = 0.0        # fraction of working set small enough for 32MiB MALL
    cold_weights_nt: bool = True      # whether cold streaming weights use NT (slc dlc)
    rw_write_frac: float = 0.0        # fraction of bytes that are DRAM writes
    setup_us_per_call: float = 0.0    # redundant per-WG setup / barrier / indirect-hop overhead
    red_copies: float = 1.0           # redundant DRAM reads (e.g. 3.0 if M=3 reads KV 3x!)


def analyze_decode_schedule(cfg: DecodeKernelConfig, arch: RDNA35Arch = ARCH) -> Dict:
    """
    Predict effective GB/s, ms/step, and primary hardware bottleneck for a
    memory-bound RDNA 3.5 decode kernel executing simultaneous compute.
    """
    wgs_per_wgp, waves_per_simd, occ_lim = arch.wg_occupancy_per_wgp(cfg.vgprs, cfg.lds_bytes, cfg.wg_threads)
    wgs_active = min(cfg.grid_wgs, wgs_per_wgp * arch.num_wgp)
    in_flight_kb = (wgs_active * cfg.wg_threads * cfg.load_width_bytes * cfg.prefetch_u) / 1024.0

    # 1. Little's Law MLP ceiling
    bw_mlp = arch.mlp_effective_dram_gbs(in_flight_kb)

    # 2. Load-width & 128B cache-line coalescing & 16x256B sub-channel aliasing
    lw_factor = {16: 1.00, 8: 0.99, 4: 0.92, 2: 0.48}.get(cfg.load_width_bytes, 0.85)
    coal_factor = 1.0 if cfg.thread_stride_bytes <= 16 else min(1.0, 16.0 / min(float(arch.cacheline_bytes), float(cfg.thread_stride_bytes)))
    if cfg.thread_stride_bytes >= 512 and (cfg.thread_stride_bytes % arch.subchannel_granule_bytes == 0):
        subch_alias = math.gcd(cfg.thread_stride_bytes // arch.subchannel_granule_bytes, arch.num_subchannels)
        subch_factor = 1.0 / float(subch_alias)
    else:
        subch_factor = 1.0

    # 3. LPDDR5X random-row burst efficiency (row-buffer activate + TLB knee @ 4096 B)
    burst_factor = arch.burst_effective_dram_gbs(cfg.random_burst_bytes) / arch.dram_read_gbs

    # 4. Read/Write turnaround derating
    if cfg.rw_write_frac >= 0.45:
        rw_factor = arch.dram_copy_gbs / arch.dram_read_gbs
    elif cfg.rw_write_frac >= 0.15:
        rw_factor = arch.dram_rw41_gbs / arch.dram_read_gbs
    else:
        rw_factor = 1.0

    bw_dram_eff = bw_mlp * lw_factor * coal_factor * subch_factor * burst_factor * rw_factor

    # 5. MALL (32 MiB) retention blending (NT slc/dlc preserves 97.9% vs default eviction!)
    mall_bw = arch.mall_retained_nt_gbs if cfg.cold_weights_nt else arch.mall_evicted_def_gbs
    m_frac = max(0.0, min(1.0, cfg.mall_hit_frac))
    bw_mem_eff = 1.0 / ((1.0 - m_frac) / max(1.0, bw_dram_eff) + m_frac / mall_bw)

    # 6. Memory-Bound-During-Compute Overlap (calibrated against silicon Exp 5a/5c)
    #    Single-issue VALU throughput = 7,190 G-lane-ops/s (14.38 TF/s FMA)
    valu_gops_roof = arch.valu_fma_tflops * 500.0 * (min(4, max(1, waves_per_simd)) / 4.0)
    bw_compute_equiv = (valu_gops_roof * 16.0 / max(1e-3, cfg.valu_ops_per_16b)) if cfg.valu_ops_per_16b > 0 else 1e9

    t_mem_per_mb_us = 1000.0 / bw_mem_eff
    t_comp_per_mb_us = 1000.0 / bw_compute_equiv

    # Overlap efficiency depends on occupancy & SW-pipelining:
    if waves_per_simd >= 4:
        overlap = 0.96 if cfg.sw_pipelined else 0.85
    elif waves_per_simd >= 2:
        overlap = 0.85 if cfg.sw_pipelined else 0.65
    else:
        overlap = 0.72 if cfg.sw_pipelined else 0.45

    t_eff_per_mb_us = max(t_mem_per_mb_us, t_comp_per_mb_us) + (1.0 - overlap) * min(t_mem_per_mb_us, t_comp_per_mb_us)
    # Effective traffic includes redundant multi-token copies (e.g. M=3 QSA reading KV 3x)
    actual_mb = cfg.total_mb_per_step * cfg.red_copies
    kernel_ms = (actual_mb * t_eff_per_mb_us + cfg.calls_per_step * cfg.setup_us_per_call) / 1000.0
    dispatch_ms = (cfg.calls_per_step * arch.dispatch_floor_us) / 1000.0
    eff_gbs = (cfg.total_mb_per_step / kernel_ms) if kernel_ms > 0 else 0.0

    # Diagnose dominant limiter
    if cfg.red_copies > 1.2:
        limiter = f"RedundRead({cfg.red_copies:.1f}x)"
    elif subch_factor < 0.99:
        limiter = "SubChAlias"
    elif lw_factor < 0.75:
        limiter = f"NarrowLoad(b{cfg.load_width_bytes*8})"
    elif bw_mlp < 0.85 * arch.dram_read_gbs:
        limiter = f"LowMLP({in_flight_kb:.0f}KB)"
    elif burst_factor < 0.85:
        limiter = f"RowBurst({cfg.random_burst_bytes:.0f}B)"
    elif t_comp_per_mb_us > 0.5 * t_mem_per_mb_us:
        limiter = "VALU+MemOverlap"
    elif m_frac > 0.2 and not cfg.cold_weights_nt:
        limiter = "MALL-Evicted"
    else:
        limiter = "DRAM-Saturated"

    return {
        "name": cfg.name,
        "occ": f"{wgs_per_wgp}g/{waves_per_simd}w({occ_lim})",
        "in_flight_kb": round(in_flight_kb, 0),
        "bw_mem_gbs": round(bw_mem_eff, 1),
        "eff_gbs": round(eff_gbs, 1),
        "pct_dram": round(100.0 * eff_gbs / arch.dram_read_gbs, 1),
        "kernel_ms": round(kernel_ms, 3),
        "dispatch_ms": round(dispatch_ms, 3),
        "limiter": limiter,
    }


def print_decode_study():
    print("=" * 124)
    print("RDNA 3.5 DECODE MEMORY-BOUND + COMPUTE-OVERLAP DESIGN SPACE STUDY (Bank / Burst / MLP / MALL / SWPipe)")
    print("=" * 124)
    configs = [
        # Baseline bottlenecks measured in Qwen4-35B-A3B 20K Decode
        DecodeKernelConfig("BASE: QSA Decode M=3 (b16 V, 3x KV read)",  62.9, 10,  84, 256,  48, 10547,  2, 1,  40.0, False, random_burst_bytes=512,  setup_us_per_call=15.0, red_copies=2.4),
        DecodeKernelConfig("OPT:  QSA Decode M=3 (b128 V, Union KV)",   62.9, 10,  80, 256,  72, 16384, 16, 2,  48.0, True,  random_burst_bytes=2048, mall_hit_frac=0.25, cold_weights_nt=True, setup_us_per_call=4.0),
        DecodeKernelConfig("BASE: HC Up+Pre M=3 (136B burst, 2048x q)", 89.1, 80, 512, 128,  96,     0,  4, 1, 160.0, False, random_burst_bytes=512,  setup_us_per_call=6.0),
        DecodeKernelConfig("OPT:  HC Up+Pre M=3 (LDS y, 4KB burst, NT)",89.1, 80, 128, 128,  64,  3072,  8, 2,  48.0, True,  random_burst_bytes=4096, cold_weights_nt=True, setup_us_per_call=0.5),
        DecodeKernelConfig("BASE: Lightning Indexer (1-hop, 13.6M ev)", 13.6, 10, 332, 256,  48,  8256, 16, 1,  32.0, False, random_burst_bytes=512,  mall_hit_frac=0.90, cold_weights_nt=False, setup_us_per_call=32.0),
        DecodeKernelConfig("OPT:  Lightning Indexer (SWPipe+NT MALL)",  13.6, 10,  80, 256,  64,  6144, 16, 2,  32.0, True,  random_burst_bytes=4096, mall_hit_frac=0.90, cold_weights_nt=True,  setup_us_per_call=3.0),
        DecodeKernelConfig("BASE: ShExp Gate+Up M=3 (168 VGPR, 1KB)",   44.6, 40, 128, 128, 168,     0,  4, 2,  96.0, True,  random_burst_bytes=1088, cold_weights_nt=False, setup_us_per_call=2.5),
        DecodeKernelConfig("OPT:  ShExp Gate+Up M=3 (NT + 2-row/4KB)",  44.6, 40,  64, 128,  96,     0,  8, 2,  64.0, True,  random_burst_bytes=4352, cold_weights_nt=True,  setup_us_per_call=0.5),
        DecodeKernelConfig("BASE: MoE Gate+Up M=1 (no-NT, 1152B)",     390.1, 40,1024, 128,  88,     0,  4, 2,  48.0, True,  random_burst_bytes=1152, mall_hit_frac=0.15, cold_weights_nt=False),
        DecodeKernelConfig("OPT:  MoE Gate+Up M=1 (NT+MALL Arena)",    390.1, 40, 512, 128,  88,     0,  8, 2,  48.0, True,  random_burst_bytes=4096, mall_hit_frac=0.25, cold_weights_nt=True),
        DecodeKernelConfig("REF:  LM Head MXFP4 (270MB, 248K rows)",   270.2,  1,62080,128,  64,     0,  8, 2,  24.0, True,  random_burst_bytes=4096, cold_weights_nt=True),
    ]
    hdr = f"{'Decode Kernel Design':<42} {'Occ':<14} {'MLP_KB':>6} {'MemRoof':>7} {'EffGB/s':>7} {'%DRAM':>6} {'KernMs':>7} {'DispMs':>6} {'Primary Limiter'}"
    print(hdr)
    print("-" * len(hdr))
    for c in configs:
        r = analyze_decode_schedule(c)
        print(f"{r['name']:<42} {r['occ']:<14} {r['in_flight_kb']:6.0f} {r['bw_mem_gbs']:7.1f} {r['eff_gbs']:7.1f} {r['pct_dram']:5.1f}% {r['kernel_ms']:7.3f} {r['dispatch_ms']:6.3f} {r['limiter']}")
    print()


# =============================================================================
# 4. Qwen4-35B-A3B Prefill & Decode Analytical Roofline Mappers (rocprofv3 DB)
# =============================================================================
def build_qwen4_prefill_roofline_table(
    db_path: str,
    slice_range: str = "auto",
    n_tokens: int = 21151,
) -> Tuple[List[Dict], float, float]:
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    kt = [t for t in tables if t.startswith("rocpd_kernel_dispatch")][0]
    sym = [t for t in tables if t.startswith("rocpd_info_kernel_symbol")][0]

    rows = cur.execute(f"""
        SELECT k.start, k.end, s.display_name, k.group_segment_size, k.private_segment_size,
               s.arch_vgpr_count, k.workgroup_size_x * k.workgroup_size_y * k.workgroup_size_z
        FROM {kt} k JOIN {sym} s ON k.kernel_id = s.id
        ORDER BY k.start
    """).fetchall()
    con.close()

    if slice_range == "all":
        prefill = rows
    elif slice_range == "auto":
        s0 = 0
        for idx in range(1, min(len(rows), 2000)):
            if (rows[idx][0] - rows[idx - 1][1]) / 1e6 > 200.0:
                s0 = idx
        prefill = rows[s0:]
    else:
        s0, s1 = [int(x) for x in slice_range.split(":")]
        prefill = rows[s0:s1]

    if not prefill:
        raise ValueError(f"Empty dispatch slice '{slice_range}' in {db_path}")

    span_ms = (prefill[-1][1] - prefill[0][0]) / 1e6
    busy_ms = sum(r[1] - r[0] for r in prefill) / 1e6

    cats = collections.defaultdict(lambda: {"ms": 0.0, "n": 0, "vgpr": 0, "lds": 0, "spill": 0, "wg": 0})

    def classify(name: str) -> str:
        if ("mul_mat_q<" in name and ", true, false>" in name) or "wmma_moe_gate_up_swiglu" in name:
            return "MoE Gate+Up+SwiGLU"
        if ("mul_mat_q<" in name and ", false, false>" in name) or "wmma_moe_down_kernel" in name:
            return "MoE Down"
        if "quantize_mmq_q8_1" in name:
            return "MoE Act Quantize (q8_1)"
        if "moe_reduce_compact_bf16" in name or "wmma_moe_reduce_compact_bf16" in name:
            return "MoE Weighted Reduce (BF16)"
        if "wmma_gemm_f16_q8_bk64_128x256" in name or "wmma_gemm_f16_q8_db32_128x256" in name or "wmma_gemm_f16_q5k_bk64_128x256" in name:
            return "Dense Q8/Q5K WMMA (128x256)"
        if "pack_act_f16_padded" in name or "pack_rms_norm_sigmul_128_f16_padded" in name:
            return "Dense Act Pre-Pack (FP16)"
        if "wmma_hc_up_pre_gated" in name:
            return "HC Up + Pre-Gated WMMA"
        if "wmma_gemm_f32_q8_1pass_32x272" in name or "wmma_gemm_f16_q8_1pass_64x272" in name or "wmma_splitk_reduce_f32" in name:
            return "HC Down-Inject WMMA"
        if "wmma_gemm_swiglu_quant" in name or "wmma_gemm_swiglu_f16_q8_128x128" in name:
            return "Shared Expert SwiGLU WMMA"
        if ("wmma_gemm_bf16x2" in name or "wmma_gemm_quant_kernel" in name or
                "wmma_gemm_f16_f32_bk64_64x256" in name or "wmma_gemm_bf16_f32_bk64_128x256" in name or
                "wmma_gemm_f16_q8_bk64_64x64" in name):
            return "Other Dense WMMA (BF16/Q)"
        if "shexp_gate_mul_add_prefill" in name:
            return "Elementwise Add/Mul Bcast"
        if "flash_attn_prefill_" in name or "compact_mask_gfx1151" in name or "pack_q_hi16_gfx1151" in name or "flash_attn_ext_f16" in name:
            return "QSA FlashAttn (Sparse+Dense)"
        if "gdn_single" in name:
            return "GDN Chunkwise MMA (30L)"
        if "dsv4_hc_post_rms_norm_f16_strip" in name:
            return "HC Post+RMSNorm Strip (MALL)"
        if "dsv4_hc_post" in name:
            return "HC Post Residual (hc=4)"
        if "rms_norm_f32" in name and "512" in name:
            return "HC RMSNorm (8192 F32)"
        if "rms_norm_f32" in name or "rms_norm_mul_rope" in name:
            return "Head/Layer RMSNorm + RoPE"
        if "ssm_conv4" in name or "ple_dilated_conv" in name or "replay_conv_update_hist" in name:
            return "GDN/PLE Causal Conv1D"
        if "lightning_indexer" in name or "top_k_" in name:
            return "QSA Lightning Indexer + TopK"
        if "Cijk_" in name or "im2col_1d_single_ic" in name or "cpy_scalar_transpose" in name:
            return "PLE Conv1D Unfused (rocBLAS)"
        if "k_bin_bcast" in name:
            return "Elementwise Add/Mul Bcast"
        return "Other Misc Kernels"

    for r in prefill:
        c = classify(r[2])
        a = cats[c]
        a["ms"] += (r[1] - r[0]) / 1e6
        a["n"] += 1
        a["vgpr"] = max(a["vgpr"], r[5])
        a["lds"] = max(a["lds"], r[3])
        a["spill"] = max(a["spill"], r[4])
        a["wg"] = max(a["wg"], r[6])

    M = float(n_tokens)
    ub = max(1.0, math.ceil(M / 4096.0))
    moe_gu_tflops = 41 * 2 * (M * 8) * 2048 * 512 * 2 / 1e12
    moe_gu_bytes_gb = (41 * ub * 2 * 256 * 2048 * 512 * 0.58 + 41 * M * 2048 * 4 + 41 * M * 8 * 512 * 4) / 1e9
    moe_dn_tflops = 41 * (M * 8) * 512 * 2048 * 2 / 1e12
    moe_dn_bytes_gb = (41 * ub * 256 * 512 * 2048 * 0.71 + 41 * M * 8 * 512 * 2 + 41 * M * 8 * 2048 * 2) / 1e9
    dense_q8_ops_per_tok = 2.0 * (
        30 * (2048 * 12288 + 4096 * 2048) +
        10 * (2048 * 8192 + 2 * 2048 * 512 + 4096 * 2048) +
        40 * (512 * 2048)
    )
    dense_q8_tflops = M * dense_q8_ops_per_tok / 1e12
    dense_q8_w_bytes_gb = ub * (dense_q8_ops_per_tok / 2.0) * 1.0625 / 1e9
    dense_q8_io_gb = (M * (30 * (2048 + 12288 + 4096 + 2048) + 10 * (2048 + 8192 + 4096 + 2048) + 40 * (512 + 2048)) * 4) / 1e9
    hc_dn_tflops = 80 * 2.0 * M * 8192 * 260 / 1e12
    hc_dn_bytes_gb = (80 * M * (8192 + 260) * 4 + 80 * ub * 8192 * 260 * 1.0625) / 1e9
    hc_up_tflops = 80 * 2.0 * M * 256 * 8192 / 1e12
    hc_up_bytes_gb = (80 * M * (256 + 8192 + 2048) * 4 + 80 * ub * 256 * 8192 * 1.0625) / 1e9
    shexp_tflops = 40 * 2 * 2.0 * M * 2048 * 512 / 1e12
    shexp_bytes_gb = (40 * M * (2048 + 512) * 4 + 40 * ub * 2 * 2048 * 512 * 1.0625) / 1e9
    gdn_tflops = 30 * 32 * (M / 16.0) * (2 * 16 * 128 * 128 * 3 + 2 * 16 * 16 * 128 * 4) / 1e12
    gdn_bytes_gb = 30 * M * (4096 * 3 + 4096 + 64) * 4 / 1e9
    avg_union_kv = min(3700.0, M * 0.5) if M < 8192 else 3700.0
    fa_tflops = 11 * M * 16 * avg_union_kv * 256 * 4 / 1e12
    fa_bytes_gb = 11 * (M * 16 * 256 * 4 * 2 + M / 8 * avg_union_kv * 2 * 256 * 2 * 2) / 1e9
    hc_post_gb = 82 * M * (2048 + 8192 + 8192) * 4 / 1e9
    hc_norm_gb = 82 * M * (8192 + 8192) * 4 / 1e9
    pack_act_gb = (30 * M * (2048 * 6 + 4096 * 6) + 10 * M * (2048 * 6 + 4096 * 6) + 40 * M * 512 * 6) / 1e9
    moe_red_gb = 41 * M * (8 * 2048 * 2 + 2048 * 4) / 1e9

    specs = {
        "MoE Gate+Up+SwiGLU":           (moe_gu_tflops,  moe_gu_bytes_gb, ARCH.wmma_f16_tflops, ARCH.dram_read_gbs, "FP16 WMMA BM=64 u32x4 SW-pipelined"),
        "MoE Down":                     (moe_dn_tflops,  moe_dn_bytes_gb, ARCH.wmma_bf16_tflops, ARCH.dram_read_gbs, "BF16 WMMA BM=64 u32x4 SW-pipelined"),
        "MoE Act Quantize (q8_1)":      (0.0,            35.0,            ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "Eliminated by FP16 WMMA MoE"),
        "MoE Weighted Reduce (BF16)":   (0.0,            moe_red_gb,      ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "Deterministic BF16 compact reduce"),
        "Dense Q8/Q5K WMMA (128x256)":  (dense_q8_tflops, dense_q8_w_bytes_gb + dense_q8_io_gb, ARCH.wmma_f16_tflops, ARCH.dram_read_gbs, "BK=64 4x4/w zero-spill + packed FP16 dequant"),
        "Dense Act Pre-Pack (FP16)":    (0.0,            pack_act_gb,     ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "2-entry LRU cache + fused GDN Norm+Pack"),
        "HC Up + Pre-Gated WMMA":       (hc_up_tflops,   hc_up_bytes_gb,  ARCH.wmma_f16_tflops, ARCH.mall_bw_gbs,   "aligned4 Q8_0 + MALL strip xn_f16 + NT Mixed"),
        "HC Down-Inject WMMA":          (hc_dn_tflops,   hc_dn_bytes_gb,  ARCH.wmma_f16_tflops, ARCH.mall_bw_gbs,   "64x272 Split-K (40 WGs) reads strip xn_f16"),
        "Shared Expert SwiGLU WMMA":    (shexp_tflops,   shexp_bytes_gb,  ARCH.wmma_f16_tflops, ARCH.dram_read_gbs, "128x128 BK=64 MALL X16 zero-spill"),
        "QSA FlashAttn (Sparse+Dense)": (fa_tflops,      fa_bytes_gb,     ARCH.wmma_f16_tflops, ARCH.dram_read_gbs, "8w NTOK=16 + raw mask SW-pipelining"),
        "GDN Chunkwise MMA (30L)":      (gdn_tflops,     gdn_bytes_gb,    ARCH.wmma_f16_tflops, ARCH.dram_read_gbs, "C=32 dual-A FP16 WMMA + v_exp_f32 + NT out"),
        "HC Post+RMSNorm Strip (MALL)": (0.0,            hc_post_gb,      ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "Fused HC Post(NT load+store)+RMSNorm -> xn_f16"),
        "HC Post Residual (hc=4)":      (0.0,            hc_post_gb,      ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "Unfused baseline HC Post"),
        "HC RMSNorm (8192 F32)":        (0.0,            hc_norm_gb,      ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "Unfused baseline HC RMSNorm"),
    }

    results = []
    for cname, data in sorted(cats.items(), key=lambda x: -x[1]["ms"]):
        ms = data["ms"]
        wgs_wgp, w_simd, lim = ARCH.wg_occupancy_per_wgp(data["vgpr"], data["lds"], data["wg"])
        if cname in specs:
            tf, gb, c_roof, b_roof, note = specs[cname]
            t_comp_ms = (tf / c_roof) * 1e3 if tf > 0 else 0.0
            t_mem_ms = (gb / b_roof) * 1e3 if gb > 0 else 0.0
            floor_ms = max(t_comp_ms, t_mem_ms)
            bound = "WMMA" if t_comp_ms >= t_mem_ms else "DRAM"
            ach_tf = (tf / (ms * 1e-3)) if tf > 0 else 0.0
            ach_gb = (gb / (ms * 1e-3)) if gb > 0 else 0.0
            pct_roof = 100.0 * floor_ms / ms if ms > 0 else 0.0
            headroom_ms = max(0.0, ms - floor_ms * 1.25)
        else:
            tf = gb = floor_ms = ach_tf = ach_gb = pct_roof = headroom_ms = 0.0
            bound = "Mixed"
            note = ""
        results.append({
            "category": cname, "ms": ms, "pct_gpu": 100.0 * ms / busy_ms, "calls": data["n"],
            "vgpr": data["vgpr"], "lds_kb": data["lds"] / 1024.0, "spill": data["spill"],
            "occ": f"{wgs_wgp}wg/{w_simd}w({lim})", "tflops": tf, "bytes_gb": gb,
            "floor_ms": floor_ms, "bound": bound, "ach_tflops": ach_tf, "ach_gbs": ach_gb,
            "pct_roof": pct_roof, "headroom_ms": headroom_ms, "note": note,
        })
    return results, span_ms, busy_ms


def build_qwen4_decode_roofline_table(db_path: str, is_mtp: bool = False) -> Tuple[List[Dict], float, float, int, int]:
    """
    Parse a rocprofv3 rocpd SQLite trace of warm-KV Decode (No-MTP M=1 or MTP M=3),
    slice steady-state decode steps between LM head dispatches, and map every kernel
    family against calibrated RDNA 3.5 DRAM/MALL memory-bound roofs.
    """
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    kt = [t for t in tables if t.startswith("rocpd_kernel_dispatch")][0]
    sym = [t for t in tables if t.startswith("rocpd_info_kernel_symbol")][0]

    rows = cur.execute(f"""
        SELECT k.start, k.end, s.display_name, k.group_segment_size, k.private_segment_size,
               s.arch_vgpr_count, k.grid_size_x, k.grid_size_y,
               k.workgroup_size_x * k.workgroup_size_y * k.workgroup_size_z
        FROM {kt} k JOIN {sym} s ON k.kernel_id = s.id
        ORDER BY k.start
    """).fetchall()
    con.close()

    # Locate steady-state decode window robustly: find LM head dispatches (dense_q4_4w_swpipe_k, grid_x >= 1.5M)
    # whose predecessor is also a decode LM head (within 100..5000 dispatches), skipping prefill and warmup.
    all_lm = [i for i, r in enumerate(rows) if r[6] >= 1500000 and ("dense_q4" in r[2] or "dense_q8" in r[2] or "dense_q6" in r[2])]
    # Keep the final contiguous decode run where consecutive LM heads are separated by 500..4000 dispatches
    lm_run: List[int] = []
    if all_lm:
        lm_run = [all_lm[-1]]
        for idx in reversed(all_lm[:-1]):
            delta = lm_run[-1] - idx
            if 500 <= delta <= 4000:
                lm_run.append(idx)
            else:
                break
        lm_run.reverse()
    if len(lm_run) >= 5:
        dec = rows[lm_run[2] + 1 : lm_run[-1] + 1]
        n_steps = len(lm_run) - 3
    elif len(lm_run) >= 2:
        dec = rows[lm_run[0] + 1 : lm_run[-1] + 1]
        n_steps = len(lm_run) - 1
    else:
        gaps = [i for i in range(1, len(rows)) if (rows[i][0] - rows[i - 1][1]) / 1e6 > 400.0]
        dec = rows[gaps[-1]:] if gaps else rows
        n_steps = 1

    span_ms = (dec[-1][1] - dec[0][0]) / 1e6 / n_steps
    busy_ms = sum(r[1] - r[0] for r in dec) / 1e6 / n_steps
    dispatches_per_step = int(round(len(dec) / n_steps))

    cats = collections.defaultdict(lambda: {"ms": 0.0, "n": 0, "vgpr": 0, "lds": 0, "spill": 0, "wg": 0})

    def classify(r) -> str:
        nm, gx = r[2], r[6]
        if "dense_q4_4w_swpipe_k" in nm or "dense_q4_2r" in nm or "dense_q4_4w2r" in nm:
            if gx >= 1500000: return "LM Head (MXFP4 248Kx2K)"
            if gx == 98304:   return "GDN qkv_gate (MXFP4 12Kx2K)"
            if gx == 65536:   return "Attn Q (MXFP4 8Kx2K)"
            if gx == 16384 or "dense_q4_4w2r" in nm: return "Out+ShExpDown (MXFP4 2K)"
            if ", true," in nm: return "ShExp Gate+Up (MXFP4 512x2K)"
            return "Other Dense MXFP4"
        if "dense_q4_rows_4w_swpipe_k" in nm or "mul_mat_vec_q" in nm: return "Fallback mul_mat_vec_q (MTP)"
        if "dense_q4_splitk_swpipe_k" in nm: return "HC Down-Inject (MXFP4 SplitK)"
        if "hc_up_pre_gated_swpipe_k" in nm: return "HC Up+Pre-Gated (MXFP4 K=256)"
        if "moe_gate_up_swiglu" in nm:       return "MoE Gate+Up+SwiGLU (Q4K/5K/IQ4)"
        if "moe_down_dedup" in nm:           return "MoE Down (Q5K/Q6K)"
        if "moe_reduce_u_gl2" in nm or "quantize_glu_dedup" in nm: return "MoE GluQuant+Reduce Glue"
        if "quantize_y_and_moe_dedup" in nm: return "Act Q8_1 + MoE Dedup"
        if "topk_moe_cuda" in nm:            return "MoE TopK Router"
        if "dense_f32_nr_splitk" in nm or "dense_f32_nr_4w" in nm: return "MoE Router GEMV (F32)"
        if "qsa_decode_" in nm or "compact_mask" in nm: return "QSA Sparse FlashAttn (10L)"
        if "lightning_indexer" in nm:        return "QSA Lightning Indexer (10L)"
        if "top_k_radix" in nm:              return "QSA TopK Radix (10L)"
        if "gated_delta_net" in nm:          return "GDN State Recurrence (30L)"
        if "dense_bf16_" in nm:              return "Dense BF16 (PLE/LI/Misc)"
        if "dense_q5_K_" in nm or "dense_q8_0_" in nm or "dense_q6_K_" in nm: return "MTP Drafter Dense (Q5K/Q8)"
        if "hc_post_rms_norm_q8_1" in nm or "rms_norm" in nm: return "RMSNorm + Q8_1 Fuse"
        if "dsv4_hc_post" in nm:             return "HC Post Residual"
        if "shexp_gate_mul_add" in nm:       return "ShExp Gate+Mul+Add"
        if "ssm_conv" in nm:                 return "GDN/PLE Conv1D"
        if "copyBuffer" in nm or "cpy_" in nm or "k_get_rows" in nm or "k_set_rows" in nm or "concat_" in nm:
            return "Copy/GetRows/Concat/Cache"
        return "Other Glue / Elementwise"

    for r in dec:
        c = classify(r)
        a = cats[c]
        a["ms"] += (r[1] - r[0]) / 1e6 / n_steps
        a["n"] += 1
        a["vgpr"] = max(a["vgpr"], r[5])
        a["lds"] = max(a["lds"], r[3])
        a["spill"] = max(a["spill"], r[4])
        a["wg"] = max(a["wg"], r[8])

    u_moe = 20.0 if is_mtp else 8.0
    mb_est = {
        "LM Head (MXFP4 248Kx2K)":        (270.18, ARCH.dram_read_gbs),
        "GDN qkv_gate (MXFP4 12Kx2K)":    (30 * 12288 * 2048 * (17 / 32) / 1e6, ARCH.dram_read_gbs),
        "Attn Q (MXFP4 8Kx2K)":           (10 * 8192 * 2048 * (17 / 32) / 1e6,  ARCH.dram_read_gbs),
        "Out+ShExpDown (MXFP4 2K)":       ((40 * 2048 * 4096 + 40 * 2048 * 512) * (17 / 32) / 1e6, ARCH.dram_read_gbs),
        "ShExp Gate+Up (MXFP4 512x2K)":   (40 * 2 * 512 * 2048 * (17 / 32) / 1e6, ARCH.dram_read_gbs),
        "HC Down-Inject (MXFP4 SplitK)":  (80 * 260 * 8192 * (17 / 32) / 1e6,   ARCH.dram_read_gbs),
        "HC Up+Pre-Gated (MXFP4 K=256)":  (80 * 8192 * 256 * (17 / 32) / 1e6,   ARCH.dram_read_gbs),
        "MoE Gate+Up+SwiGLU (Q4K/5K/IQ4)":((24 * (144 / 256) + 8 * (176 / 256) + 8 * (136 / 256)) * u_moe * 2 * 512 * 2048 / 1e6, ARCH.dram_read_gbs),
        "MoE Down (Q5K/Q6K)":             ((32 * (176 / 256) + 8 * (210 / 256)) * u_moe * 2048 * 512 / 1e6, ARCH.dram_read_gbs),
        "MoE Router GEMV (F32)":          (40 * 256 * 2048 * 4 / 1e6, ARCH.dram_read_gbs),
        "GDN State Recurrence (30L)":     (30 * 32 * 128 * 128 * 4 * 2 / 1e6, ARCH.dram_copy_gbs),
        "QSA Sparse FlashAttn (10L)":     (10 * 2048 * 2 * 256 * 2 * 2 * (1.5 if is_mtp else 1.0) / 1e6, ARCH.dram_read_gbs),
        "QSA Lightning Indexer (10L)":    (10 * 5312 * 128 * 2 / 1e6, ARCH.mall_retained_nt_gbs),
    }

    results = []
    for c, a in sorted(cats.items(), key=lambda x: -x[1]["ms"]):
        ms_st = a["ms"]
        calls_st = a["n"] / n_steps
        wgs_wgp, w_simd, lim = ARCH.wg_occupancy_per_wgp(a["vgpr"], a["lds"], a["wg"])
        mb, roof_gbs = mb_est.get(c, (0.0, ARCH.dram_read_gbs))
        eff_gbs = (mb / ms_st) if (mb > 0 and ms_st > 0) else 0.0
        pct_rf = (100.0 * eff_gbs / roof_gbs) if eff_gbs > 0 else 0.0
        floor_ms = (mb / roof_gbs) if mb > 0 else 0.0
        results.append({
            "category": c,
            "ms": ms_st,
            "pct_span": 100.0 * ms_st / span_ms,
            "calls": calls_st,
            "us_per_call": (ms_st * 1e3 / calls_st) if calls_st > 0 else 0.0,
            "mb": mb,
            "eff_gbs": eff_gbs,
            "roof_gbs": roof_gbs,
            "pct_roof": pct_rf,
            "floor_ms": floor_ms,
            "vgpr": a["vgpr"],
            "lds_kb": a["lds"] / 1024.0,
            "spill": a["spill"],
            "occ": f"{wgs_wgp}wg/{w_simd}w({lim})",
        })
    return results, span_ms, busy_ms, n_steps, dispatches_per_step


# =============================================================================
# 5. Printers & CLI
# =============================================================================
def print_architecture_summary(arch: RDNA35Arch = ARCH):
    print("=" * 124)
    print(f"RDNA 3.5 MICROARCHITECTURAL ROOFLINE MODEL — {arch.name}")
    print("=" * 124)
    print(f"Topology [Official ISA]  : {arch.num_wgp} WGPs | {arch.num_cu} CUs | {arch.num_simd32} SIMD32s | Wave32")
    print(f"VGPR File [Feature1_5x]  : {arch.vgpr_file_kb_per_simd} KiB/SIMD32 ({arch.vgpr_slots_per_simd} slots, gran={arch.vgpr_alloc_granularity}, max={arch.vgpr_max_per_thread})")
    cliffs = [(v, arch.vgpr_occupancy_waves_per_simd(v)) for v in (96, 120, 144, 168, 192, 216, 240, 256)]
    print("VGPR Occupancy Cliffs    : " + " | ".join(f"<={v}:{w}w" for v, w in cliffs))
    print(f"LDS [Official ISA]       : {arch.lds_bytes_per_wgp//1024} KiB/WGP (64 KiB/WG cap, 2x32 banks) | Measured: {arch.lds_bw_gbs:.0f} GB/s")
    print(f"Compute Roofs [Measured] : FP16 WMMA={arch.wmma_f16_tflops:.2f} TF/s | BF16={arch.wmma_bf16_tflops:.2f} | IU8={arch.wmma_iu8_tops:.2f} | IU4={arch.wmma_iu4_tops:.2f} TOP/s | VALU FMA={arch.valu_fma_tflops:.2f} / VOPD={arch.valu_vopd_tflops:.1f} TF/s")
    print(f"Memory Roofs  [Measured] : L2={arch.l2_bw_gbs:.0f} | MALL={arch.mall_bw_gbs:.0f} (NT-kept={arch.mall_retained_nt_gbs:.0f} vs evicted={arch.mall_evicted_def_gbs:.0f}) | DRAM-R={arch.dram_read_gbs:.1f} | W={arch.dram_write_gbs:.1f} | 1R:1W={arch.dram_copy_gbs:.1f} GB/s")
    print(f"DRAM Geometry [Inferred] : {arch.cacheline_bytes}B line | {arch.num_subchannels}x {arch.subchannel_granule_bytes}B sub-channels ({arch.subchannel_period_bytes}B alias/page) | Lat: L0={arch.lat_l0_ns}ns L2={arch.lat_l2_ns}ns MALL={arch.lat_mall_16m_ns}ns DRAM={arch.lat_dram_ns}ns (4KB={arch.lat_dram_4kb_tlb_ns}ns)")
    print(f"MLP & Row-Burst [Meas.]  : MLP knee=160-320 KiB ({arch.dram_read_gbs:.1f} GB/s) | Rand-Burst: 512B={arch.burst_effective_dram_gbs(512):.0f} / 1KB={arch.burst_effective_dram_gbs(1024):.0f} / 4KB={arch.burst_effective_dram_gbs(4096):.0f} GB/s | SDMA H2D={arch.sdma_h2d_gbs:.1f} GB/s ({arch.sdma_fixed_us:.0f}us, 16% ovlp) | Launch={arch.dispatch_floor_us:.2f}us")
    print()


def print_schedule_rows(configs: List[GEMMScheduleConfig], title: str):
    print("=" * 116)
    print(title)
    print("=" * 116)
    hdr = f"{'Kernel Schedule Design':<46} {'Tile':<22} {'LDS':>5} {'VGPR':>4} {'Occ':>7} {'b128/W':>6} {'PredTF':>7} {'%Roof':>6}"
    print(hdr)
    print("-" * len(hdr))
    for c in configs:
        r = analyze_gemm_schedule(c)
        sp = "!" if r["spill_risk"] else " "
        print(f"{r['name']:<46} {r['tile']:<22} {r['lds_kb']:4.1f}K {r['vgpr_est']:3d}{sp} {r['wgs_per_wgp']}g/{r['waves_per_simd']}w {r['ds_b128_per_wmma']:6.2f} {r['pred_tflops']:6.1f}  {r['pct_roof']:5.1f}%")
    print()


def print_schedule_study():
    configs = [
        GEMMScheduleConfig("BASE: mmq.cu MoE Q5_K Down (J=128)",         128, 128, 128, 2, 4, "iu8",  0.69,   1.125, False, False, 140, 260, barriers_per_slab=4, extra_vgprs=40),
        GEMMScheduleConfig("BASE: mmq.cu MoE Q4_K G+U (J=64)",           64, 128, 128, 2, 2, "iu8",  0.56,   1.125, False, False, 160, 260, barriers_per_slab=4, extra_vgprs=40),
        GEMMScheduleConfig("BASE: wmma_128x256 Q8_0 (uint4 spill=16B)", 128, 256,  64, 2, 4, "f16",  1.0625, 2.0,   False, True,  240,   0, act_in_mall=True, extra_vgprs=44, spill_bytes=16),
        GEMMScheduleConfig("OPT: MoE FP16-WMMA Q4K/Q5K G+U (64x128x64)", 64, 128,  64, 2, 4, "f16",  0.60,   2.0,   True,  True,   55,   0, act_in_mall=True, extra_vgprs=24),
        GEMMScheduleConfig("OPT: MoE BF16-WMMA Q5K/Q6K Down (64x128x64)",64, 128,  64, 2, 4, "bf16", 0.70,   2.0,   True,  True,   65,   0, act_in_mall=True, extra_vgprs=24),
        GEMMScheduleConfig("OPT: Dense Q8_0 FP16-WMMA (128x256x64 pk16)",128,256,  64, 2, 4, "f16",  1.0625, 2.0,   False, True,   96,   0, act_in_mall=True, extra_vgprs=20),
        GEMMScheduleConfig("OPT: HC Down Split-K Q8_0 (64x272x64 MALL)",  64, 272,  64, 2, 4, "f16",  1.0625, 2.0,   False, True,   80,   0, act_in_mall=True, extra_vgprs=24),
    ]
    print_schedule_rows(configs, "RDNA 3.5 PREFILL INSTRUCTION-SCHEDULING DESIGN SPACE STUDY")


def print_roofline_audit(results: List[Dict], span_ms: float, busy_ms: float, n_tokens: int):
    print("=" * 124)
    print(f"QWEN4-35B-A3B PREFILL ROOFLINE AUDIT ({n_tokens} tokens | GPU Busy={busy_ms:.1f} ms | Span={span_ms:.1f} ms | Busy Est={n_tokens/(busy_ms/1e3):.1f} tok/s)")
    print("=" * 124)
    hdr = f"{'Kernel Family':<30} {'Meas':>7} {'%GPU':>5} {'Floor':>7} {'%Rf':>5} {'Bnd':>5} {'AchTF':>6} {'AchGB':>6} {'VGPR':>4} {'LDS':>5} {'SPL':>3} {'Occ':<14} {'Diagnosis'}"
    print(hdr)
    print("-" * len(hdr))
    tot_headroom = 0.0
    for r in results:
        if r["ms"] < 40.0 and r["category"] != "Other Misc Kernels":
            continue
        tot_headroom += r["headroom_ms"]
        print(f"{r['category']:<30} {r['ms']:7.1f} {r['pct_gpu']:5.1f} {r['floor_ms']:7.1f} {r['pct_roof']:5.1f} {r['bound']:>5} "
              f"{r['ach_tflops']:6.1f} {r['ach_gbs']:6.0f} {r['vgpr']:4d} {r['lds_kb']:4.1f}K {r['spill']:3d} {r['occ']:<14} {r['note']}")
    print("-" * len(hdr))
    print(f"Total Realistic Headroom (vs 80% Roofline per family): ~{tot_headroom:.0f} ms -> Projected: {busy_ms - tot_headroom:.0f} ms ({n_tokens/((busy_ms - tot_headroom)/1e3):.0f} tok/s)\n")


def print_decode_audit(results: List[Dict], span_ms: float, busy_ms: float, n_steps: int, dispatches: int, is_mtp: bool):
    mode = "MTP VERIFY (M=3)" if is_mtp else "PURE NO-MTP (M=1)"
    gap_ms = span_ms - busy_ms
    print("=" * 124)
    print(f"QWEN4-35B-A3B DECODE ROOFLINE AUDIT — {mode} (steady n_steps={n_steps} | {dispatches} dispatches/step)")
    print(f"Wall={span_ms:.2f} ms/st | GPU Busy={busy_ms:.2f} ms/st ({100*busy_ms/span_ms:.1f}%) | Gaps={gap_ms:.2f} ms/st ({100*gap_ms/span_ms:.1f}%, Launch Floor={dispatches*ARCH.dispatch_floor_us/1e3:.2f} ms)")
    print("=" * 124)
    hdr = f"{'Decode Kernel Family':<32} {'ms/st':>6} {'%Sp':>5} {'calls':>6} {'us/c':>6} {'MB/st':>6} {'EffGB':>6} {'%Rf':>6} {'VGPR':>4} {'SPL':>3} {'Occ':<14}"
    print(hdr)
    print("-" * len(hdr))
    tot_mb = 0.0
    for r in results:
        tot_mb += r["mb"]
        prf = f"{r['pct_roof']:5.1f}%" if r["eff_gbs"] > 0 else "     -"
        print(f"{r['category']:<32} {r['ms']:6.3f} {r['pct_span']:5.1f} {r['calls']:6.1f} {r['us_per_call']:6.1f} "
              f"{r['mb']:6.1f} {r['eff_gbs']:6.1f} {prf} {r['vgpr']:4d} {r['spill']:3d} {r['occ']:<14}")
    print("-" * len(hdr))
    print(f"Tracked Traffic: {tot_mb:.1f} MB/step -> Pure DRAM Floor @ {ARCH.dram_read_gbs:.1f} GB/s = {tot_mb/ARCH.dram_read_gbs:.2f} ms/step\n")


def print_json_comparison(base_path: str, opt_path: str):
    with open(base_path, "r", encoding="utf-8") as f:
        b = json.load(f)
    with open(opt_path, "r", encoding="utf-8") as f:
        o = json.load(f)

    b_map = {r["category"]: r for r in b["results"]}
    o_map = {r["category"]: r for r in o["results"]}
    all_cats = sorted(set(b_map) | set(o_map), key=lambda c: -max(b_map.get(c, {}).get("ms", 0.0), o_map.get(c, {}).get("ms", 0.0)))

    print("=" * 116)
    print(f"ROOFLINE SNAPSHOT COMPARISON: {base_path}  ->  {opt_path}")
    print("=" * 116)
    hdr = f"{'Kernel Family':<32} {'Base ms':>9} {'Opt ms':>9} {'Delta ms':>10} {'Speedup':>8} {'Opt VGPR':>8} {'Opt SPL':>7} {'Opt %Rf':>8}"
    print(hdr)
    print("-" * len(hdr))
    thresh = 0.05 if b["busy_ms"] < 100.0 else 25.0
    for c in all_cats:
        bm = b_map.get(c, {}).get("ms", 0.0)
        om = o_map.get(c, {}).get("ms", 0.0)
        if max(bm, om) < thresh:
            continue
        delta = om - bm
        if bm > 0 and om < 1e-4:
            sp = "ELIM"
        elif bm < 1e-4 and om > 0:
            sp = "NEW"
        elif bm > 0 and om > 0:
            sp = f"{bm/om:.2f}x"
        else:
            sp = "-"
        vg = o_map.get(c, {}).get("vgpr", 0)
        spl = o_map.get(c, {}).get("spill", 0)
        prf = o_map.get(c, {}).get("pct_roof", 0.0)
        prf_s = f"{prf:7.1f}%" if (0.0 < prf <= 200.0) else f"{'-':>8}"
        fmt = "{:9.3f}" if b["busy_ms"] < 100.0 else "{:9.1f}"
        dfmt = "{:+10.3f}" if b["busy_ms"] < 100.0 else "{:+10.1f}"
        print(f"{c:<32} {fmt.format(bm)} {fmt.format(om)} {dfmt.format(delta)} {sp:>8} {vg:8d} {spl:7d} {prf_s}")
    print("-" * len(hdr))
    b_tot, o_tot = b["busy_ms"], o["busy_ms"]
    fmt = "{:9.3f}" if b_tot < 100.0 else "{:9.1f}"
    dfmt = "{:+10.3f}" if b_tot < 100.0 else "{:+10.1f}"
    print(f"{'TOTAL GPU BUSY':<32} {fmt.format(b_tot)} {fmt.format(o_tot)} {dfmt.format(o_tot - b_tot)} {b_tot/o_tot:7.2f}x")
    print(f"{'WALL SPAN (incl. gaps)':<32} {fmt.format(b['span_ms'])} {fmt.format(o['span_ms'])} {dfmt.format(o['span_ms'] - b['span_ms'])} {b['span_ms']/o['span_ms']:7.2f}x\n")


def parse_dims(text: str, count: int) -> Tuple[int, ...]:
    parts = [int(x) for x in text.lower().split("x")]
    if len(parts) != count:
        raise argparse.ArgumentTypeError(f"Expected {count} dimensions separated by 'x', got '{text}'")
    return tuple(parts)


def main():
    ap = argparse.ArgumentParser(description="RDNA 3.5 (gfx1151) Microarchitectural Prefill & Decode Roofline Estimator")
    ap.add_argument("--schedule-study", action="store_true", help="Print Prefill compute-bound GEMM schedule study")
    ap.add_argument("--decode-study", action="store_true", help="Print Decode memory-bound + compute-overlap study")
    ap.add_argument("--simulate", action="store_true", help="Simulate a custom Prefill GEMM configuration")
    ap.add_argument("--name", type=str, default="CUSTOM GEMM")
    ap.add_argument("--tile", type=str, default="128x256x64")
    ap.add_argument("--waves", type=str, default="2x4")
    ap.add_argument("--dtype", choices=["f16", "bf16", "iu8", "iu4"], default="f16")
    ap.add_argument("--wbytes", type=float, default=1.0625)
    ap.add_argument("--abytes", type=float, default=2.0)
    ap.add_argument("--double-buf", action="store_true")
    ap.add_argument("--no-swpipe", action="store_true")
    ap.add_argument("--act-dram", action="store_true")
    ap.add_argument("--w-mall", action="store_true")
    ap.add_argument("--dequant-valu", type=int, default=96)
    ap.add_argument("--rescale-valu", type=int, default=0)
    ap.add_argument("--barriers", type=int, default=None)
    ap.add_argument("--extra-vgprs", type=int, default=24)
    ap.add_argument("--spill", type=int, default=0)
    ap.add_argument("--db", type=str, default="", help="Prefill rocprofv3 rocpd SQLite DB")
    ap.add_argument("--decode-db", type=str, default="", help="Decode rocprofv3 rocpd SQLite DB")
    ap.add_argument("--mtp", action="store_true", help="Decode DB is MTP verify (M=3) instead of No-MTP (M=1)")
    ap.add_argument("--slice", type=str, default="auto")
    ap.add_argument("--tokens", type=int, default=21151)
    ap.add_argument("--json-out", type=str, default="")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "OPT_JSON"))
    args = ap.parse_args()

    print_architecture_summary()

    ran_any = False
    if args.schedule_study:
        print_schedule_study()
        ran_any = True

    if args.decode_study:
        print_decode_study()
        ran_any = True

    if args.simulate:
        bm, bn, bk = parse_dims(args.tile, 3)
        wm, wn = parse_dims(args.waves, 2)
        cfg = GEMMScheduleConfig(
            name=args.name, BM=bm, BN=bn, BK=bk, waves_m=wm, waves_n=wn, wmma_dtype=args.dtype,
            weight_bytes_per_elem=args.wbytes, act_bytes_per_elem=args.abytes,
            double_buf_lds=args.double_buf, sw_pipelined=not args.no_swpipe,
            dequant_valu_per_thread_per_slab=args.dequant_valu,
            rescale_valu_per_wave_per_slab=args.rescale_valu,
            act_in_mall=not args.act_dram, weights_in_mall=args.w_mall,
            barriers_per_slab=args.barriers, extra_vgprs=args.extra_vgprs, spill_bytes=args.spill,
        )
        print_schedule_rows([cfg], "CUSTOM RDNA 3.5 GEMM SCHEDULE SIMULATION")
        ran_any = True

    if args.db:
        results, span_ms, busy_ms = build_qwen4_prefill_roofline_table(args.db, args.slice, args.tokens)
        print_roofline_audit(results, span_ms, busy_ms, args.tokens)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump({"mode": "prefill", "tokens": args.tokens, "span_ms": span_ms, "busy_ms": busy_ms, "results": results}, f, indent=2)
        ran_any = True

    if args.decode_db:
        results, span_ms, busy_ms, n_steps, disps = build_qwen4_decode_roofline_table(args.decode_db, args.mtp)
        print_decode_audit(results, span_ms, busy_ms, n_steps, disps, args.mtp)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump({"mode": "decode_mtp" if args.mtp else "decode_nomtp", "n_steps": n_steps, "dispatches_per_step": disps, "span_ms": span_ms, "busy_ms": busy_ms, "results": results}, f, indent=2)
        ran_any = True

    if args.compare:
        print_json_comparison(args.compare[0], args.compare[1])
        ran_any = True

    if not ran_any:
        print_schedule_study()
        print_decode_study()


if __name__ == "__main__":
    main()
