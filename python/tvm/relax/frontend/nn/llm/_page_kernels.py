# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
# ruff: noqa: E501
# fmt: off

"""TIR kernels that operate on paged KV-cache storage (without doing attention).

This module contains:
- Append helpers that transpose/write new K/V tokens into the paged layout
  (``_kv_cache_transpose_append`` and its MLA variant).
- Debug helpers that extract K/V from the paged layout for inspection
  (``_kv_cache_debug_get_kv``, ``_kv_cache_debug_get_kv_mla``).
- Copy helpers used by the cache runtime for forking/sharing pages
  (``_copy_single_page``, ``_copy_single_page_mla``, ``_copy_single_page_cpu``).
- Compact helpers that reorganise pages after removals
  (``_compact_kv_copy``, ``_compact_kv_copy_cpu``).
"""

# pylint: disable=too-many-statements,too-many-arguments,invalid-name,line-too-long
from tvm.script import tirx as T
from tvm.target import Target

from ._kernel_common import get_max_num_threads_per_block

# Phase 7 mxfp4 KV cache: per-block-32 symmetric quant to E2M1 (4-bit float).
# Storage = int8 packed-u4 (two nibbles/byte); scales = fp32 per block of 32.
# E2M1 grid = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]; sign in nibble bit 3.
_MXFP4_BLOCK = 32
_MXFP4_MAX_ABS = 6.0  # max representable magnitude in E2M1


def _kv_cache_transpose_append(num_key_value_heads, head_dim, dtype, page_size: int = 16, dtype_kv=None):
    """Return the TIR function that appends new k/v data to PagedKVCache.

    Signature is ``(pages, scales, k, v, position_map)`` regardless of
    ``dtype_kv``. The ``scales`` buffer is always passed (allocated by the
    runtime); for non-int8 ``dtype_kv`` it is unused (placeholder write of
    1.0 once at runtime init, or simply ignored).

    When ``dtype_kv`` differs from ``dtype`` (Phase 5 fp8-KV path), the page
    buffer is stored in ``dtype_kv`` (e.g. float8_e4m3fn) and the input K/V
    tensors (in ``dtype``) are cast on write. No dynamic scale.

    Phase 6 (``dtype_kv == "int8"``): symmetric per-token quant. Computes
    ``scale = max(|x|) / 127`` per (token, head, K-or-V), writes the scale
    tensor, then quantizes ``pages = round(x / scale)`` to int8.
    """
    dtype_kv = dtype_kv or dtype
    use_int8_kv = (dtype_kv == "int8")
    use_mxfp4_kv = (dtype_kv == "mxfp4")
    if use_mxfp4_kv:
        assert head_dim % _MXFP4_BLOCK == 0, f"mxfp4 KV requires head_dim % {_MXFP4_BLOCK} == 0, got {head_dim}"
        assert head_dim % 2 == 0, f"mxfp4 KV requires head_dim even (nibble pack), got {head_dim}"

    if use_mxfp4_kv:
        # Per-block-32 symmetric quant to E2M1, packed-u4 storage.
        # pages : int8  (num_pages, 2, num_kv_heads, page_size, head_dim/2)
        # scales: fp32  (num_pages, 2, num_kv_heads, page_size, head_dim/32)
        nb = head_dim // _MXFP4_BLOCK  # blocks per (token, K-or-V, head)
        bytes_per_block = _MXFP4_BLOCK // 2

        @T.prim_func
        def tir_kv_cache_transpose_append(
            var_pages: T.handle,
            var_scales: T.handle,
            var_k_data: T.handle,
            var_v_data: T.handle,
            var_position_map: T.handle,
        ):
            T.func_attr({"tirx.noalias": True, "tirx.is_scheduled": True})
            ntoken = T.SizeVar("num_tokens_excluding_cache", "int64")
            num_pages = T.int64()
            pages_elem_offset = T.int64()
            scales_elem_offset = T.int64()
            position_map_elem_offset = T.int32()
            pages = T.match_buffer(var_pages, (num_pages, 2, num_key_value_heads, page_size, head_dim // 2), "int8", elem_offset=pages_elem_offset)
            scales = T.match_buffer(var_scales, (num_pages, 2, num_key_value_heads, page_size, nb), "float32", elem_offset=scales_elem_offset)
            k_data = T.match_buffer(var_k_data, (ntoken, num_key_value_heads, head_dim), dtype)
            v_data = T.match_buffer(var_v_data, (ntoken, num_key_value_heads, head_dim), dtype)
            position_map = T.match_buffer(var_position_map, (ntoken,), "int32", elem_offset=position_map_elem_offset)
            for gpos_h in T.thread_binding(ntoken * num_key_value_heads, thread="blockIdx.x"):
                for _tx in T.thread_binding(1, thread="threadIdx.x"):
                    with T.sblock("kv_quant_mxfp4"):
                        T.reads()
                        T.writes()
                        gpos: T.int32 = T.Cast("int32", gpos_h // num_key_value_heads)
                        h: T.int32 = T.Cast("int32", gpos_h % num_key_value_heads)
                        if position_map[gpos] != T.int32(-1):
                            position: T.int32 = position_map[gpos]
                            page_idx: T.int32 = T.floordiv(position, page_size)
                            page_off: T.int32 = T.floormod(position, page_size)
                            max_abs_k = T.sblock_alloc_buffer((1,), "float32", scope="local")
                            max_abs_v = T.sblock_alloc_buffer((1,), "float32", scope="local")
                            scale_k = T.sblock_alloc_buffer((1,), "float32", scope="local")
                            scale_v = T.sblock_alloc_buffer((1,), "float32", scope="local")
                            for b in T.serial(nb):
                                # Per-block max-abs reduction.
                                max_abs_k[0] = T.float32(0)
                                max_abs_v[0] = T.float32(0)
                                for f in T.serial(_MXFP4_BLOCK):
                                    f_global = b * _MXFP4_BLOCK + f
                                    max_abs_k[0] = T.max(max_abs_k[0], T.abs(T.cast(k_data[gpos, h, f_global], "float32")))
                                    max_abs_v[0] = T.max(max_abs_v[0], T.abs(T.cast(v_data[gpos, h, f_global], "float32")))
                                scale_k[0] = T.if_then_else(max_abs_k[0] > T.float32(0), max_abs_k[0] / T.float32(_MXFP4_MAX_ABS), T.float32(1.0))
                                scale_v[0] = T.if_then_else(max_abs_v[0] > T.float32(0), max_abs_v[0] / T.float32(_MXFP4_MAX_ABS), T.float32(1.0))
                                scales[page_idx, 0, h, page_off, b] = scale_k[0]
                                scales[page_idx, 1, h, page_off, b] = scale_v[0]
                                # Quant + nibble-pack pairs of consecutive elements.
                                for fp in T.serial(bytes_per_block):
                                    f_lo = b * _MXFP4_BLOCK + 2 * fp
                                    f_hi = b * _MXFP4_BLOCK + 2 * fp + 1
                                    byte_idx = b * bytes_per_block + fp
                                    # K
                                    xk_lo = T.cast(k_data[gpos, h, f_lo], "float32")
                                    xk_hi = T.cast(k_data[gpos, h, f_hi], "float32")
                                    axk_lo = T.abs(xk_lo) / scale_k[0]
                                    axk_hi = T.abs(xk_hi) / scale_k[0]
                                    mag_k_lo: T.int32 = T.if_then_else(axk_lo < T.float32(0.25), 0,
                                                       T.if_then_else(axk_lo < T.float32(0.75), 1,
                                                       T.if_then_else(axk_lo < T.float32(1.25), 2,
                                                       T.if_then_else(axk_lo < T.float32(1.75), 3,
                                                       T.if_then_else(axk_lo < T.float32(2.5), 4,
                                                       T.if_then_else(axk_lo < T.float32(3.5), 5,
                                                       T.if_then_else(axk_lo < T.float32(5.0), 6, 7)))))))
                                    mag_k_hi: T.int32 = T.if_then_else(axk_hi < T.float32(0.25), 0,
                                                       T.if_then_else(axk_hi < T.float32(0.75), 1,
                                                       T.if_then_else(axk_hi < T.float32(1.25), 2,
                                                       T.if_then_else(axk_hi < T.float32(1.75), 3,
                                                       T.if_then_else(axk_hi < T.float32(2.5), 4,
                                                       T.if_then_else(axk_hi < T.float32(3.5), 5,
                                                       T.if_then_else(axk_hi < T.float32(5.0), 6, 7)))))))
                                    sgn_k_lo: T.int32 = T.if_then_else(xk_lo < T.float32(0), 1, 0)
                                    sgn_k_hi: T.int32 = T.if_then_else(xk_hi < T.float32(0), 1, 0)
                                    nib_k_lo: T.int32 = (sgn_k_lo << 3) | mag_k_lo
                                    nib_k_hi: T.int32 = (sgn_k_hi << 3) | mag_k_hi
                                    pages[page_idx, 0, h, page_off, byte_idx] = T.cast((nib_k_hi << 4) | (nib_k_lo & 0xF), "int8")
                                    # V
                                    xv_lo = T.cast(v_data[gpos, h, f_lo], "float32")
                                    xv_hi = T.cast(v_data[gpos, h, f_hi], "float32")
                                    axv_lo = T.abs(xv_lo) / scale_v[0]
                                    axv_hi = T.abs(xv_hi) / scale_v[0]
                                    mag_v_lo: T.int32 = T.if_then_else(axv_lo < T.float32(0.25), 0,
                                                       T.if_then_else(axv_lo < T.float32(0.75), 1,
                                                       T.if_then_else(axv_lo < T.float32(1.25), 2,
                                                       T.if_then_else(axv_lo < T.float32(1.75), 3,
                                                       T.if_then_else(axv_lo < T.float32(2.5), 4,
                                                       T.if_then_else(axv_lo < T.float32(3.5), 5,
                                                       T.if_then_else(axv_lo < T.float32(5.0), 6, 7)))))))
                                    mag_v_hi: T.int32 = T.if_then_else(axv_hi < T.float32(0.25), 0,
                                                       T.if_then_else(axv_hi < T.float32(0.75), 1,
                                                       T.if_then_else(axv_hi < T.float32(1.25), 2,
                                                       T.if_then_else(axv_hi < T.float32(1.75), 3,
                                                       T.if_then_else(axv_hi < T.float32(2.5), 4,
                                                       T.if_then_else(axv_hi < T.float32(3.5), 5,
                                                       T.if_then_else(axv_hi < T.float32(5.0), 6, 7)))))))
                                    sgn_v_lo: T.int32 = T.if_then_else(xv_lo < T.float32(0), 1, 0)
                                    sgn_v_hi: T.int32 = T.if_then_else(xv_hi < T.float32(0), 1, 0)
                                    nib_v_lo: T.int32 = (sgn_v_lo << 3) | mag_v_lo
                                    nib_v_hi: T.int32 = (sgn_v_hi << 3) | mag_v_hi
                                    pages[page_idx, 1, h, page_off, byte_idx] = T.cast((nib_v_hi << 4) | (nib_v_lo & 0xF), "int8")

        return tir_kv_cache_transpose_append

    if use_int8_kv:
        @T.prim_func
        def tir_kv_cache_transpose_append(
            var_pages: T.handle,
            var_scales: T.handle,
            var_k_data: T.handle,
            var_v_data: T.handle,
            var_position_map: T.handle,
        ):
            T.func_attr({"tirx.noalias": True, "tirx.is_scheduled": True})
            ntoken = T.SizeVar("num_tokens_excluding_cache", "int64")
            num_pages = T.int64()
            pages_elem_offset = T.int64()
            scales_elem_offset = T.int64()
            position_map_elem_offset = T.int32()
            pages = T.match_buffer(var_pages, (num_pages, 2, num_key_value_heads, page_size, head_dim), "int8", elem_offset=pages_elem_offset)
            scales = T.match_buffer(var_scales, (num_pages, 2, num_key_value_heads, page_size), "float32", elem_offset=scales_elem_offset)
            k_data = T.match_buffer(var_k_data, (ntoken, num_key_value_heads, head_dim), dtype)
            v_data = T.match_buffer(var_v_data, (ntoken, num_key_value_heads, head_dim), dtype)
            position_map = T.match_buffer(var_position_map, (ntoken,), "int32", elem_offset=position_map_elem_offset)
            # 1 block per (token, kv_head); 1 thread per block. Serial reduction
            # + serial quant body. Suboptimal occupancy at decode (ntoken=1) but
            # the kernel is small (~1K ops per block); not the bottleneck.
            # Prefill has ntoken * num_kv_heads blocks which keeps the GPU fed.
            for gpos_h in T.thread_binding(ntoken * num_key_value_heads, thread="blockIdx.x"):
                for _tx in T.thread_binding(1, thread="threadIdx.x"):
                    with T.sblock("kv_quant"):
                        T.reads()
                        T.writes()
                        gpos: T.int32 = T.Cast("int32", gpos_h // num_key_value_heads)
                        h: T.int32 = T.Cast("int32", gpos_h % num_key_value_heads)
                        if position_map[gpos] != T.int32(-1):
                            max_abs_k = T.sblock_alloc_buffer((1,), "float32", scope="local")
                            max_abs_v = T.sblock_alloc_buffer((1,), "float32", scope="local")
                            scale_k = T.sblock_alloc_buffer((1,), "float32", scope="local")
                            scale_v = T.sblock_alloc_buffer((1,), "float32", scope="local")
                            max_abs_k[0] = T.float32(0)
                            max_abs_v[0] = T.float32(0)
                            for f in T.serial(head_dim):
                                max_abs_k[0] = T.max(max_abs_k[0], T.abs(T.cast(k_data[gpos, h, f], "float32")))
                                max_abs_v[0] = T.max(max_abs_v[0], T.abs(T.cast(v_data[gpos, h, f], "float32")))
                            scale_k[0] = T.if_then_else(max_abs_k[0] > T.float32(0), max_abs_k[0] / T.float32(127.0), T.float32(1.0))
                            scale_v[0] = T.if_then_else(max_abs_v[0] > T.float32(0), max_abs_v[0] / T.float32(127.0), T.float32(1.0))
                            position: T.int32 = position_map[gpos]
                            page_idx: T.int32 = T.floordiv(position, page_size)
                            page_off: T.int32 = T.floormod(position, page_size)
                            scales[page_idx, 0, h, page_off] = scale_k[0]
                            scales[page_idx, 1, h, page_off] = scale_v[0]
                            for f in T.serial(head_dim):
                                pages[page_idx, 0, h, page_off, f] = T.cast(
                                    T.round(T.cast(k_data[gpos, h, f], "float32") / scale_k[0]),
                                    "int8",
                                )
                                pages[page_idx, 1, h, page_off, f] = T.cast(
                                    T.round(T.cast(v_data[gpos, h, f], "float32") / scale_v[0]),
                                    "int8",
                                )

        return tir_kv_cache_transpose_append

    @T.prim_func
    def tir_kv_cache_transpose_append(
        var_pages: T.handle,
        var_scales: T.handle,  # unused for non-int8; allocated by runtime, kernel ignores
        var_k_data: T.handle,
        var_v_data: T.handle,
        var_position_map: T.handle,
    ):
        T.func_attr({"tirx.noalias": True})
        ntoken = T.SizeVar("num_tokens_excluding_cache", "int64")
        num_pages = T.int64()
        pages_elem_offset = T.int64()
        scales_elem_offset = T.int64()
        position_map_elem_offset = T.int32()
        pages = T.match_buffer(var_pages, (num_pages, 2, num_key_value_heads, page_size, head_dim), dtype_kv, elem_offset=pages_elem_offset)
        # Scales tensor is allocated by runtime and passed unconditionally for
        # signature uniformity; non-int8 path doesn't write or read it.
        _scales_unused = T.match_buffer(var_scales, (num_pages, 2, num_key_value_heads, page_size), "float32", elem_offset=scales_elem_offset)  # noqa: F841
        k_data = T.match_buffer(var_k_data, (ntoken, num_key_value_heads, head_dim), dtype)
        v_data = T.match_buffer(var_v_data, (ntoken, num_key_value_heads, head_dim), dtype)
        position_map = T.match_buffer(var_position_map, (ntoken,), "int32", elem_offset=position_map_elem_offset)
        for global_pos, h, f in T.grid(ntoken, num_key_value_heads, head_dim):
            if position_map[global_pos] != T.int32(-1):
                with T.sblock("k_transpose_append"):
                    vgpos, vh, vf = T.axis.remap("SSS", [global_pos, h, f])
                    T.reads(position_map[vgpos], k_data[vgpos, vh, vf])
                    T.writes(pages[position_map[vgpos] // page_size, 0, vh, position_map[vgpos] % page_size, vf])
                    position: T.int32 = position_map[vgpos]  # type: ignore
                    pages[T.floordiv(position, page_size), 0, vh, T.floormod(position, page_size), vf] = T.cast(k_data[vgpos, vh, vf], dtype_kv)
                with T.sblock("v_transpose_append"):
                    vgpos, vh, vf = T.axis.remap("SSS", [global_pos, h, f])
                    T.reads(position_map[vgpos], v_data[vgpos, vh, vf])
                    T.writes(pages[position_map[vgpos] // page_size, 1, vh, position_map[vgpos] % page_size, vf])
                    position: T.int32 = position_map[vgpos] # type: ignore[name-defined,no-redef]
                    pages[T.floordiv(position, page_size), 1, vh, T.floormod(position, page_size), vf] = T.cast(v_data[vgpos, vh, vf], dtype_kv)

    return tir_kv_cache_transpose_append


def _kv_cache_transpose_append_mla(d_qk: int, dtype, page_size: int = 16):
    """Return the TIR function that appends new compressed KV data to PagedKVCache for MLA."""

    @T.prim_func
    def tir_kv_cache_transpose_append_mla(
        var_pages: T.handle,
        var_kv_data: T.handle,
        var_position_map: T.handle,
    ):
        T.func_attr({"tirx.noalias": True})
        ntoken = T.SizeVar("num_tokens_excluding_cache", "int64")
        num_pages = T.int64()
        pages_elem_offset = T.int64()
        position_map_elem_offset = T.int32()
        pages = T.match_buffer(var_pages, (num_pages, page_size, d_qk), dtype, elem_offset=pages_elem_offset)
        kv_data = T.match_buffer(var_kv_data, (ntoken, d_qk), dtype)
        position_map = T.match_buffer(var_position_map, (ntoken,), "int32", elem_offset=position_map_elem_offset)
        for global_pos, f in T.grid(ntoken, d_qk):
            if position_map[global_pos] != T.int32(-1):
                with T.sblock("k_transpose_append"):
                    vgpos, vf = T.axis.remap("SS", [global_pos, f])
                    T.reads(position_map[vgpos], kv_data[vgpos, vf])
                    T.writes(pages[position_map[vgpos] // page_size, position_map[vgpos] % page_size, vf])
                    position: T.int32 = position_map[vgpos]  # type: ignore
                    pages[T.floordiv(position, page_size), T.floormod(position, page_size), vf] = kv_data[vgpos, vf]

    return tir_kv_cache_transpose_append_mla


def _kv_cache_debug_get_kv(num_hidden_layers, num_key_value_heads, head_dim, dtype, dtype_kv=None):
    """Return the TIR function that fetches the k/v data on given positions and layer.

    Pages buffer is in ``dtype_kv``; output is in ``dtype``. Reads cast on the fly.
    Signature is ``(pages, scales, position_map, k_data, v_data, layer_id)``;
    ``scales`` is always passed (allocated by runtime). For ``dtype_kv == "int8"``,
    K/V output gains the per-token dequant multiply.
    """
    dtype_kv = dtype_kv or dtype
    use_int8_kv = (dtype_kv == "int8")
    use_mxfp4_kv = (dtype_kv == "mxfp4")
    pages_dtype = "int8" if (use_int8_kv or use_mxfp4_kv) else dtype_kv
    pages_last_dim = head_dim // 2 if use_mxfp4_kv else head_dim
    nb_mxfp4 = head_dim // _MXFP4_BLOCK

    if use_mxfp4_kv:
        @T.prim_func
        def tir_kv_cache_debug_get_kv(
            var_pages: T.handle,
            var_scales: T.handle,
            var_position_map: T.handle,
            var_k_data: T.handle,
            var_v_data: T.handle,
            layer_id: T.int64,
        ):
            T.func_attr({"tirx.noalias": True, "tirx.is_scheduled": True})
            seqlen = T.SizeVar("num_tokens_including_cache", "int64")
            page_size = T.SizeVar("page_size", "int64")
            num_pages = T.int64()
            pages_elem_offset = T.int64()
            scales_elem_offset = T.int64()
            position_map_elem_offset = T.int64()
            pages = T.match_buffer(var_pages, (num_pages, 2, num_key_value_heads, page_size, head_dim // 2), "int8", elem_offset=pages_elem_offset)
            scales = T.match_buffer(var_scales, (num_pages, 2, num_key_value_heads, page_size, nb_mxfp4), "float32", elem_offset=scales_elem_offset)
            position_map = T.match_buffer(var_position_map, (seqlen,), "int32", elem_offset=position_map_elem_offset)
            k_data = T.match_buffer(var_k_data, (num_hidden_layers, seqlen, num_key_value_heads, head_dim), dtype)
            v_data = T.match_buffer(var_v_data, (num_hidden_layers, seqlen, num_key_value_heads, head_dim), dtype)
            # Manual schedule: 1 block per token; threads.x covers head_dim, threads.y covers heads.
            tx_size = head_dim  # 256 — within max_num_threads_per_block=1024
            for vp in T.thread_binding(seqlen, thread="blockIdx.x"):
                for vh in T.thread_binding(num_key_value_heads, thread="threadIdx.y"):
                    for vd in T.thread_binding(tx_size, thread="threadIdx.x"):
                        with T.sblock("copy0_mxfp4"):
                            T.reads(position_map[vp],
                                    pages[position_map[vp] // page_size, 0:2, vh, position_map[vp] % page_size, vd // 2],
                                    scales[position_map[vp] // page_size, 0:2, vh, position_map[vp] % page_size, vd // _MXFP4_BLOCK])
                            T.writes(k_data[layer_id, vp, vh, vd], v_data[layer_id, vp, vh, vd])
                            position: T.int32 = position_map[vp]
                            byte_k: T.int32 = T.cast(pages[T.floordiv(position, page_size), 0, vh, T.floormod(position, page_size), vd // 2], "int32") & 0xFF
                            nib_k: T.int32 = T.if_then_else(vd % 2 == 0, byte_k & 0xF, (byte_k >> 4) & 0xF)
                            mag_k_idx: T.int32 = nib_k & 0x7
                            mag_k: T.float32 = T.if_then_else(mag_k_idx == 0, T.float32(0.0),
                                               T.if_then_else(mag_k_idx == 1, T.float32(0.5),
                                               T.if_then_else(mag_k_idx == 2, T.float32(1.0),
                                               T.if_then_else(mag_k_idx == 3, T.float32(1.5),
                                               T.if_then_else(mag_k_idx == 4, T.float32(2.0),
                                               T.if_then_else(mag_k_idx == 5, T.float32(3.0),
                                               T.if_then_else(mag_k_idx == 6, T.float32(4.0),
                                                                               T.float32(6.0))))))))
                            val_k: T.float32 = T.if_then_else((nib_k >> 3) & 1 == 1, -mag_k, mag_k) * scales[T.floordiv(position, page_size), 0, vh, T.floormod(position, page_size), vd // _MXFP4_BLOCK]
                            k_data[layer_id, vp, vh, vd] = T.cast(val_k, dtype)
                            byte_v: T.int32 = T.cast(pages[T.floordiv(position, page_size), 1, vh, T.floormod(position, page_size), vd // 2], "int32") & 0xFF
                            nib_v: T.int32 = T.if_then_else(vd % 2 == 0, byte_v & 0xF, (byte_v >> 4) & 0xF)
                            mag_v_idx: T.int32 = nib_v & 0x7
                            mag_v: T.float32 = T.if_then_else(mag_v_idx == 0, T.float32(0.0),
                                               T.if_then_else(mag_v_idx == 1, T.float32(0.5),
                                               T.if_then_else(mag_v_idx == 2, T.float32(1.0),
                                               T.if_then_else(mag_v_idx == 3, T.float32(1.5),
                                               T.if_then_else(mag_v_idx == 4, T.float32(2.0),
                                               T.if_then_else(mag_v_idx == 5, T.float32(3.0),
                                               T.if_then_else(mag_v_idx == 6, T.float32(4.0),
                                                                               T.float32(6.0))))))))
                            val_v: T.float32 = T.if_then_else((nib_v >> 3) & 1 == 1, -mag_v, mag_v) * scales[T.floordiv(position, page_size), 1, vh, T.floormod(position, page_size), vd // _MXFP4_BLOCK]
                            v_data[layer_id, vp, vh, vd] = T.cast(val_v, dtype)

        return tir_kv_cache_debug_get_kv

    @T.prim_func
    def tir_kv_cache_debug_get_kv(
        var_pages: T.handle,
        var_scales: T.handle,
        var_position_map: T.handle,
        var_k_data: T.handle,
        var_v_data: T.handle,
        layer_id: T.int64,
    ):
        T.func_attr({"tirx.noalias": True})
        seqlen = T.SizeVar("num_tokens_including_cache", "int64")
        page_size = T.SizeVar("page_size", "int64")
        num_pages = T.int64()
        pages_elem_offset = T.int64()
        scales_elem_offset = T.int64()
        position_map_elem_offset = T.int64()
        pages = T.match_buffer(var_pages, (num_pages, 2, num_key_value_heads, page_size, head_dim), pages_dtype, elem_offset=pages_elem_offset)
        scales = T.match_buffer(var_scales, (num_pages, 2, num_key_value_heads, page_size), "float32", elem_offset=scales_elem_offset)
        position_map = T.match_buffer(var_position_map, (seqlen,), "int32", elem_offset=position_map_elem_offset)
        k_data = T.match_buffer(var_k_data, (num_hidden_layers, seqlen, num_key_value_heads, head_dim), dtype)
        v_data = T.match_buffer(var_v_data, (num_hidden_layers, seqlen, num_key_value_heads, head_dim), dtype)
        for p, h, d in T.grid(seqlen, num_key_value_heads, head_dim):
            with T.sblock("copy0"):
                vp, vh, vd = T.axis.remap("SSS", [p, h, d])
                if use_int8_kv:
                    T.reads(position_map[vp],
                            pages[position_map[vp] // page_size, 0:2, vh, position_map[vp] % page_size, vd],
                            scales[position_map[vp] // page_size, 0:2, vh, position_map[vp] % page_size])
                else:
                    T.reads(position_map[vp], pages[position_map[vp] // page_size, 0:2, vh, position_map[vp] % page_size, vd])
                T.writes(k_data[layer_id, vp, vh, vd], v_data[layer_id, vp, vh, vd])
                position: T.int32 = position_map[vp]  # type: ignore[name-defined]
                if use_int8_kv:
                    k_data[layer_id, vp, vh, vd] = T.cast(
                        T.cast(pages[T.floordiv(position, page_size), 0, vh, T.floormod(position, page_size), vd], "float32")
                        * scales[T.floordiv(position, page_size), 0, vh, T.floormod(position, page_size)],
                        dtype,
                    )
                    v_data[layer_id, vp, vh, vd] = T.cast(
                        T.cast(pages[T.floordiv(position, page_size), 1, vh, T.floormod(position, page_size), vd], "float32")
                        * scales[T.floordiv(position, page_size), 1, vh, T.floormod(position, page_size)],
                        dtype,
                    )
                else:
                    k_data[layer_id, vp, vh, vd] = T.cast(pages[T.floordiv(position, page_size), 0, vh, T.floormod(position, page_size), vd], dtype)
                    v_data[layer_id, vp, vh, vd] = T.cast(pages[T.floordiv(position, page_size), 1, vh, T.floormod(position, page_size), vd], dtype)

    return tir_kv_cache_debug_get_kv


def _kv_cache_debug_get_kv_mla(num_hidden_layers, d_qk, dtype):
    """Return the TIR function that fetches the k/v data on given positions and layer."""

    @T.prim_func
    def tir_kv_cache_debug_get_kv_mla(
        var_pages: T.handle,
        var_position_map: T.handle,
        var_compressed_kv_with_k_pe_data: T.handle,
        layer_id: T.int64,
    ):
        T.func_attr({"tirx.noalias": True})
        seqlen = T.SizeVar("num_tokens_including_cache", "int64")
        page_size = T.SizeVar("page_size", "int64")
        num_pages = T.int64()
        pages_elem_offset = T.int64()
        position_map_elem_offset = T.int64()
        pages = T.match_buffer(var_pages, (num_pages, page_size, d_qk), dtype, elem_offset=pages_elem_offset)
        position_map = T.match_buffer(var_position_map, (seqlen,), "int32", elem_offset=position_map_elem_offset)
        compressed_kv_with_k_pe_data = T.match_buffer(var_compressed_kv_with_k_pe_data, (num_hidden_layers, seqlen, d_qk), dtype)
        for p, d in T.grid(seqlen, d_qk):
            with T.sblock("copy0"):
                vp, vd = T.axis.remap("SS", [p, d])
                T.reads(position_map[vp], pages[position_map[vp] // page_size, position_map[vp] % page_size, vd])
                T.writes(compressed_kv_with_k_pe_data[layer_id, vp, vd])
                position: T.int32 = position_map[vp] # type: ignore[name-defined]
                compressed_kv_with_k_pe_data[layer_id, vp, vd] = pages[T.floordiv(position, page_size), T.floormod(position, page_size), vd]

    return tir_kv_cache_debug_get_kv_mla


def _copy_single_page(num_heads, page_size, head_dim, dtype, target: Target, dtype_kv=None):
    """Memcpy of paged buffer in ``dtype_kv``. No quantization; pure byte copy.

    Always takes ``var_scales``. For ``dtype_kv == "int8"`` also memcpys scales.
    For ``dtype_kv == "mxfp4"`` pages are int8 with last-dim head_dim/2, and
    scales are fp32 with extra last-dim head_dim/32 (per-block).
    """
    dtype_kv = dtype_kv or dtype
    use_int8_kv = (dtype_kv == "int8")
    use_mxfp4_kv = (dtype_kv == "mxfp4")
    pages_dtype = "int8" if (use_int8_kv or use_mxfp4_kv) else dtype_kv
    nb_mxfp4 = head_dim // _MXFP4_BLOCK
    tx = get_max_num_threads_per_block(target)

    if use_mxfp4_kv:
        @T.prim_func
        def copy_single_page(
            var_pages: T.handle,
            var_scales: T.handle,
            src_page_id: T.int64,
            tgt_page_id: T.int64,
            copy_length: T.int64,
        ):
            T.func_attr({"tirx.is_scheduled": True})
            num_pages = T.int32()
            pages_elem_offset = T.int64()
            scales_elem_offset = T.int64()
            pages = T.match_buffer(var_pages, (num_pages, 2, num_heads, page_size, head_dim // 2), "int8", elem_offset=pages_elem_offset)
            scales = T.match_buffer(var_scales, (num_pages, 2, num_heads, page_size, nb_mxfp4), "float32", elem_offset=scales_elem_offset)
            packed_dim = head_dim // 2
            for b in T.thread_binding((copy_length * num_heads * packed_dim + tx - 1) // tx, thread="blockIdx.x"):
                for t in T.thread_binding(tx, thread="threadIdx.x"):
                    with T.sblock("copy"):
                        T.where(b * tx + t < copy_length * num_heads * packed_dim)
                        vh = T.axis.spatial(num_heads, T.Cast("int32", (b * tx + t) // (copy_length * packed_dim)))
                        vp = T.axis.spatial(copy_length, (b * tx + t) % (copy_length * packed_dim) // packed_dim)
                        vd = T.axis.spatial(packed_dim, T.Cast("int32", (b * tx + t) % packed_dim))
                        pages[tgt_page_id, 0, vh, vp, vd] = pages[src_page_id, 0, vh, vp, vd]
                        pages[tgt_page_id, 1, vh, vp, vd] = pages[src_page_id, 1, vh, vp, vd]
            for b in T.thread_binding((copy_length * num_heads * nb_mxfp4 + tx - 1) // tx, thread="blockIdx.y"):
                for t in T.thread_binding(tx, thread="threadIdx.x"):
                    with T.sblock("copy_scales_mxfp4"):
                        T.where(b * tx + t < copy_length * num_heads * nb_mxfp4)
                        vh3 = T.axis.spatial(num_heads, T.Cast("int32", (b * tx + t) // (copy_length * nb_mxfp4)))
                        vp3 = T.axis.spatial(copy_length, (b * tx + t) % (copy_length * nb_mxfp4) // nb_mxfp4)
                        vb3 = T.axis.spatial(nb_mxfp4, T.Cast("int32", (b * tx + t) % nb_mxfp4))
                        scales[tgt_page_id, 0, vh3, vp3, vb3] = scales[src_page_id, 0, vh3, vp3, vb3]
                        scales[tgt_page_id, 1, vh3, vp3, vb3] = scales[src_page_id, 1, vh3, vp3, vb3]

        return copy_single_page

    @T.prim_func
    def copy_single_page(
        var_pages: T.handle,
        var_scales: T.handle,
        src_page_id: T.int64,
        tgt_page_id: T.int64,
        copy_length: T.int64,
    ):
        T.func_attr({"tirx.is_scheduled": True})
        num_pages = T.int32()
        pages_elem_offset = T.int64()
        scales_elem_offset = T.int64()
        pages = T.match_buffer(var_pages, (num_pages, 2, num_heads, page_size, head_dim), pages_dtype, elem_offset=pages_elem_offset)
        scales = T.match_buffer(var_scales, (num_pages, 2, num_heads, page_size), "float32", elem_offset=scales_elem_offset)

        for b in T.thread_binding((copy_length * num_heads * head_dim + tx - 1) // tx, thread="blockIdx.x"):
            for t in T.thread_binding(tx, thread="threadIdx.x"):
                with T.sblock("copy"):
                    T.where(b * tx + t < copy_length * num_heads * head_dim)
                    vh = T.axis.spatial(num_heads, T.Cast("int32", (b * tx + t) // (copy_length * head_dim)))
                    vp = T.axis.spatial(copy_length, (b * tx + t) % (copy_length * head_dim) // head_dim)
                    vd = T.axis.spatial(head_dim, T.Cast("int32", (b * tx + t) % head_dim))
                    pages[tgt_page_id, 0, vh, vp, vd] = pages[src_page_id, 0, vh, vp, vd]
                    pages[tgt_page_id, 1, vh, vp, vd] = pages[src_page_id, 1, vh, vp, vd]
        if use_int8_kv:
            for b in T.thread_binding((copy_length * num_heads + tx - 1) // tx, thread="blockIdx.y"):
                for t in T.thread_binding(tx, thread="threadIdx.x"):
                    with T.sblock("copy_scales"):
                        T.where(b * tx + t < copy_length * num_heads)
                        vh2 = T.axis.spatial(num_heads, T.Cast("int32", (b * tx + t) // copy_length))
                        vp2 = T.axis.spatial(copy_length, (b * tx + t) % copy_length)
                        scales[tgt_page_id, 0, vh2, vp2] = scales[src_page_id, 0, vh2, vp2]
                        scales[tgt_page_id, 1, vh2, vp2] = scales[src_page_id, 1, vh2, vp2]

    return copy_single_page


def _copy_single_page_mla(page_size, head_dim, dtype, target: Target):
    tx = get_max_num_threads_per_block(target)

    @T.prim_func
    def copy_single_page_mla(var_pages: T.handle, src_page_id: T.int64, tgt_page_id: T.int64, copy_length: T.int64):
        T.func_attr({"tirx.is_scheduled": True})
        num_pages = T.int32()
        pages_elem_offset = T.int64()
        pages = T.match_buffer(var_pages, (num_pages, page_size, head_dim), dtype, elem_offset=pages_elem_offset)

        for b in T.thread_binding((copy_length * head_dim + tx - 1) // tx, thread="blockIdx.x"):
            for t in T.thread_binding(tx, thread="threadIdx.x"):
                with T.sblock("copy"):
                    T.where(b * tx + t < copy_length * head_dim)
                    vp = T.axis.spatial(copy_length, (b * tx + t) // head_dim)
                    vd = T.axis.spatial(head_dim, T.Cast("int32", (b * tx + t) % head_dim))
                    pages[tgt_page_id, vp, vd] = pages[src_page_id, vp, vd]

    return copy_single_page_mla


def _copy_single_page_cpu(num_heads, page_size, head_dim, dtype):
    tx = 1

    @T.prim_func
    def copy_single_page_cpu(var_pages: T.handle, src_page_id: T.int64, tgt_page_id: T.int64, copy_length: T.int64):
        T.func_attr({"tirx.is_scheduled": True})
        num_pages = T.int32()
        pages = T.match_buffer(var_pages, (num_pages, 2, num_heads, page_size, head_dim), dtype)

        for b in T.serial((copy_length * num_heads * head_dim + tx - 1) // tx):
            for t in T.serial(tx):
                with T.sblock("copy"):
                    T.where(b * tx + t < copy_length * num_heads * head_dim)
                    vh = T.axis.spatial(num_heads, T.Cast("int32", (b * tx + t) // (copy_length * head_dim)))
                    vp = T.axis.spatial(copy_length, (b * tx + t) % (copy_length * head_dim) // head_dim)
                    vd = T.axis.spatial(head_dim, T.Cast("int32", (b * tx + t) % head_dim))
                    pages[tgt_page_id, 0, vh, vp, vd] = pages[src_page_id, 0, vh, vp, vd]
                    pages[tgt_page_id, 1, vh, vp, vd] = pages[src_page_id, 1, vh, vp, vd]

    return copy_single_page_cpu


def _compact_kv_copy(num_heads, head_dim, dtype, target: Target, page_size: int = 16, dtype_kv=None):
    """Memcpy of paged buffer in ``dtype_kv``. No quantization; pure byte copy.

    Always takes ``var_scales``. For ``dtype_kv == "int8"`` also copies scales.
    """
    dtype_kv = dtype_kv or dtype
    use_int8_kv = (dtype_kv == "int8")
    use_mxfp4_kv = (dtype_kv == "mxfp4")
    pages_dtype = "int8" if (use_int8_kv or use_mxfp4_kv) else dtype_kv
    nb_mxfp4 = head_dim // _MXFP4_BLOCK
    tx = get_max_num_threads_per_block(target)

    if use_mxfp4_kv:
        @T.prim_func
        def compact_kv_copy(
            var_pages: T.handle,
            var_scales: T.handle,
            var_copy_length_indptr: T.handle,
            var_copy_src_dst_pos: T.handle,
            batch_size: T.int32,
        ):
            T.func_attr({"tirx.is_scheduled": True})
            num_pages = T.int32()
            total_copy_length = T.int32()
            copy_length_indptr_elem_offset = T.int32()
            copy_src_dst_pos_elem_offset = T.int32()
            pages_elem_offset = T.int64()
            scales_elem_offset = T.int64()
            pages = T.match_buffer(var_pages, (num_pages, 2, num_heads, page_size, head_dim // 2), "int8", elem_offset=pages_elem_offset)
            scales = T.match_buffer(var_scales, (num_pages, 2, num_heads, page_size, nb_mxfp4), "float32", elem_offset=scales_elem_offset)
            copy_length_indptr = T.match_buffer(var_copy_length_indptr, (batch_size + 1,), "int32", elem_offset=copy_length_indptr_elem_offset)
            copy_src_dst_pos = T.match_buffer(var_copy_src_dst_pos, (2, total_copy_length), "int32", elem_offset=copy_src_dst_pos_elem_offset)
            packed_dim = head_dim // 2

            with T.sblock("root"):
                for bhd_o in T.thread_binding((batch_size * num_heads * packed_dim + tx - 1) // tx, thread="blockIdx.x"):
                    for bhd_i in T.thread_binding(tx, thread="threadIdx.x"):
                        b: T.int32 = (bhd_o * tx + bhd_i) // (num_heads * packed_dim)
                        h: T.int32 = (bhd_o * tx + bhd_i) // packed_dim % num_heads
                        d: T.int32 = (bhd_o * tx + bhd_i) % packed_dim
                        if (bhd_o * tx + bhd_i) < batch_size * num_heads * packed_dim:
                            for i in T.serial(copy_length_indptr[b + 1] - copy_length_indptr[b]):
                                src_pos: T.int32 = copy_src_dst_pos[0, copy_length_indptr[b] + i]
                                dst_pos: T.int32 = copy_src_dst_pos[1, copy_length_indptr[b] + i]
                                pages[dst_pos // page_size, 0, h, dst_pos % page_size, d] = pages[src_pos // page_size, 0, h, src_pos % page_size, d]
                                pages[dst_pos // page_size, 1, h, dst_pos % page_size, d] = pages[src_pos // page_size, 1, h, src_pos % page_size, d]
                for bh_o in T.thread_binding((batch_size * num_heads * nb_mxfp4 + tx - 1) // tx, thread="blockIdx.y"):
                    for bh_i in T.thread_binding(tx, thread="threadIdx.y"):
                        b3: T.int32 = (bh_o * tx + bh_i) // (num_heads * nb_mxfp4)
                        h3: T.int32 = (bh_o * tx + bh_i) // nb_mxfp4 % num_heads
                        bk3: T.int32 = (bh_o * tx + bh_i) % nb_mxfp4
                        if (bh_o * tx + bh_i) < batch_size * num_heads * nb_mxfp4:
                            for i3 in T.serial(copy_length_indptr[b3 + 1] - copy_length_indptr[b3]):
                                src_pos3: T.int32 = copy_src_dst_pos[0, copy_length_indptr[b3] + i3]
                                dst_pos3: T.int32 = copy_src_dst_pos[1, copy_length_indptr[b3] + i3]
                                scales[dst_pos3 // page_size, 0, h3, dst_pos3 % page_size, bk3] = scales[src_pos3 // page_size, 0, h3, src_pos3 % page_size, bk3]
                                scales[dst_pos3 // page_size, 1, h3, dst_pos3 % page_size, bk3] = scales[src_pos3 // page_size, 1, h3, src_pos3 % page_size, bk3]

        return compact_kv_copy

    @T.prim_func
    def compact_kv_copy(
        var_pages: T.handle,
        var_scales: T.handle,
        var_copy_length_indptr: T.handle,
        var_copy_src_dst_pos: T.handle,
        batch_size: T.int32,
    ):
        T.func_attr({"tirx.is_scheduled": True})
        num_pages = T.int32()
        total_copy_length = T.int32()
        copy_length_indptr_elem_offset = T.int32()
        copy_src_dst_pos_elem_offset = T.int32()
        pages_elem_offset = T.int64()
        scales_elem_offset = T.int64()
        pages = T.match_buffer(var_pages, (num_pages, 2, num_heads, page_size, head_dim), pages_dtype, elem_offset=pages_elem_offset)
        scales = T.match_buffer(var_scales, (num_pages, 2, num_heads, page_size), "float32", elem_offset=scales_elem_offset)
        copy_length_indptr = T.match_buffer(var_copy_length_indptr, (batch_size + 1,), "int32", elem_offset=copy_length_indptr_elem_offset)
        copy_src_dst_pos = T.match_buffer(var_copy_src_dst_pos, (2, total_copy_length), "int32", elem_offset=copy_src_dst_pos_elem_offset)

        with T.sblock("root"):
            for bhd_o in T.thread_binding((batch_size * num_heads * head_dim + tx - 1) // tx, thread="blockIdx.x"):
                for bhd_i in T.thread_binding(tx, thread="threadIdx.x"):
                    b: T.int32 = (bhd_o * tx + bhd_i) // (num_heads * head_dim)
                    h: T.int32 = (bhd_o * tx + bhd_i) // head_dim % num_heads
                    d: T.int32 = (bhd_o * tx + bhd_i) % head_dim
                    if (bhd_o * tx + bhd_i) < batch_size * num_heads * head_dim:
                        for i in T.serial(copy_length_indptr[b + 1] - copy_length_indptr[b]):
                            src_pos: T.int32 = copy_src_dst_pos[0, copy_length_indptr[b] + i]
                            dst_pos: T.int32 = copy_src_dst_pos[1, copy_length_indptr[b] + i]
                            pages[dst_pos // page_size, 0, h, dst_pos % page_size, d] = pages[src_pos // page_size, 0, h, src_pos % page_size, d]
                            pages[dst_pos // page_size, 1, h, dst_pos % page_size, d] = pages[src_pos // page_size, 1, h, src_pos % page_size, d]
            if use_int8_kv:
                for bh_o in T.thread_binding((batch_size * num_heads + tx - 1) // tx, thread="blockIdx.y"):
                    for bh_i in T.thread_binding(tx, thread="threadIdx.y"):
                        b2: T.int32 = (bh_o * tx + bh_i) // num_heads
                        h2: T.int32 = (bh_o * tx + bh_i) % num_heads
                        if (bh_o * tx + bh_i) < batch_size * num_heads:
                            for i2 in T.serial(copy_length_indptr[b2 + 1] - copy_length_indptr[b2]):
                                src_pos2: T.int32 = copy_src_dst_pos[0, copy_length_indptr[b2] + i2]
                                dst_pos2: T.int32 = copy_src_dst_pos[1, copy_length_indptr[b2] + i2]
                                scales[dst_pos2 // page_size, 0, h2, dst_pos2 % page_size] = scales[src_pos2 // page_size, 0, h2, src_pos2 % page_size]
                                scales[dst_pos2 // page_size, 1, h2, dst_pos2 % page_size] = scales[src_pos2 // page_size, 1, h2, src_pos2 % page_size]

    return compact_kv_copy


def _compact_kv_copy_cpu(num_heads, head_dim, dtype, page_size: int = 16):
    tx = 8

    @T.prim_func
    def compact_kv_copy_cpu(var_pages: T.handle, var_copy_length_indptr: T.handle, var_copy_src_dst_pos: T.handle, batch_size: T.int32):
        T.func_attr({"tirx.is_scheduled": True})
        num_pages = T.int32()
        total_copy_length = T.int32()
        copy_length_indptr_elem_offset = T.int32()
        copy_src_dst_pos_elem_offset = T.int32()
        pages = T.match_buffer(var_pages, (num_pages, 2, num_heads, page_size, head_dim), dtype)
        copy_length_indptr = T.match_buffer(var_copy_length_indptr, (batch_size + 1,), "int32", elem_offset=copy_length_indptr_elem_offset)
        copy_src_dst_pos = T.match_buffer(var_copy_src_dst_pos, (2, total_copy_length), "int32", elem_offset=copy_src_dst_pos_elem_offset)

        with T.sblock("root"):
            for bhd_o in T.serial((batch_size * num_heads * head_dim + tx - 1) // tx):
                for bhd_i in T.serial(tx):
                    b: T.int32 = (bhd_o * tx + bhd_i) // (num_heads * head_dim)
                    h: T.int32 = (bhd_o * tx + bhd_i) // head_dim % num_heads
                    d: T.int32 = (bhd_o * tx + bhd_i) % head_dim
                    if (bhd_o * tx + bhd_i) < batch_size * num_heads * head_dim:
                        for i in T.serial(copy_length_indptr[b + 1] - copy_length_indptr[b]):
                            src_pos: T.int32 = copy_src_dst_pos[0, copy_length_indptr[b] + i]
                            dst_pos: T.int32 = copy_src_dst_pos[1, copy_length_indptr[b] + i]
                            pages[dst_pos // page_size, 0, h, dst_pos % page_size, d] = pages[src_pos // page_size, 0, h, src_pos % page_size, d]
                            pages[dst_pos // page_size, 1, h, dst_pos % page_size, d] = pages[src_pos // page_size, 1, h, src_pos % page_size, d]

    return compact_kv_copy_cpu
