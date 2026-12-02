import torch
import torch.distributed as dist

from .. import _C

BLOCK_N = _C._mega_moe_block_n


class SymmBuffer:
    """Shared storage for MegaMoE UBMEM pull/push.

    Routed input, intermediate and output buffers use separate rings with the same block capacity

    Each topk_idx entry is an expert in [0, num_experts) or -1 for an ignored route.
    Ignored routes do not contribute, regardless of their topk_weights value.
    Shape and capacity attributes describe the C++ layout and must not be modified.
    Registered allocations stay in the pool until process exit; destroy() does not free HBM.
    Allocation order and buffer/handle owner lifetimes must match across ranks.
    Use base to share one allocation across sequential configurations.
    Data views borrow memory: keep a SymmBuffer owner alive until all accesses complete.
    Views become invalid when the last owner releases its lease, even if the views are retained
    """

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'fp8xfp4',
                 activation: str = 'swiglu',
                 base: 'SymmBuffer | None' = None):
        assert mma_type in ('fp8xfp4', 'fp4xfp4'), \
            'Ascend MegaMoE supports fp8xfp4 (FP4 weights expanded to FP8) and fp4xfp4 (native FP4 MMA)'
        assert activation == 'swiglu', 'Ascend MegaMoE currently supports only swiglu'
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation

        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, mma_type, activation, num_shared_experts)
        if base is None:
            rank_idx = group.rank()
            self.handle = _C.SymmBuffer(rank_idx, group.size(),
                                        group._get_backend(torch.device('npu')).get_hccl_comm_name(rank_idx), num_bytes)
            self.buffer = self.handle.buffer
            torch.npu.synchronize()
            dist.barrier(group)
        else:
            assert base.buffer is not None and base.handle is not None and base.group is group, 'Cannot reuse an invalid symmetric buffer'
            assert num_bytes <= base.buffer.nbytes, f'Requires {num_bytes} bytes, but the base buffer has {base.buffer.nbytes}'
            # Shared scratch must be used in order, with inputs refilled for each layout
            self.buffer = base.buffer
            self.handle = base.handle

        (self.x, self.x_sf, self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf, self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf, self.l2_acts, self.l2_acts_sf,
         self._expert_recv_count) = slice_input_buffers(self.handle)

    def destroy(self) -> None:
        """Drop this owner's references; views require another live owner of the allocation."""
        self.handle = None
        self.buffer = None
        self.group = None
        self.x = self.x_sf = None
        self.topk_idx = self.topk_weights = None
        self.shared_l1_acts = self.shared_l1_acts_sf = None
        self.shared_l2_acts = self.shared_l2_acts_sf = None
        self.l1_acts = self.l1_acts_sf = None
        self.l2_acts = self.l2_acts_sf = None
        self._expert_recv_count = None

    @property
    def expert_recv_count(self) -> torch.Tensor:
        return self._expert_recv_count

    @property
    def num_bytes(self) -> int:
        return self.buffer.nbytes


def _transform_weight_nz(t: torch.Tensor, packed_cols: int | None = None) -> torch.Tensor:
    # The FP4->FP8 expansion path consumes 16 packed bytes per K32 group; the native FP4
    # MMA path keeps the L1 C0 granularity, i.e. 32 packed bytes per group.
    shape = t.shape
    num_packed_cols = packed_cols or (16 if t.dtype == torch.int8 else 32)
    blocks = t.view(torch.uint8).reshape(
        *shape[:-2], shape[-2], shape[-1] // num_packed_cols, num_packed_cols)
    return blocks.transpose(-3, -2).contiguous().view(shape).view(t.dtype)


def _interleave_weights(t: torch.Tensor) -> torch.Tensor:
    # Gate/up pairs occupy one BLOCK_N block in both weight data and scale factors
    assert t.dim() in (2, 3)
    dtype = t.dtype
    if dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    *batch, n, k = t.shape
    half = n // 2
    gran = BLOCK_N // 2
    assert n % 2 == 0 and half % gran == 0
    num_n_blocks = half // gran
    gate = t[..., :half, :].reshape(*batch, num_n_blocks, gran, k)
    up = t[..., half:, :].reshape(*batch, num_n_blocks, gran, k)
    return torch.stack((gate, up), dim=-3).reshape(*batch, num_n_blocks, BLOCK_N, k).view(dtype)


def _reshape_weights(t: torch.Tensor) -> torch.Tensor:
    assert t.dim() in (2, 3)
    *batch, n, k = t.shape
    assert n % BLOCK_N == 0
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k)


def _scale_fp4_weight_sf(sf: torch.Tensor) -> torch.Tensor:
    # Internal dequant emits FP4 values divided by 64, so compensate once in the weight layout
    exponent_bias = 6
    max_finite_exponent = 254
    exponent = sf.view(torch.uint8)
    valid = (exponent <= max_finite_exponent - exponent_bias) | (exponent == 255)
    if not valid.all().item():
        raise ValueError('FP4 weight scale exponent must be 0..248 or 255')
    # Exponent 0 represents 2^-127; only 255 is a special value
    exponent = torch.where(exponent == 255, exponent, exponent + exponent_bias)
    return exponent.contiguous().view(torch.int16)


def transform_weights_for_mega_moe(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = 'swiglu',
    native_fp4: bool = False
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Transform routed FP4 or shared FP8 (weight, scale) pairs.

    ``native_fp4=True`` targets the native FP4 MMA path: the data layout is unchanged (the
    routed weights are already stored as packed FP4 NZ bytes), but the ue8m0 weight exponents
    must **not** carry the +6 bias that only exists to compensate the FP4->FP8 expansion.
    """
    assert activation == 'swiglu', f'Only `swiglu` activation is supported, got `{activation}`'
    assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), 'Ascend MegaMoE requires FP4/FP8 weight-scale pairs'
    assert len(l1_weights) == len(l2_weights) == 2
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    assert l1_w.shape[:-2] == l1_sf.shape[:-2] and l1_w.size(-2) == l1_sf.size(-2)
    assert l2_w.shape[:-2] == l2_sf.shape[:-2] and l2_w.size(-2) == l2_sf.size(-2)
    assert l1_w.dtype == l2_w.dtype
    assert l1_w.dtype in (torch.int8, torch.float8_e4m3fn)
    assert l1_sf.dtype == l2_sf.dtype == torch.int16
    assert l1_w.size(-1) * (2 if l1_w.dtype == torch.int8 else 1) == l1_sf.size(-1) * 64
    assert l2_w.size(-1) * (2 if l2_w.dtype == torch.int8 else 1) == l2_sf.size(-1) * 64
    l1_w = _interleave_weights(l1_w)
    l1_sf = _interleave_weights(l1_sf).transpose(-1, -2).contiguous()
    l2_w = _reshape_weights(l2_w)
    l2_sf = _reshape_weights(l2_sf).transpose(-1, -2).contiguous()
    packed_cols = 32 if (native_fp4 and l1_w.dtype == torch.int8) else None
    l1_w, l2_w = _transform_weight_nz(l1_w, packed_cols), _transform_weight_nz(l2_w, packed_cols)
    if l1_w.dtype == torch.int8 and not native_fp4:
        # Only the FP4->FP8 expansion path needs the +6 bias; native FP4 MMA consumes raw values.
        l1_sf = _scale_fp4_weight_sf(l1_sf)
        l2_sf = _scale_fp4_weight_sf(l2_sf)
    return (l1_w, l1_sf), (l2_w, l2_sf)


# e2m1 (FP4) representable magnitudes, plus the ue8m0 scale basis used by the kernel.
_FP4_MAX = 6.0
_E2M1_LADDER = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def quantize_activation_for_mma(y: torch.Tensor, mma_type: str = 'fp8xfp4',
                                block: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``(T, H)`` activation for the mega_moe input buffer.

    ``mma_type='fp8xfp4'`` -> per-32-element MXFP8 (e4m3 + ue8m0 scale).
    ``mma_type='fp4xfp4'`` -> the same layout, but the values are snapped to the FP4
    (e2m1) grid first and then widened to e4m3. That is bit-equivalent to storing
    packed FP4 and expanding it to FP8 in UB, because e2m1 is a subset of e4m3, so the
    routed GEMM sees exactly the FP4-quantized activations (A4W4) while shared experts
    keep FP8 weights and the same FP8 representation (W8A8 weights).

    Returns ``(x_e4m3, sf)`` where ``sf`` is the packed-ue8m0 int16 view the kernel reads.
    """
    assert y.dim() == 2 and y.size(-1) % block == 0, 'activation must be (T, H) with H % 32 == 0'
    tokens, hidden = y.shape
    blocks = y.float().view(tokens, hidden // block, block)
    amax = blocks.abs().amax(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
    if mma_type == 'fp4xfp4':
        exponent = torch.ceil(torch.log2(amax / _FP4_MAX))
    elif mma_type == 'fp8xfp4':
        exponent = torch.ceil(torch.log2(amax / 448.0))
    else:
        raise ValueError(f'unsupported mma_type {mma_type!r}')
    scale = torch.pow(torch.tensor(2.0, device=blocks.device, dtype=torch.float32), exponent)
    scaled = blocks / scale.unsqueeze(-1)
    if mma_type == 'fp4xfp4':
        # Snap to the nearest e2m1 magnitude, keeping the sign.
        ladder = torch.tensor(_E2M1_LADDER, device=blocks.device, dtype=torch.float32)
        magnitude = scaled.abs().unsqueeze(-1)
        snapped = magnitude.sub(ladder).abs().argmin(dim=-1)
        scaled = ladder[snapped] * scaled.sign()
        scaled = scaled.clamp(-_FP4_MAX, _FP4_MAX)
    else:
        scaled = scaled.clamp(-448.0, 448.0)
    x = scaled.reshape(tokens, hidden).to(torch.float8_e4m3fn)
    ue8m0 = (exponent + 127.0).to(torch.uint8)
    return x, ue8m0


def pack_activation_fp4(values: torch.Tensor, exponent: torch.Tensor,
                        exp_bias: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack FP4-grid activations for the B1 buffer layout (two e2m1 values per byte).

    The kernel expands packed FP4 with ``vf_cast_fp4_to_fp8_scaled``, which emits values
    multiplied by 64 ("1/64 scale"), so the accompanying ue8m0 exponent must be reduced by
    6 to keep the dequantised value unchanged (mirror of ``_scale_fp4_weight_sf`` on the
    weight side, which adds 6).

    ``values`` are the e4m3 activations already snapped to the e2m1 ladder; the nibble is
    recovered from the ladder position, so no extra re-quantisation error is introduced.
    """
    ladder = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
                          device=values.device, dtype=torch.float32)
    v = values.float()
    magnitude = v.abs()
    index = magnitude.unsqueeze(-1).sub(ladder).abs().argmin(dim=-1)      # 0..7 = e2m1 code
    sign = (v < 0).to(torch.uint8) << 3
    code = (index.to(torch.uint8) | sign) & 0x0F                         # [s e1 e0 m] per value
    low, high = code[..., 0::2], code[..., 1::2]
    packed = ((high << 4) | low).to(torch.int8)                           # (T, H/2)
    exponent_biased = (exponent.to(torch.int32) - exp_bias).clamp(0, 254).to(torch.uint8)
    return packed, exponent_biased


def fp4_fp4_native_mega_moe(y: torch.Tensor,
                            l1_weights: tuple[torch.Tensor, torch.Tensor],
                            l2_weights: tuple[torch.Tensor, torch.Tensor],
                            sym_buffer: 'SymmBuffer',
                            **kwargs) -> None:
    """Run the A4W4 path with *native* FP4 MMA operands.

    The caller must have built the buffer and routed weights for native FP4, i.e.
    ``SymmBuffer(..., mma_type='fp4xfp4')`` and
    ``transform_weights_for_mega_moe(l1, l2, native_fp4=True)`` (raw FP4 NZ bytes, SF without
    the +6 expansion bias). The kernel switches on ``l1_fp4``/``l2_fp4`` for this call.
    """
    import torch  # local import keeps the module importable without NPU
    assert sym_buffer.mma_type == 'fp4xfp4', 'native FP4 requires a fp4xfp4 SymmBuffer'
    _C.fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        kwargs.get('shared_l1_weights'), kwargs.get('shared_l2_weights'),
        kwargs.get('cumulative_local_expert_recv_stats'),
        sym_buffer.handle,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        sym_buffer.hidden, sym_buffer.intermediate_hidden, sym_buffer.num_shared_experts,
        kwargs.get('recipe', (1, 1, 32)),
        kwargs.get('activation', 'swiglu'), kwargs.get('activation_clamp'),
        kwargs.get('fast_math', True),
        kwargs.get('rms_weight'), kwargs.get('rms_eps'), kwargs.get('low_latency'),
        True, True,
    )


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: tuple[torch.Tensor, torch.Tensor],
                     l2_weights: tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     cumulative_local_expert_recv_stats: torch.Tensor | None = None,
                     recipe: tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     activation_clamp: float | None = None,
                     fast_math: bool = True,
                     rms_weight: torch.Tensor | None = None,
                     *, rms_eps: float | None = None,
                     low_latency: bool | None = None) -> None:
    """Combine into BF16/FP32 y, optionally applying FP32 RMSNorm with matching rms_weight.

    If `low_latency` is specified, all ranks in the group must pass the same value;
    `low_latency=True` requires `y.size(0) <= 4096` with unique experts per token.
    """
    assert sym_buffer.buffer is not None and sym_buffer.handle is not None
    _C.fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.handle,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        sym_buffer.hidden, sym_buffer.intermediate_hidden, sym_buffer.num_shared_experts,
        recipe,
        activation, activation_clamp,
        fast_math,
        rms_weight, rms_eps, low_latency
    )
