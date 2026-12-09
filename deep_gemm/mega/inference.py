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
        mma_type = normalize_mma_type(mma_type)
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
         self._expert_recv_count, self.x4, self.x4_sf) = slice_input_buffers(self.handle)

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
        self.x4 = self.x4_sf = None

    @property
    def expert_recv_count(self) -> torch.Tensor:
        return self._expert_recv_count

    @property
    def num_bytes(self) -> int:
        return self.buffer.nbytes


def _transform_weight_nz(t: torch.Tensor, num_packed_cols: int | None = None) -> torch.Tensor:
    # Group width in bytes: 32 B is one K64 fractal (the L1 layout FP4 MMA reads), 16 B is one
    # K32 group (what the AIV0 FP4->FP8 expansion consumes).
    if num_packed_cols is None:
        num_packed_cols = 16 if t.dtype == torch.int8 else 32
    shape = t.shape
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
    mma_type: str = 'fp8xfp4'
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Transform routed FP4 or shared FP8 (weight, scale) pairs.

    Three routed configurations, selected per GEMM:

    * ``fp8xfp4``          — both GEMMs take E4M3 activations, so FP4 weights are widened to FP8
      inside the kernel: NZ tiles plus a +6 FP4 scale exponent bias that cancels the 1/64 widening.
    * ``fp4xfp4``          — both GEMMs run the native E2M1 MMA: plain row-major packed weights and
      unbiased scales.
    * ``fp4xfp4_fp8xfp4``  — Linear1 is native FP4, Linear2 keeps E4M3 activations for accuracy and
      therefore keeps the widened/NZ weight form.
    """
    assert activation == 'swiglu', f'Only `swiglu` activation is supported, got `{activation}`'
    mma_type = normalize_mma_type(mma_type)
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
    # An FP4-activation GEMM consumes plain packed weights; an FP8-activation GEMM still receives
    # FP4 weights widened to FP8 in the kernel, which needs NZ tiles and the +6 exponent bias
    l1_native = mma_type != 'fp8xfp4'
    l2_native = mma_type == 'fp4xfp4'
    # Native FP4 linears read a 32-byte (K64) fractal layout straight into L1, so their weight
    # blocks stay contiguous per K-block; the FP8-expanded form keeps the 16-byte groups that
    # AIV0's FP4->FP8 pass consumes, plus the +6 scale bias.
    l1_w = _transform_weight_nz(l1_w, 32 if l1_native else None)
    l2_w = _transform_weight_nz(l2_w, 32 if l2_native else None)
    if not l1_native and l1_w.dtype == torch.int8:
        l1_sf = _scale_fp4_weight_sf(l1_sf)
    if not l2_native and l2_w.dtype == torch.int8:
        l2_sf = _scale_fp4_weight_sf(l2_sf)
    return (l1_w, l1_sf), (l2_w, l2_sf)


_FP4_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


# Canonical MMA modes (aligned with the validated a4w4-native-upstream tree):
#   fp8xfp4        A8W4 on both GEMMs
#   fp4xfp4        native FP4 x FP4 on both GEMMs (A4W4)
#   fp4xfp4_l1     native FP4 x FP4 on Linear1, A8W4 on Linear2
# `fp4xfp4_fp8xfp4` is kept as an accepted alias of `fp4xfp4_l1`.
MEGA_MOE_MMA_TYPES = ('fp8xfp4', 'fp4xfp4', 'fp4xfp4_l1')
_MEGA_MOE_MMA_ALIASES = {'fp4xfp4_fp8xfp4': 'fp4xfp4_l1'}


def normalize_mma_type(mma_type: str) -> str:
    mma_type = _MEGA_MOE_MMA_ALIASES.get(mma_type, mma_type)
    assert mma_type in MEGA_MOE_MMA_TYPES, \
        f'Unsupported MegaMoE mma_type {mma_type!r}; expected one of {MEGA_MOE_MMA_TYPES}'
    return mma_type


def _ceil_ue8m0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """2^ceil(log2(x)) as FP32 plus its UE8M0 exponent byte."""
    bits = x.abs().float().view(torch.int)
    exponent = ((bits // 2 ** 23) % 256) + (bits % 2 ** 23).bool().int()
    exponent = exponent.clamp(1, 254)
    return (exponent << 23).view(torch.float), exponent.to(torch.uint8)


def quantize_activations_fp4(x: torch.Tensor,
                             x_sf: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-quantize routed activations into MXFP4 for ``mma_type='fp4xfp4'``.

    ``x``/``x_sf`` are the same tensors handed to the kernel as ``sym_buffer.x``/``x_sf``. The
    result fills ``sym_buffer.x4`` (packed E2M1, two values per byte along K) and
    ``sym_buffer.x4_sf`` (two UE8M0 exponents per int16, low byte covering the lower 32 channels).
    Rounding matches the in-kernel SwiGLU quantizer and ``tests/generators.py``.
    """
    assert x.dim() == 2 and x.size(-1) % 64 == 0, 'MC activation K must be a multiple of 64'
    values = x.float()
    if x_sf is not None:
        assert x_sf.dtype == torch.int16 and x_sf.size(0) == x.size(0)
        exponents = x_sf.view(torch.uint8).to(torch.int32).reshape(x.size(0), -1, 2)
        scale = torch.ldexp(torch.ones_like(exponents, dtype=torch.float), exponents - 127)
        # [T, H/64, 2] -> [T, H/32] -> [T, H]
        values = values * scale.reshape(x.size(0), -1).repeat_interleave(32, dim=-1)

    groups = values.reshape(x.size(0), -1, 32)
    amax = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    _, exponent = _ceil_ue8m0(amax / 6.0)
    sf_float = torch.ldexp(torch.ones_like(amax), exponent.to(torch.int32) - 127)

    codes = torch.zeros_like(groups, dtype=torch.uint8)
    for boundary in _FP4_BOUNDARIES:
        codes += (groups.abs() / sf_float > boundary).to(torch.uint8)
    codes = codes | (((groups < 0) & (codes != 0)).to(torch.uint8) << 3)
    codes = codes.reshape(x.size(0), -1)

    packed = (codes[:, ::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    sf_bytes = exponent.reshape(x.size(0), -1)
    sf_pairs = sf_bytes[:, ::2].to(torch.int32) | (sf_bytes[:, 1::2].to(torch.int32) << 8)
    sf_pairs = (sf_pairs - (sf_pairs >= 32768).to(torch.int32) * 65536).to(torch.int16)
    return packed.contiguous().view(torch.int8), sf_pairs.contiguous()


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: tuple[torch.Tensor, torch.Tensor],
                     l2_weights: tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     cumulative_local_expert_recv_stats: torch.Tensor | None = None,
                     recipe: tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     mma_type: str = 'fp8xfp4',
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
    mma_type = normalize_mma_type(mma_type)
    assert mma_type == sym_buffer.mma_type, \
        f'buffer was built for {sym_buffer.mma_type!r} but the call asks for {mma_type!r}'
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
        activation, mma_type, activation_clamp,
        fast_math,
        rms_weight, rms_eps, low_latency
    )


def _mega_moe_for_mode(mma_type: str):
    """Dispatch helper: the wrappers below only pin the MMA mode; the kernel is the same."""
    ...


def fp4_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: tuple[torch.Tensor, torch.Tensor],
                     l2_weights: tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: 'SymmBuffer',
                     *args, **kwargs) -> None:
    """Native FP4 x FP4 on both GEMMs (A4W4). Requires a ``mma_type='fp4xfp4'`` buffer."""
    assert sym_buffer.mma_type == 'fp4xfp4', 'fp4_fp4_mega_moe requires a fp4xfp4 SymmBuffer'
    fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, *args, mma_type='fp4xfp4', **kwargs)


def fp4_fp4_l1_mega_moe(y: torch.Tensor,
                        l1_weights: tuple[torch.Tensor, torch.Tensor],
                        l2_weights: tuple[torch.Tensor, torch.Tensor],
                        sym_buffer: 'SymmBuffer',
                        *args, **kwargs) -> None:
    """Linear1 native FP4 x FP4, Linear2 A8W4. Requires a ``mma_type='fp4xfp4_l1'`` buffer."""
    assert sym_buffer.mma_type == 'fp4xfp4_l1', 'fp4_fp4_l1_mega_moe requires a fp4xfp4_l1 SymmBuffer'
    fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, *args, mma_type='fp4xfp4_l1', **kwargs)
