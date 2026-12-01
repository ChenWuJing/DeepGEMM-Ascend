"""PyTorch golden reference for MegaMoE A4W4 (fp4xfp4) and A8W4 (fp8xfp4).

The DeepEP baseline used by test_mega_moe.py cannot communicate FP4 activations,
so this script rebuilds the full fused pipeline (dispatch -> Linear1 -> SwiGLU
quantize -> Linear2 -> combine, plus shared experts) with plain PyTorch and
compares it against the fused kernel. Expert contributions are computed on the
rank that owns the expert and reduced across ranks, mirroring dispatch/combine.

Usage:
    python tests/test_mega_moe_golden.py --mma-type fp4xfp4 --num-processes 8
    python tests/test_mega_moe_golden.py --mma-type fp8xfp4 --num-processes 8
"""

import argparse
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

import torch
import torch.distributed as dist
import torch.multiprocessing

import deep_gemm
from deep_gemm.testing.envs import dist_print, init_dist
from test_mega_moe import MegaMoECase
from utils import calc_diff


# E2M1 codes indexed by nibble; the low nibble holds the even K element.
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
               -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def unpack_sf(sf: torch.Tensor) -> torch.Tensor:
    """int16-packed UE8M0 pairs -> one uint8 exponent per 32-element group."""
    raw = sf.to(torch.int32)
    low = (raw & 0xff).to(torch.uint8)
    high = ((raw >> 8) & 0xff).to(torch.uint8)
    return torch.stack((low, high), dim=-1).reshape(*sf.shape[:-1], sf.shape[-1] * 2)


def sf_to_scale(exponent: torch.Tensor) -> torch.Tensor:
    """UE8M0 exponent -> 2^(e - 127); exponent 0 is 2^-127 per the MX spec."""
    scale = (exponent.to(torch.int32) << 23).view(torch.float32)
    return torch.where(exponent == 0, torch.full_like(scale, 2.0 ** -127), scale)


def _apply_sf(values: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    scale = sf_to_scale(unpack_sf(sf))
    grouped = values.reshape(*values.shape[:-1], values.shape[-1] // 32, 32)
    return (grouped * scale.unsqueeze(-1)).reshape_as(values)


def dequant_fp4(data: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    packed = data.view(torch.uint8)
    lut = torch.tensor(_FP4_VALUES, dtype=torch.float32, device=data.device)
    low = lut[(packed & 0x0f).long()]
    high = lut[(packed >> 4).long()]
    values = torch.stack((low, high), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return _apply_sf(values, sf)


def dequant_fp8(data: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    return _apply_sf(data.float(), sf)


def dequant_operand(operand, fp4: bool) -> torch.Tensor:
    data, sf = operand
    return dequant_fp4(data, sf) if fp4 else dequant_fp8(data, sf)


def ceil_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    bits = x.abs().float().view(torch.int32)
    exponent = (((bits >> 23) & 0xff) + (bits & 0x7fffff).bool().to(torch.int32)).clamp(1, 254)
    return (exponent << 23).view(torch.float32)


def quantize_fp4(values: torch.Tensor) -> torch.Tensor:
    """Round to nearest-even E2M1 and return the decoded float values.

    The nearest-even rule matters: `asc_bfloat162e2m1x2_rn` picks the even code
    on exact midpoints, while a plain `> boundary` comparison rounds those down.
    """
    magnitudes = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=values.device)
    boundaries = torch.tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), device=values.device)
    magnitude = values.abs()
    code = (magnitude.unsqueeze(-1) > boundaries).sum(dim=-1)
    tied = magnitude.unsqueeze(-1) == boundaries
    tie_index = tied.to(torch.int64).argmax(dim=-1)
    has_tie = tied.any(dim=-1)
    # Consecutive codes differ in parity, so the even one is the RNE choice.
    even_code = tie_index + tie_index % 2
    code = torch.where(has_tie, even_code, code)
    decoded = magnitudes[code.long()]
    return torch.where((values < 0) & (code != 0), -decoded, decoded)


def quant_dequant_activation(x: torch.Tensor, fp4: bool) -> torch.Tensor:
    """Match vf_swiglu_quant: per-32 MX scale, then E2M1 or E4M3 round-to-nearest."""
    *batch, channels = x.shape
    grouped = x.reshape(*batch, channels // 32, 32)
    amax = grouped.detach().abs().amax(dim=-1).clamp_min(1e-4)
    scale = ceil_to_ue8m0(amax / (6.0 if fp4 else 448.0))
    scaled = grouped / scale.unsqueeze(-1)
    if fp4:
        # The kernel rounds FP4 through BF16 before E2M1.
        decoded = quantize_fp4(scaled.to(torch.bfloat16).float())
    else:
        decoded = scaled.to(torch.float8_e4m3fn).float()
    return (decoded * scale.unsqueeze(-1)).reshape_as(x)


def swiglu(gate: torch.Tensor, up: torch.Tensor, clamp: float, route_weight=None) -> torch.Tensor:
    gate = gate.float()
    up = up.float()
    gate = torch.minimum(gate, gate.new_tensor(clamp))
    up = torch.clamp(up, -clamp, clamp)
    value = gate * torch.sigmoid(gate) * up
    if route_weight is not None:
        value = value * route_weight.float().unsqueeze(1)
    return value


def situ(gate: torch.Tensor, up: torch.Tensor, clamp: float, route_weight=None,
          beta: float = 1.0, linear_beta: float = 0.0) -> torch.Tensor:
    gate = gate.float()
    up = up.float()
    gate = torch.minimum(gate, gate.new_tensor(clamp))
    up = torch.clamp(up, -clamp, clamp)
    # f(g) = beta * tanh(g / beta) * sigmoid(g); the up branch is soft-clamped only when linear_beta > 0.
    # tanh(x) = 2 * sigmoid(2x) - 1 mirrors the kernel's sigmoid-based implementation.
    sigmoid_g = torch.sigmoid(gate)
    x = (gate * (1.0 / beta)) * 2.0
    tanh_g = 2.0 * torch.sigmoid(x) - 1.0
    value = beta * tanh_g * sigmoid_g
    if linear_beta > 0:
        xu = (up * (1.0 / linear_beta)) * 2.0
        up = linear_beta * (2.0 * torch.sigmoid(xu) - 1.0)
    value = value * up
    if route_weight is not None:
        value = value * route_weight.float().unsqueeze(1)
    return value


def run_golden(case, mma_type: str = 'fp8xfp4', activation: str = 'swiglu',
               situ_beta: float = 1.0, situ_linear_beta: float = 0.0):
    buffer = case.buffer
    group = buffer.group
    rank, num_ranks = group.rank(), group.size()
    num_tokens = case.y.size(0)
    hidden, intermediate = buffer.hidden, buffer.intermediate_hidden
    num_experts, num_topk = buffer.num_experts, buffer.num_topk
    experts_per_rank = num_experts // num_ranks
    l1_fp4 = mma_type in ('fp4xfp4', 'fp4xfp4_l1')
    l2_fp4 = mma_type == 'fp4xfp4'
    if activation == 'situ':
        def act(gate, up, clamp, route_weight=None):
            return situ(gate, up, clamp, route_weight, situ_beta, situ_linear_beta)
    else:
        act = swiglu
    device = case.y.device

    # Dequantized MX values are exact in BF16 (a few mantissa bits times 2^e),
    # so BF16 matmul keeps the products exact while using the fast tensor path.
    x_local = dequant_operand(case.x, l1_fp4).to(torch.bfloat16)
    topk_idx = case.topk_idx.to(torch.int32).contiguous()
    topk_weights = case.topk_weights.contiguous()

    gathered_x = [torch.empty_like(x_local) for _ in range(num_ranks)]
    dist.all_gather(gathered_x, x_local, group=group)
    gathered_idx = [torch.empty_like(topk_idx) for _ in range(num_ranks)]
    dist.all_gather(gathered_idx, topk_idx, group=group)
    gathered_weights = [torch.empty_like(topk_weights) for _ in range(num_ranks)]
    dist.all_gather(gathered_weights, topk_weights, group=group)
    del x_local, topk_idx, topk_weights

    x_all = torch.cat(gathered_x, dim=0)
    idx_all = torch.cat(gathered_idx, dim=0).long()
    weight_all = torch.cat(gathered_weights, dim=0)

    # Each rank computes its own experts' contributions for every token, then all-reduce.
    contrib = torch.zeros((num_ranks * num_tokens, hidden), dtype=torch.float32, device=device)
    for local_expert in range(experts_per_rank):
        expert_idx = rank * experts_per_rank + local_expert
        route_mask = idx_all == expert_idx
        if not route_mask.any():
            continue
        token_rows, slot_cols = route_mask.nonzero(as_tuple=True)
        x_routed = x_all[token_rows]
        route_weight = weight_all[token_rows, slot_cols]

        l1_weights = dequant_fp4(case.l1_weights[0][local_expert],
                                 case.l1_weights[1][local_expert]).to(torch.bfloat16)
        l2_weights = dequant_fp4(case.l2_weights[0][local_expert],
                                 case.l2_weights[1][local_expert]).to(torch.bfloat16)
        l1_out = x_routed @ l1_weights.T
        del l1_weights
        activation = quant_dequant_activation(
            act(l1_out[:, :intermediate], l1_out[:, intermediate:], case.activation_clamp, route_weight),
            l2_fp4).to(torch.bfloat16)
        l2_out = (activation @ l2_weights.T).to(torch.bfloat16).float()
        del l2_weights, activation
        contrib.index_add_(0, token_rows, l2_out)

    # Shared experts run on every token's owner rank without communication.
    if buffer.num_shared_experts:
        shared = buffer.num_shared_experts * intermediate
        shared_l1 = dequant_operand(case.shared_l1_weights, l1_fp4).to(torch.bfloat16)
        shared_l2 = dequant_operand(case.shared_l2_weights, l2_fp4).to(torch.bfloat16)
        l1_out = gathered_x[rank] @ shared_l1.T
        activation = quant_dequant_activation(
            act(l1_out[:, :shared], l1_out[:, shared:], case.activation_clamp), l2_fp4).to(torch.bfloat16)
        shared_out = (activation @ shared_l2.T).to(torch.bfloat16).float()
        contrib[rank * num_tokens:(rank + 1) * num_tokens] += shared_out

    dist.all_reduce(contrib, group=group)
    return contrib[rank * num_tokens:(rank + 1) * num_tokens].to(torch.bfloat16)


def compare(output: torch.Tensor, golden: torch.Tensor) -> tuple[float, float, float]:
    diff = calc_diff(output, golden)
    actual, reference = output.float(), golden.float()
    token_diff = ((actual - reference).square().sum(dim=1) /
                  (actual.square() + reference.square()).sum(dim=1).clamp_min(1e-30))
    max_token_diff = token_diff.max().item() if output.size(0) else 0.0
    mean_abs = (actual - reference).abs().mean().item() if output.numel() else 0.0
    return diff, max_token_diff, mean_abs


def test(local_rank, args):
    _, num_ranks, group = init_dist(local_rank, args.num_processes)

    def buffer_size(config):
        (hidden, intermediate), experts, topk, tokens, shared, capacity, _ = config
        return deep_gemm._C.get_symm_buffer_size_for_mega_moe(
            num_ranks, experts, max(tokens, 1) if capacity is None else capacity, topk,
            hidden, intermediate, args.mma_type, args.activation, shared)[0]

    # Register once at the largest required capacity; each case gets its own layout views.
    (hidden, intermediate), experts, topk, tokens, shared, capacity, _ = max(args.configs, key=buffer_size)
    base = deep_gemm.SymmBuffer(group, experts, max(tokens, 1) if capacity is None else capacity,
                                topk, hidden, intermediate, num_shared_experts=shared, mma_type=args.mma_type,
                                activation=args.activation)
    label = {'fp4xfp4': 'A4W4(fp4xfp4)', 'fp4xfp4_l1': 'L1=A4W4,L2=A8W4'}.get(args.mma_type, 'A8W4(fp8xfp4)')
    case_width = len(str(len(args.configs)))
    failed = False
    for case_idx, ((hidden, intermediate), num_experts, num_topk, num_tokens, shared,
                   capacity, clamp) in enumerate(args.configs, 1):
        capacity = max(num_tokens, 1) if capacity is None else capacity
        case = MegaMoECase(group, hidden, intermediate, num_experts, num_topk, capacity, shared,
                           activation_clamp=clamp, with_baseline=False, base=base,
                           mma_type=args.mma_type, keep_raw_weights=True, activation=args.activation,
                           situ_beta=args.situ_beta, situ_linear_beta=args.situ_linear_beta)
        try:
            case.create_inputs(num_tokens)
            output = case.run_fused()
            golden = run_golden(case)
            torch.npu.synchronize()
            diff, max_token_diff, mean_abs = compare(output, golden)

            stats = torch.tensor((diff, max_token_diff, mean_abs), dtype=torch.float32, device='npu')
            dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=group)
            worst_diff, worst_token_diff, worst_mean_abs = stats.tolist()
            passed = worst_diff < args.threshold
            failed |= not passed
            dist_print(f'[{case_idx:>{case_width}}/{len(args.configs)}] {label} | '
                       f'H/I={hidden:4}/{intermediate:4} | E={num_experts:3} | topk={num_topk:2} | '
                       f'shared={shared} | tokens={num_tokens:5} | diff={worst_diff:.3e} | '
                       f'max-token={worst_token_diff:.3e} | mean-abs={worst_mean_abs:.3e} | '
                       f'{"PASS" if passed else "FAIL"}', once_in_node=True)
        finally:
            case.destroy()
            torch.npu.empty_cache()
    base.destroy()
    dist.destroy_process_group()
    if failed:
        raise AssertionError(f'MegaMoE {label} golden check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch golden precision check for MegaMoE A4W4/A8W4')
    parser.add_argument('--num-processes', type=int, default=8)
    parser.add_argument('--mma-type', type=str, default='fp4xfp4', choices=['fp8xfp4', 'fp4xfp4', 'fp4xfp4_l1'],
                        help='fp8xfp4 (A8W4) or fp4xfp4 (A4W4)')

    # Same case enumeration as test_mega_moe.py
    parser.add_argument('--hidden', type=int, nargs='+', default=[5120, 7168])
    parser.add_argument('--intermediate-hidden', type=int, nargs='+', default=[2304, 3072])
    parser.add_argument('--num-experts', type=int, nargs='+', default=[384])
    parser.add_argument('--num-topk', type=int, nargs='+', default=[6])
    parser.add_argument('--num-tokens', type=int, nargs='+', default=[64, 256, 4096, 16384],
                        help='0 tests an empty input')
    parser.add_argument('--num-shared-experts', type=int, nargs='+', default=[1])
    parser.add_argument('--num-max-tokens-per-rank', type=int, nargs='+', default=[None],
                        help='default: actual token count, at least 1')
    parser.add_argument('--activation', type=str, default='swiglu', choices=['swiglu', 'situ'])
    parser.add_argument('--situ-beta', type=float, default=1.0)
    parser.add_argument('--situ-linear-beta', type=float, default=0.0)
    parser.add_argument('--activation-clamp', type=float, nargs='+', default=[7.0])

    parser.add_argument('--threshold', type=float, default=1e-3)
    args = parser.parse_args()

    hidden, intermediate_hidden = args.hidden, args.intermediate_hidden
    num_shapes = max(len(hidden), len(intermediate_hidden))
    assert len(hidden) in (1, num_shapes) and len(intermediate_hidden) in (1, num_shapes), \
        'H/I lists must have equal lengths, or one value for broadcasting'
    shapes = zip(hidden * num_shapes if len(hidden) == 1 else hidden,
                 intermediate_hidden * num_shapes if len(intermediate_hidden) == 1 else intermediate_hidden)
    args.configs = [(shape, experts, topk, tokens, shared, capacity, clamp)
                    for shared, shape, experts, topk, tokens, capacity, clamp in product(
                        args.num_shared_experts, shapes, args.num_experts, args.num_topk, args.num_tokens,
                        args.num_max_tokens_per_rank, args.activation_clamp)]

    print(f'Golden check: {args.mma_type} / {args.activation} | {args.num_processes} ranks | {len(args.configs)} cases',
          flush=True)
    torch.multiprocessing.spawn(test, args=(args,), nprocs=args.num_processes)
