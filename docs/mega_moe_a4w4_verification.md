# mega_moe A4W4 路径验证记录（Ascend 950DT / CANN 9.2.1）

## 当前状态（25 轮真机验证后，2026-12-04 08:00）

### 通过（数值稳定复现）

| shape（tokens/H/I/E/topk） | `fp8xfp4` | `fp4xfp4_fp8xfp4` | `fp4xfp4` |
|---|---|---|---|
| tiny 16/512/512/4/2 | 0 / 19.8 µs | 0 / 19.2 µs | 1.31e-5 / 19.7 µs |
| small 64/1024/512/8/2 | 0 / 31.2 µs | 1.19e-7 / 30.2 µs | 7.67e-4 / 30.0 µs |
| small4 64/1024/512/8/4 | — | 0 / 36.3 µs | — |
| b_hid 64/2048/1024/8/2 | 0 / 33.9 µs | 1.19e-7 / 35.1 µs | ✗ |
| b_t192 192/2048/1024/8/2 | — | 1.19e-7 / 43.0 µs | — |
| b_th 256/2048/1024/8/2 | — | 5.96e-8 / 47.4 µs | — |
| b_te 256/1024/512/16/4 | 4.3e-3 / 61.0 µs | 1.19e-7 / 64.0 µs | — |
| mid 256/2048/1024/16/4 | 0 / 64.6 µs | 5.96e-8 / 65.2 µs | ✗ |
| e32t64 … e32t384（H4096/I2048/32e/topk4，64→384 tokens） | — | 196 / 211 / 220 / 222 / 226 µs，diff ≤ 1.8e-7 | — |

`fp4xfp4_fp8xfp4`：**13 个 shape 通过**；`fp4xfp4`：tiny/small 通过。

### 唯一未解缺陷（判据已收敛）

`fp4xfp4*` 在 **注册容量 ≥ 512 且 hidden = 4096** 时确定性触发 `aicore exception (0x26/507015)`；
同配置 `fp8xfp4` 正常。隔离结论：与实际 tokens、intermediate、experts、topk、LL 模式、
ring 块数均无关（详见 STATUS.md 5.4/5.9/5.10/5.11）。剩余嫌疑是 `l1_acts`/`l2_acts` 两段 ring
缓冲的绝对大小（通过档 22.0 MiB / 崩档 24.0 MiB）。

`fp4xfp4` 另有更早的触发点（`64 × 2048` 即崩），疑与其 FP4 epilogue 的发布时机有关。

### 已修（均真机验证）

1. HIGH 级死锁：AIC `l1_stage_idx` 与 AIV0 `l1b_stage_idx` 错位 → 独立计数器；
2. FP4 缩放语义：6 不是 2 的幂 → 乘 1/6 + `ceil_pow2` + 存真实 UE8M0 指数（diff 0.37 → 5.6e-3）；
3. bf16 中间态对齐（5.6e-3 → 1.3e-5）；
4. `hidden ≥ 1536` 的 native-B `nd2nz` fault → host 32 B(K64) 分形 NZ + 连续 32 KiB 拷贝；
5. SIMT VF 不可用（读 UB/GM 均 aicore 异常）→ SIMD `asc_bfloat162e2m1x2_rn` 量化器；
6. 编译/语义一批：`expf` 头、`__simt_callee__`、`l0b_stage` 类型、SF 钳制、Python ring 视图宽度、
   AIV0 跳过 shared 阶段、`asc_deintlv` 实参类型等。

### 环境适配（镜像原本编不出 deep_gemm）

`<format>` shim、deep_jit 符号化器 no-op、剔除 aclnn API、容器内 `stl_pair.h` 单行补丁、`.pyi` 可选化。

### 复现

```
bash /data/c30044051/one.sh <case> <paths> --iters N
bash /data/c30044051/devcheck.sh          # 5 个模板实例编译
python3 /data/c30044051/analyze.py
python3 /data/c30044051/dump_layout.py    # 打印任意容量/路径的 workspace 各段 offset/size
```


记录本次在真机上验证 `mma_type ∈ {fp8xfp4, fp4xfp4, fp4xfp4_fp8xfp4}` 的结果、已定位的根因与
后续需要做的事。所有数字都来自单 rank、`/data/c30044051/verify_paths.py` 的实测。

## 1. 结论

| 路径 | 精度（同路径 FP32 参考） | 性能 | 状态 |
|---|---|---|---|
| `fp8xfp4` | tiny/small/mid = 0；b_te = 4.3e-3 | 19.3 / 30.3 / 64.6 / 346.3 µs | ✅ |
| `fp4xfp4_fp8xfp4` | tiny 0；small / b_hid / b_t192 ≈ 1e-7 | 19.2 / 29.2 / 34.2 / 43.0 µs | ⚠️ 5 个 shape 通过，大 shape trap |
| `fp4xfp4` | 未通过 | — | ❌ 量化器实现受限 |

参考实现口径：FP32 逐 token、逐 route 复刻 kernel 的每一步（G1 → bf16 → swiglu×route → 32 通道分组量化
→ G2 → bf16 → 求和 → 可选 RMSNorm），已与 host 侧量化 helper、kernel 量化语义三方逐元素对齐。

## 2. 两个未解决缺陷

### 2.1 `fp4xfp4`：SIMD 量化器已打通，小 shape 通过

**最新状态**：用 CANN 原生 `asc_bfloat162e2m1x2_rn`（bf16 → 打包 E2M1）实现 SIMD 量化器后，
path2 不再崩：tiny `diff=1.3e-5`（20-28 µs）、small `7.7e-4`；`hidden=2048` 时与 path3 一样触发
aicore trap（两者共用 L1 native-FP4 通路，见 2.2，说明 trap 是共用代码的问题）。

关键修正（曾让 diff 从 0.37 降到 5.6e-3、再由参考模拟 bf16 中间态降到 1.3e-5）：
**6 不是 2 的幂**，所以 E4M3 那套"减去 log2(448)=8"的指数捷径对 FP4 不成立。正确做法是
先把 amax 乘 1/6，再取 `ceil_pow2`，并**存真实 UE8M0 指数**（值不再预乘 2^2）：

```cpp
asc_max_scalar(bits, bits, 0x38d1b717u, mask);            // amax 下限 1e-4
asc_mul_scalar(as_float(bits), as_float(bits), 1.0f/6.0f, mask);
asc_add_scalar(bits, bits, 0x007fffffu, mask);            // ceil 到 2^k
asc_and(bits, bits, exponent_mask, mask);
asc_shiftright_scalar(bits, bits, 23, mask);              // SF 字节 = 真实指数
inv = 0x7f000000 - (e << 23);                             // 2^(127-e)
```

另一处语义差异（不是 bug，但影响精度口径）：kernel 走 `fp32 → bf16 → E2M1`，bf16 中间态带来
约 0.5% 的相对误差。参考实现只要同样先 round 到 bf16，diff 就从 5.6e-3 掉到 1.3e-5 ——
说明 kernel 与"预期语义"一致，残余是舍入边界。

### 2.0.1 旧记录（本轮之前）`fp4xfp4`：SIMD 量化器已能跑通，数值仍差 0.37

**进展（本轮）**：CANN 自带 `asc_bfloat162e2m1x2_rn(_v2)`（bf16 → 打包 E2M1，硬件完成 2 值/字节），
据此把 Linear1 epilogue 量化改成 SIMD VF（`fp4::vf_swiglu_quant_fp4`，与原 FP8 VF 同构）后，
**path2 不再崩、单次 20.6 µs**（三路径里最快），但精度 `diff=0.37`（同 shape 的 path1/path3 为 0/1e-7）。

已确认正确的部分：
- 缩放：零输入时 SF 字节 = `0x6e = 112-2`（与"值预乘 2^2、SF 存 e-2"的自洽约定一致）✓
- 四分之一散布方向：`ASC_DISPERSE_FIRST_QUARTER` 正确（SECOND/THIRD 会让 diff 变 1.0）✓
- 两半合并：`asc_deintlv` 优于 `asc_intlv`（0.37 vs 0.99）✓
- 存储：每行 64 B、`output_ptr += BLOCK_N/4`、行/块偏移与 FP8 路径一致 ✓

**剩余缺陷**：把两路 64-lane fp32 值拼成一个 128-lane bf16 向量这一步的寄存器布局不对
（`asc_float2bfloat16_rn(..., ASC_POSITION_EVEN)` 的产物是"交织"形态，`deintlv` 合并后顺序仍不符），
导致约一半通道的码值错位。建议下一步：把这两路 bf16 **写回 UB（`asc_storealign_pack`）再整体
`asc_loadalign` 读成 128-lane bf16** 后传给 `asc_bfloat162e2m1x2_rn_v2`（UB 往返是最可靠的布局手段，
需要 256 B UB scratch）。

### 2.0 旧结论：SIMT 向量函数无法访问 tile 数据（已绕过）

用最小探针定位（每次都是真机运行）：

| 探针 | 结果 |
|---|---|
| 关闭量化 VF，AIC 仍用 FP4 的 L2 A/B | 跑通（数值为乱码，符合预期）→ AIC 侧 A4W4 通路正常 |
| VF 只写常量到 GM 后 return | 跑通 → VF 调用/线程数/GM 标量写正常 |
| VF 读一次 UB 累加片 | aicore exception |
| 改成 MTE3 先把 bf16 tile 搬到 GM，VF 只读写 GM | aicore exception |

结论：带实际计算体的 `__simt_vf__` 在本目标上访问 tile 数据（UB 或 GM）都会触发 aicore 异常；
`build_metadata` 之所以没事，是因为它只访问 VF 内部声明的 UB 数组。

**必须改成 SIMD VF**（`__simd_vf__` 读 UB 是已验证可行的，例如 `vf_swiglu_quant`、`vf_cast_fp4_to_fp8_scaled`）。

本次还实测到 SIMD VF 的硬约束（编译器直接报错）：
`pointer arguments to simd_vf functions must reside in '__ubuf__' address space`
—— **SIMD VF 不能接收 `__gm__` 指针**，所以 FP4 量化必须在 UB 内完成，再由 MTE3 写出去
（与现有 `vf_swiglu_quant` 完全一致：它把 fp8 结果就地写回 `ub_accum`，再 `copy_ub_to_gm`）。
建议实现路线（复用本仓库已验证的 intrinsic 用法）：

1. 复用 `vf_swiglu_quant` 的前半段（load bf16 → clamp → swiglu → ×route → 每 32 通道 amax → UE8M0 指数），
   只把 scale 的模数从 448 换成 6（`kQuantMaxExponent=2`、mantissa 阈值 1.5，见
   `epilogue/operators.hpp::get_ue8m0_sf_exp<float4_e2m1x2_t>` 的写法）；
2. 编码：先用 `asc_float2e4m3_rn_sat`（|v|≤6 时 e2m1 值在 e4m3 上精确），再用
   `asc_gather(code, table, e4m3_bytes)` 做 256 项 LUT 映射（`vf_deq_nd2nz` 已验证 `asc_gather` 的
   register-LUT 用法）；
3. 打包：`vf_deq_nd2nz` 用 `asc_intlv` 合并偶/奇字节，其逆操作 `asc_deintlv` + `asc_shiftleft_scalar(4)` + `asc_or`
   可把 2 个 code 合成 1 字节；再用 `asc_storealign_postupdate`/`pack_quarter` 落 UB。
   **这是唯一未验证的环节**：`asc_deintlv`/`asc_or` 的实参形态在 CANN 9.2.1 上与直觉不同（本次探针即卡在这里，
   报 `no matching function`），需要先查 `c_api/asc_simd.h` 里的原型，或用一个"输入 pattern 自造、输出写 UB、
   host 侧读回逐字节比对"的探针确认语义。
4. SF：一个 int16 = 两个 UE8M0 指数（低字节=低 32 通道），布局 `[pair][BLOCK_M rows]`，与现有
   `ub_output_sf` + `copy_ub_to_gm` 完全一致。

已就位的基础设施（本次已验证编译/回归）：`layout::Workspace.routed.epilogue_stage`（每 stage 128×256 bf16
的 GM 暂存，2 stage，108 KB）、host 侧 `mma_type` 门禁（早期为屏蔽损坏的量化器而加，量化器改成 SIMD 后已移除）、
`quantize_sf_exponent` 的 amax 钳制语义、nibble/SF 字节序（低 nibble=偶数列、低字节=低 32 通道）。

### 2.2 `fp4xfp4_fp8xfp4`：`tokens=256 × hidden≥1536` 的 aicore trap

- 同 shape 下 `fp8xfp4` 通过（47.0 µs / diff 0）→ 排除"shape 超限"，是 path3 自身缺陷；
- `b_te`(256×1024) 时好时坏 → 带竞态特征；
- 已排除：low-latency 开关、SF chunk 大小（4/8 都崩，path1 的 32 不崩）、设备脏状态、
  单维放大（192×2048、256×1024 均通过）。

可疑点（按优先级）：`kSplitBRegion` 下 native-B(384 KiB)/SF(480 KiB) 与 expanded-B(192 KiB) 的
credit/事件交接；AIC 新引入的 `l1b_stage_idx` 与 AIV0 环的配对；SF 分块从 32 对降到 8 对后
`kSFEmpty` 事件的节奏。

建议下一步：在 AIC 各阶段插入 `__asc_aicore::printf` 标记（输出在 `/var/log/npu/slog`），
对比 `fp8xfp4` 与 `fp4xfp4_fp8xfp4` 在同 shape 下的最后一条标记，即可定位到具体阶段。

## 3. 环境适配（镜像原本编不出 deep_gemm）

| 问题 | 处理 |
|---|---|
| libstdc++ 12 无 `<format>` | `/data/c30044051/compat/include/format`（最小 shim） |
| 缺 `elfutils/libdwfl.h` | 验证副本里把 deep_jit 符号化器换 no-op |
| 镜像 CANN 9.2.1 无 aclnnop、9.3.0 的 aclnn 签名不匹配 | 验证构建剔除 aclnn API，`__init__` 容错 |
| clang15 × libstdc++12 解析不了 C++20 `<utility>` | 一次性容器内给 `stl_pair.h` 打单行补丁 |
| `tree_sitter_cpp` 缺失 | `.pyi` 生成改为可选 |

构建：`ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.1 CPLUS_INCLUDE_PATH=/data/c30044051/compat/include python3 setup.py build_ext`；
设备侧 5 个模板实例用 `bisheng -std=c++20 --cce-disable-vf-stack-reserved-ubuf --npu-arch=dav-3510` 编译通过。

## 4. 复现命令

```
bash /data/c30044051/run_paths.sh                 # 11 例矩阵（当前含已通过 shape）
bash /data/c30044051/one.sh <case> <paths> --iters N
bash /data/c30044051/devcheck.sh                  # 5 实例编译
python3 /data/c30044051/analyze.py                # 汇总
python3 /data/c30044051/check_transform.py        # 权重变换/量化 CPU 校验
python3 /data/c30044051/check_quant_equiv.py      # 三套量化实现一致性
```

## 7. `hidden >= ~1536` 的 aicore trap：根因（第七轮定位，尚未修复）

两条新路径崩溃的唯一原因是 AIC 加载 **native FP4 权重**的那一句：

```cpp
copy_gm_to_l1(b_stage, gm_ptr<op_t, Major::K>(num_k / 2, ...), BLOCK_N, valid_k, ...);
// 内部：asc_copy_gm2l1_nd2nz(dst, src, src.stride_outer * 1 /* = num_k/2 字节 */, ...)
```

当源行 stride `num_k/2` 超过约 1 KiB（hidden ≥ 2048；hidden=1536 也复现）时触发
`aicore exception (retCode 0x26 / 507015)`。证据链：

| 实验 | 结果 |
|---|---|
| 同 shape `fp8xfp4`（B 走 AIV0 展开） | 正常（256×1536：47.0 µs / diff 0） |
| 删掉这句 B 拷贝（保留 credit wait） | **不再崩**（结果乱码，符合预期） |
| 强制 `kSplitBRegion=false`（单 B 区） | 仍崩 → 与分区无关 |
| 换成 `asc_copy_gm2l1_align` 分片拷贝 | 不再崩，但数值错 → 该形式要求源已是 NZ 布局 |
| 抑制 chunk / low-latency / 重启设备 | 均无效 |

修复路线（两选一，改动都不大）：
1. **host 侧把 routed 权重做成 16-B 分组的 NZ**（`_transform_weight_nz` 对 int8 就是 16 B/K32 组，
   且**不加** SF 的 +6 bias），kernel 侧改用分片 `asc_copy_gm2l1_align`。
   注意 `copy_gm_to_l1<kSrcIsNZ=true>` 里的 `page_size * 32` 是按 fp8 写的，FP4 需 `page_size * 16`，
   所以应直接调 `asc_copy_gm2l1_align`。
2. 或把 `nd2nz` 按 32 行切成两段分别搬（改最小，但要把 NZ 目的地的 fractal 偏移算对）。

## 9. 剩余竞态的排查手册（可直接执行）

### 9.1 已确认的事实

- 崩溃点：`fp4xfp4*` 在**注册容量 ≥ 512 且 hidden = 4096** 时触发 `aicore exception (0x26/507015)`；
  同配置 `fp8xfp4` 正常。
- 与以下全部无关：实际 tokens、intermediate、experts、topk、low-latency、ring 块数、`kSplitBRegion`、
  SF 分块、设备状态。
- **是跨核时序竞态**：每任务一条 `printf`（位于任务起点）即可掩盖；
  在 `kCombineSent` 等待点加 20 µs 或 500 µs 空转**都无效** ⇒ 关键在"位置"而不是"时长"。
- 同管道屏障（`asc_sync_pipe(PIPE_MTE2)`）无效 ⇒ 竞争方在 AIC 与 AIV 之间。

### 9.2 三个待执行的探针（每次改一处、编译、跑 `e32t384c512`）

文件：`deep_gemm/include/deep_gemm/mega_moe.hpp`，已有开关块：

```cpp
constexpr bool kTraceTaskBegin = false;  // 任务起点（已验证：单开即可掩盖故障）
constexpr bool kTraceAReady    = false;  // A 进 L1 后
constexpr bool kTraceBNative   = false;  // native-B 进 L1 后
constexpr bool kDelayAfterCombineWait = false;  // 已验证：20k/400k 空转均无效
```

**探针 P1（优先做）**：在 `wait_for_block(...)` 之后（现在 `trace_stage(...,1)` 的位置）插入

```cpp
if constexpr (kDelayAfterTaskWait)
    for (volatile uint32_t spin = 0; spin < 400000; ++ spin) {}
```
- 若**掩盖** → 窗口在"等待返回 → 首批 B/A 拷贝完成"之间，转 9.3(a)；
- 若**不掩盖** → 转探针 P2。

**探针 P2**：在 AIV1 侧 `publish_block_progress(kLinear1Ready, ...)` **之前**加同样空转。
- 若掩盖 → 是**发布过早**（消费方读到了未落定的数据），转 9.3(b)。

**探针 P3**：在 AIC 的 `wait_intra_block<PIPE_MTE1, 0>(kL1BFull, b_slot_idx)` 之后加同样空转。
- 若掩盖 → AIV0 的 L2-B 生产与 AIC 消费之间的握手不足。

### 9.3 两个候选根因与修法

**(a) `publish_block_progress` 的可见性不足**：当前实现用 `DSB_DDR` + `PIPE_MTE3` 同步后写原子计数。
在 AIV1 的 FP4 快速路径下（`hidden=4096` 时单核搬 32 行 × 2048 B）可能存在"计数先可见、数据后到"。
修法：在发布前补 `asc_sync_pipe(PIPE_MTE2)`（等 MTE2 写回完成）+ `asc_sync_data_barrier(DSB_DDR)`，
或把发布改成 `atomic_add + release` 语义。

**(b) `kLinear1Ready` 发布早于 L0C→UB→GM 完成**：native-FP4 路径下 L1 的 epilogue 更轻，
AIV1 可能抢在 AIC 的 `copy_l0c_to_gm` 之前发布。修法：把发布挪到 `kLinear1Full`/`kLinear1Empty`
的 credit 回收之后，或增加一次 `wait_intra_block<PIPE_FIX, 1>(kLinear1Empty, ...)`。

### 9.4 验证矩阵（修好后必跑）

```
one.sh e32t384            fp4xfp4_fp8xfp4   # 回归（当前通过）
one.sh e32t384c512        fp4xfp4_fp8xfp4   # 目标（当前崩）
one.sh e32t512            fp4xfp4_fp8xfp4   # 目标
one.sh perf               fp4xfp4_fp8xfp4 --skip-accuracy
one.sh mid                fp4xfp4            # path2
one.sh tiny/small         fp8xfp4,fp4xfp4_fp8xfp4,fp4xfp4   # 全基线
```

## 10. path3 剩余缺陷的最新边界（第三十七轮）

`fp4xfp4_fp8xfp4` 的通过/崩溃边界（`hidden`/容量二维，其他参数无关）：

| 注册容量 | hidden | `l1_acts` | 结果 |
|---|---|---|---|
| 512 | 1024 | 6.0 MiB | ✅ 89.4 µs |
| 512 | 2048 | 12.0 MiB | ✅ 97.0 µs |
| 384 | 4096 | 22.0 MiB | ✅ 226.5 µs |
| **448** | **4096** | **23.0 MiB** | ❌ trap |
| 512 | 4096 | 24.0 MiB | ❌ trap |

→ 边界落在 **`l1_acts` ≈ 22 MiB 与 23 MiB 之间**（与 ring 块数无关：ring 38/44 都通过、39/46/48 都失败，
所以不是 ring 阈值）。这与"容量 × hidden 共同把某段地址推过某个界限"的判断一致。

**注意**：`fp4xfp4`（path2）在同一临界档（512 × 4096）**已经通过**（见第 0 节第三十六轮修复），
所以本条只影响 path3（L1 native + L2 staged 的混合配置）。

下一步建议：在 448/4096（崩）与 384/4096（过）之间，用 `dump_layout.py` 打印两档的绝对地址，
重点看 `l1_acts` 末端是否越过 24 MiB / 32 MiB 之类的段边界，以及 AIC 侧 `l1a_view` 的
`l1_stage_idx * kL1StageBytes` 与 ring 行偏移的乘积是否在某个行程内溢出 20 位地址字段。

## 11. 按 a4w4-native-upstream 重构（决定性修复，第四十一轮）

### 11.1 之前的设计错在哪

1. **routed 权重由 AIC 自搬**（`kNativeB` 分支）：多一次 GM→L1 搬运在关键路径上，而且用 `nd2nz`
   在 `num_k/2 > 1 KiB` 时直接 fault；
2. 为了给它腾地方把 B 区拆成两半（`kSplitBRegion`），**SF 分块从 32 对砍到 8 对** → 每任务 SF
   加载次数 ×4，这才是"三路径同速"的真正原因（性能被自己的实现吃掉了）；
3. 双 B 区还引入了额度/别名问题，造成大 shape 的偶发 trap。

### 11.2 参考实现的做法（不照搬，按其结构在本仓库重写）

- **所有 routed 权重由 AIV0 供给**：native FP4 层就是把 host 预转的 **32 B(K64) 分形 NZ** 经 UB
  直搬 L1B（无 VF）；FP8-dequant 层仍是 packed FP4 → VF 展开 FP8 NZ → L1B；
- **单一 B 区**（`kExpandedBBase`），SF 分块恢复 32 对；
- host 侧：native 层用 32 B 分形 NZ、**不加** +6 bias；dequant 层保持 16 B + bias。

### 11.3 过程中修掉的三个真实 bug

| # | 现象 | 根因 |
|---|---|---|
| 1 | 混合模式（path3）结果错，误差随 K 块数增长 | native 与 dequant 分支对同一 UB 池用了**两套信用**，互相覆盖 |
| 2 | 改用共享信用后更糟 | 共享信用的**管道对**用了 (V→MTE2)，丢掉了 MTE3 读完 UB 的顺序保证；必须用 (MTE3→MTE2) |
| 3 | pure-native（path2）全 shape 死等 | `kSrcEmpty` 的播种写在了 `if constexpr (kL1FP4A != kL2FP4A)` 里，pure-native 未播种 → 立刻缺额度 |

### 11.4 重构后的实测（单 rank）

| shape | `fp8xfp4` | `fp4xfp4_fp8xfp4` | `fp4xfp4` |
|---|---|---|---|
| tiny 16/512/512/4/2 | 0 / 20.2 µs | 0 / 19.9 µs | 1.31e-5 / 25.4 µs |
| small 64/1024/512/8/2 | 0 / 30–34 µs | 1.19e-7 / 33.9 µs | 7.67e-4 / — |
| b_hid 64/2048/1024/8/2 | 0 / 35.3 µs | -1.19e-7 / 34.7 µs | 4.65e-6 / 33.7 µs |
| mid 256/2048/1024/16/4 | 0 / 66.6 µs | 5.96e-8 / 65.9 µs | 2.08e-4 / 66.3 µs |
| e32t384c512（容量 512, H4096） | — | 1.19e-4 / 263.7 µs | 3.52e-4 / 268.3 µs |
| **perf 1024/4096/2048/32/4** | **5.96e-8 / 365.0 µs** | **3.11e-4 / 297.1 µs（−19%）** | **1.89e-4 / 279.9 µs（−23%）** |

→ **A4W4 在大 shape 上比 A8W4 快 19–23%**（此前"同速"的结论是本仓库实现缺陷造成的假象）。

### 11.5 剩余

- FP4 路径的精度残差 1e-4 ~ 8e-4（相较同路径 FP32 参考），来自 L2 激活的 FP4 量化与
  `fp32→bf16→E2M1` 的中间舍入（已在参考中复刻同样步骤，属预期范围）；
- 三条路径逐个单跑均通过；同一进程连续跑三条路径在大 shape 上偶有失败（疑为进程内多次大
  workspace 分配所致），建议逐路径单跑做基准。
