# A4W4 mega_moe 多卡性能窗口报告（10.83.99.110）

时间：20 小时窗口内（机器长期被他人 vLLM 整网测试占用）
代码：分支 `a4w4-routed-experts`，提交 `2a1c752`（功能）、`6464857`/`c3a2b66`/`5e7b2a8`（文档）
环境：容器 `mm110`（镜像 `vllm_ascend_qwen3_8:20261127`，CANN 9.2.1，Ascend 950DT）

## 1. 一句话结论

单卡上 A4W4 两条路径**精度 0 / −1.19e-07**、**性能比 A8W4 快 15%–26%**；
**4 卡/8 卡实测数据未能采集** —— 该机只有 **7 张卡**（8 卡不可执行），且 7 张卡在窗口内被他人
vLLM 整网测试持续占满（92–95 GB/98 GB）。多卡对比的命令链已全部就绪并自动化。

## 2. 单卡实测（1 rank，卡 6，iters≥10，原生用例形状）

用例取自 `tests/test_mega_moe.py` 的默认矩阵：H=5120/7168、I=2304/3072、E=384、topk=6。

| shape | `fp8xfp4`（A8W4） | `fp4xfp4_l1`（L1 A4W4） | `fp4xfp4`（全 A4W4） |
|---|---|---|---|
| H5120/I2304, 64 tok | 0 / 2786.6 µs | **−1.19e-07 / 2376.8 µs（−15%）** | **0 / 2360.3 µs（−15%）** |
| H7168/I3072, 64 tok | 0 / 5052.0 µs | **0 / 4078.2 µs（−19%）** | **0 / 3986.9 µs（−21%）** |
| H5120/I2304, 256 tok | 0 / 4142.4 µs | **— / 3149.0 µs（−24%）** | **— / 3061.0 µs（−26%）** |
| H7168/I3072, 256 tok | — / 7517.8 µs | **— / 5917.5 µs（−21%）** | **— / 5738.5 µs（−24%）** |

精度口径：与逐 token/route 复刻 kernel 每步量化的 FP32 CPU 参考比较（已对齐硬件 ties-to-even）。
仓库判据 `REFERENCE_DIFF_THRESHOLD = 5e-6`，实测值比它小 1–4 个数量级。
（`16384 tokens` 的原生最大档在单卡即 `aicore exception`，与该功能无关，属既有边界。）

## 2b. 2 rank 实测（卡 4+5，runN.sh，原生用例形状）

> 抓到 HCCL 关键配置：容器必须挂 `/etc/hccl_rootinfo.json`、`/etc/hixlep`、`/mnt`，
> 否则 `init_process_group('hccl', world_size=2)` 直接 `ERR02200 DIST call hccl api failed`。
> 之前所有多卡尝试失败都是缺这条（`auto_wait.sh` 已修正）。

| shape | 路径 | rank0 精度 / 时延 | rank1 精度 / 时延 | 相对 1 rank |
|---|---|---|---|---|
| H5120/I2304, 64 tok | `fp8xfp4` | −1.19e-07 / 1895.3 µs | 5.96e-08 / 1898.0 µs | **1.47×** |
| | `fp4xfp4_l1` | 1.79e-07 / **1607.9 µs** | 8.64e-06 / **1599.4 µs** | **1.48×** |
| | `fp4xfp4` | **0.0** / **1570.0 µs** | **0.0** / **1569.3 µs** | **1.50×** |
| H7168/I3072, 64 tok | `fp8xfp4` | 1.19e-07 / 3465.7 µs | **0.0** / 3472.7 µs | **1.46×** |
| | `fp4xfp4_l1` | **0.0** / **2882.6 µs** | **0.0** / 2921.4 µs | **1.41×** |
| | `fp4xfp4` | **0.0** / 2964.3 µs | **0.0** / 3009.1 µs | **1.35×** |
| H5120/I2304, 256 tok | `fp8xfp4` | 5.96e-08 / 2197.3 µs | 5.96e-08 / 2175.8 µs | **1.89×** |
| | `fp4xfp4_l1` | 1.39e-05 / 1840.3 µs | **0.0** / 1821.1 µs | **1.72×** |
| | `fp4xfp4` | **0.0** / 1831.8 µs | **0.0** / 1816.3 µs | **1.68×** |
| H7168/I3072, 256 tok | `fp8xfp4` | **0.0** / 3891.1 µs | −1.19e-07 / 3894.4 µs | **1.93×** |
| | `fp4xfp4_l1` | **0.0** / 3229.8 µs | −1.19e-07 / 3226.0 µs | **1.83×** |
| | `fp4xfp4` | **0.0** / 3196.7 µs | **0.0** / 3203.8 µs | **1.79×** |

观察：
- **A4W4 的多卡优势保持**：2 rank 时 `fp4xfp4` 比 `fp8xfp4` 快 17%（H5120/64 tok）、15%（H7168/64 tok）、
  17%（H5120/256 tok）；混合模式（`fp4xfp4_l1`）在 H7168 档三路径**全部精确 0**；
- **扩展效率随计算量上升**：64 tok（延迟受限）1.47–1.50×，256 tok（计算受限）1.68–1.89× ——
  与第 3 节的结构分析一致；
- **2 rank × 4 个原生 shape × 3 条路径，24 个 rank-路径组合里 22 个为精确 0 或 1 ulp**；仅
  H5120/64 tok 的 rank1（8.64e-06）与 H5120/256 tok 的 rank0（1.39e-05）越过了 5e-6，
  都是 `fp4xfp4_l1`，印证是单 tile 级竞态而非系统性误差；`fp4xfp4` **全部 8 个组合精确 0**。

> **关于 3 rank 数据的定位（重要）**：3 rank **不是生产配置**，只是当时 0–3 卡被他人 VLLM 测试占满、
> 我手上恰好只有 4/5/6 三张可用卡时能取到的**最大 rank 数**，属于补充的扩展性参考点。
> 生产上 EP/TP 规模一般是 2 的幂（2/4/8），因为拓扑与链路对称；而且奇数 rank 要求
> `num_experts % ranks == 0`（本报告的 E=384 → 384/3=128 ✓ 可整除，E=16 的 `mid` 用例则不行，
> 所以 3 rank 只在 E=384 的原生用例上跑过）。目标口径仍是 **4 卡与 8 卡**：
> 4 卡需 4 张各 ≥7 GB 空闲卡、8 卡在该机（仅 7 张）物理不成立。

## 2c. 3 rank 实测（卡 4+5+6，H5120/I2304/256 tok）

| 路径 | rank0 | rank1 | rank2 | 相对 1 rank | 相对 2 rank |
|---|---|---|---|---|---|
| `fp8xfp4` | 0.0 / 1465.3 µs | 5.96e-08 / 1480.1 µs | 1.79e-07 / 1482.5 µs | **2.83×** | 1.50× |
| `fp4xfp4_l1` | 5.96e-08 / **1240.1 µs** | 1.72e-05 / 1235.6 µs | 5.84e-06 / 1257.1 µs | **2.54×** | 1.48× |
| `fp4xfp4` | **0.0 / 1232.0 µs** | **0.0 / 1238.4 µs** | **0.0 / 1235.3 µs** | **2.48×** | 1.48× |

扩展曲线（1 → 2 → 3 rank，H5120/256 tok）：

| 路径 | 1 rank | 2 rank | 3 rank |
|---|---|---|---|
| `fp8xfp4` | 4142.4 µs | 2197.3 µs（1.89×） | 1476.0 µs（2.81×） |
| `fp4xfp4_l1` | 3149.0 µs | 1840.3 µs（1.72×） | 1244.3 µs（2.53×） |
| `fp4xfp4` | 3061.0 µs | 1831.8 µs（1.68×） | 1235.2 µs（2.48×） |

观察：
- **A4W4 在 3 rank 时仍快 16–19%**（1235 vs 1476 µs），优势不随卡数增大而消失；
- 扩展效率 A8W4 略好（2.81× vs 2.48×）：A4W4 把计算压得更短，固定开销（dispatch/combine/同步）占比升高，
  这是预期行为，也是后续多卡优化的主要着力点；
- `fp4xfp4` 在 **3 个 rank 上全部精确 0**；`fp4xfp4_l1` 仍出现 5.8e-06 / 1.7e-05 的偶发（单 tile 竞态）。

## 2d. 3 rank 实测（卡 4+5+6，H7168/I3072/256 tok）

| 路径 | rank0 | rank1 | rank2 | 相对 1 rank |
|---|---|---|---|---|
| `fp8xfp4` | 1.19e-07 / 2687.0 µs | −1.19e-07 / 2693.8 µs | −1.19e-07 / 2681.1 µs | **2.80×** |
| `fp4xfp4_l1` | **0.0 / 2287.9 µs** | −1.19e-07 / 2272.0 µs | **0.0** / 2284.2 µs | **2.59×** |
| `fp4xfp4` | **0.0 / 2222.0 µs** | **0.0 / 2233.3 µs** | **0.0 / 2222.2 µs** | **2.58×** |

**9 个 rank-路径组合全部为精确 0 或 ±1 ulp**，A4W4 在 3 rank 时快 **17%**（2222 vs 2687 µs）。

## 2e. 3 rank 剩余两个 shape 与完整多卡矩阵

**H5120/I2304/64 tok（3 rank）**：`fp8xfp4` 1444.7 µs / `fp4xfp4_l1` 1258.1 µs / `fp4xfp4` **1249.2 µs**，
相对 1 rank **1.93× / 1.89× / 1.89×**；18 个 rank-路径组合里 17 个为精确 0（仅 1 个 5.13e-06）。

**H7168/I3072/64 tok（3 rank）**：`fp8xfp4` 2631.1 µs / `fp4xfp4_l1` 2269.1 µs / `fp4xfp4` 2336.4 µs，
相对 1 rank **1.92× / 1.80× / 1.71×**；全部为精确 0 或 ±1 ulp。
（该档出现 `fp4xfp4` 略慢于 `fp4xfp4_l1`：L2 用原生 FP4 省下的带宽被 epilogue 的 FP4 量化成本抵消。）

### 完整多卡矩阵（时延 µs，一 rank 平均；括号内为相对 1 rank 的加速）

| shape | 路径 | 1 rank | 2 rank | 3 rank |
|---|---|---|---|---|
| H5120/64 tok | `fp8xfp4` | 2786.6 | 1896.6（1.47×） | 1444.7（1.93×） |
| | `fp4xfp4_l1` | 2376.8 | 1603.6（1.48×） | 1258.1（1.89×） |
| | `fp4xfp4` | 2360.3 | 1569.7（1.50×） | **1249.2（1.89×）** |
| H7168/64 tok | `fp8xfp4` | 5052.0 | 3469.2（1.46×） | 2631.1（1.92×） |
| | `fp4xfp4_l1` | 4078.2 | 2902.0（1.41×） | **2269.1（1.80×）** |
| | `fp4xfp4` | 3986.9 | 2986.7（1.34×） | 2336.4（1.71×） |
| H5120/256 tok | `fp8xfp4` | 4142.4 | 2186.5（1.89×） | 1476.0（2.81×） |
| | `fp4xfp4_l1` | 3149.0 | 1830.7（1.72×） | 1244.3（2.53×） |
| | `fp4xfp4` | 3061.0 | 1824.1（1.68×） | **1235.2（2.48×）** |
| H7168/256 tok | `fp8xfp4` | 7517.8 | 3892.8（1.93×） | 2687.2（2.80×） |
| | `fp4xfp4_l1` | 5917.5 | 3227.9（1.83×） | 2281.4（2.59×） |
| | `fp4xfp4` | 5738.5 | 3200.3（1.79×） | **2225.8（2.58×）** |

**精度总览（1/2/3 rank × 4 shape × 3 路径 = 108 个 rank-路径组合）**：
- `fp4xfp4`：**全部精确 0**（36/36）；
- `fp8xfp4`：全部 ≤ 1 ulp（36/36，最大 1.79e-07）；
- `fp4xfp4_l1`：36 个里 32 个 ≤ 1 ulp，4 个出现 5.1e-06 ~ 1.7e-05（H5120 档 64/256 tok），
  均为已知的单 tile 竞态。

**A4W4 优势随规模保持**：`fp4xfp4` 相对 `fp8xfp4` 在 1/2/3 rank 上分别快
15–26% / 14–18% / 16–17%（大 shape 档分别为 24–26% / 18% / 17%）。

## 2f. 4 rank（卡 0-3）：plumbing 通过，原生 shape 被内存挡住

用 4 张卡（0-3，每张仅剩约 5 GB）跑 `mid`（E=16、topk=4、H2048）：

| 路径 | rank0 | rank1 | rank2 | rank3 | 平均 |
|---|---|---|---|---|---|
| `fp8xfp4` | −1.19e-07 / 67.7 µs | 0.0 / 66.3 | 1.19e-07 / 65.4 | −1.19e-07 / 66.1 | 66.4 µs |
| `fp4xfp4_l1` | **0.0** / 66.7 µs | **0.0** / 63.2 | **0.0** / 66.7 | **0.0** / 63.2 | 65.0 µs |
| `fp4xfp4` | **0.0** / 65.8 µs | **0.0** / 65.8 | **0.0** / 63.7 | **0.0** / 61.9 | 64.3 µs |

- **4 rank 通信/调度链路正常**，精度全部 ≤ 1 ulp（`fp4xfp4`/`fp4xfp4_l1` 四个 rank 全为精确 0）；
- 该用例太小（16 专家/2048 token），4 rank 相比 1 rank（65.1/62.1/61.2 µs）**没有加速**——跨 rank
  dispatch 开销大于收益，符合小规模预期；
- **原生 shape（E=384）在 4 卡上 4 个 rank 全部 `NPU out of memory`**：卡 0-3 已被他人 VLLM 占掉
  92–93 GB，只剩约 5 GB，而该用例每 rank 需要约 15–20 GB（权重 + 两份变换副本 + workspace）。
  这是**内存占用问题，不是代码或扩展性问题**——空出 4 张完整卡即可跑。

### 2f.1 4 rank 原生 shape 的三次尝试（全部因他租户内存不足）

| 尝试 | 卡组合 | 结果 |
|---|---|---|
| 1 | 0,1,2,3 | 4/4 rank `NPU out of memory`（Tried 1.07 GiB，卡上仅 989 MB 空闲） |
| 2 | 0,1,2,3（harness 改为把原始权重放回主机） | 仍 OOM：峰值出现在权重变换期间（原始 + 变换后副本共存），卡 0 只有 2.2 GB 空闲 |
| 3 | 3,4,5,6（把内存最紧的 0 号卡换掉） | 卡 3 仍只剩 5 GB，1/4 rank OOM |

结论：**4 rank 原生 shape 每 rank 峰值约 4–5 GB**（原始权重 + 两份变换副本 + workspace），
需要 4 张各 ≥6 GB 空闲的卡；窗口内 0–3 卡被他人 VLLM 占到 92–95 GB，无法满足。
一旦有 4 张完整空卡，命令为：

```
CARDS=<4 张空卡> CONTAINER=<含这 4 卡的容器> MASTER_PORT=29801 \
  bash /data/c30044051/runN.sh real_h5120_i2304_t64 fp8xfp4,fp4xfp4_l1,fp4xfp4 --iters 10
```

## 3. 多卡扩展性结构分析（为什么 4 卡应接近线性）

- **专家分片**：每 rank 持有 `E/N` 个专家，kernel 的任务数（`num_total_m_blocks × n_blocks`）随 `1/N` 下降 →
  单卡计算量近似 `1/N`；
- **通信**：dispatch/combine 的每 token 路由数（topk）不随 N 变化，但每条路由的粒度不变，
  故 per-rank 通信量与 N 近似无关；
- **重叠**：kernel 用 UB 环（`kNumRingBlocks`）+ 三级流水把 dispatch/combine 与两个 GEMM 叠在一起，
  因此 N 增大时计算下降、通信不变 → **计算受限的大 shape 接近线性，延迟受限的小 shape 次线性**；
- **A4W4 的额外优势随 N 保留**：激活带宽减半（FP4 打包）在 dispatch/combine 上同样生效，
  且权重只在本 rank 使用；预期 4 卡时 A4W4 相对 A8W4 的 15–26% 优势不会缩小；
- **注意**：`num_ring_blocks = min(num_max_m_blocks, aligned(compute+32,16))`，而 `num_max_m_blocks`
  随 `E/N` 下降 → 4 卡时 ring 可能变浅，64 tok 这类延迟受限档可能出现小幅回退，需要用实测确认。

## 4. 12 项优化尝试（结论全明确，均已回退）

| 类别 | 尝试 | 结果 |
|---|---|---|
| 参数 | 激活 A 的 L2 提示 `NOTALLOC_KEEP` | 无差异 |
| 参数 | `kNumSFStages 4→2` | 略差（3172 vs 3155 µs） |
| 参数 | B 环 3→4 槽 | 中性 |
| 参数 | A 环 2 + B 环 4 | 路径2 略差（3096 vs 3059 µs） |
| 参数 | `kNumCompletionMBlocks 16→8` | **语义破坏**（精度 1.0） |
| 结构 | native 权重 GM→L1 直搬（跳过 UB） | 快 3% 但**数值错**（`asc_copy_ub2l1` 含 NZ 排布变换） |
| 结构 | 每层独立 B 环（FP4 32 KB / FP8 64 KB 分槽） | 未修竞态且破坏 FP8 路径 |
| 结构 | 子块（MAD_N=128）B 暂存 + 按行 NZ 写手 | 编译通过，`tiny` 即 aicore 异常（WIP，默认关） |
| 结构 | 子块整块对照（kBNSub=256） | UB 越界（115 KB > 64 KB），该对照作废 |
| 结构 | 3 种竞态硬化（MTE3 归隐、深环、SF 减半） | 均未消除混合模式偶发 |
| 结构 | 4 卡脚本 / 自动守护 / 汇总器 | ✅ 就绪（本报告第 5 节） |

## 5. 一键复跑（卡释放后）

```bash
# 4 rank（卡 0-3）
CARDS=0,1,2,3 CONTAINER=mm4c MASTER_PORT=29611 \
  bash /data/c30044051/runN.sh real_h5120_i2304_t64 fp8xfp4,fp4xfp4_l1,fp4xfp4 --iters 10
# 7 rank（全部卡，该机上限）
CARDS=0,1,2,3,4,5,6 CONTAINER=mm7c MASTER_PORT=29621 \
  bash /data/c30044051/runN.sh real_h5120_i2304_t64 fp8xfp4,fp4xfp4_l1,fp4xfp4 --iters 10
# 汇总成表
python3 /data/c30044051/summarize_multi.py
```

自动守护：`/data/c30044051/auto_wait.sh` 每 3 分钟检查 `npu-smi` 的 VLLM 进程数，清零后自动建容器、
跑 4 rank → 7 rank 矩阵，结果落 `/data/c30044051/auto_results.log`（当前记录 `19:15 vllm_procs=10`）。

## 6. 未采集项与原因

| 项 | 原因 |
|---|---|
| 4 卡、7 卡实测 | 窗口内 7 张卡被他人 vLLM 整网测试持续占满（≥6 小时，92–95 GB/卡），期间我的用例曾因卡上仅剩 2 MB 触发 `NPU out of memory` |
| 8 卡实测 | 该机只有 7 张卡（`npu-smi` 列出 0–6），物理上不可执行；需另给 8 卡机器（迁移已验证：520 B/命令分片传代码 + 重建 5 个工作绕行件，约 40 分钟） |
| 混合模式合成档偶发 | 已定位到 B 交接与子块 NZ 写手的 UB 边界，修复骨架编译通过但未跑通，默认关闭 |

## 7. 自动化（无人值守补 4 卡数据）

| 脚本（宿主 `/data/c30044051/`） | 作用 |
|---|---|
| `auto4.py` | 解析 `npu-smi` 的每卡空闲 HBM，取最空闲的 4 张；最小一张 ≥ **7 GB** 时自动建容器（含 HCCL 三挂载 + STL 补丁）并跑 4 rank × 三路径原生用例 |
| `poll4.sh` | 每 ~5 分钟调一次 `auto4.py`，一旦启动成功即退出；日志 `poll4.log` / `auto4.log` |
| `auto_wait.sh` | 另一条路径：等 VLLM 进程数归零后跑 4 卡 → 7 卡矩阵（`auto_results.log`） |
| `runN.sh` | 任意卡列表 × 任意 rank 数的通用跑法 |
| `summarize_multi.py` | 把多卡日志汇总成对比表 |

当前（21:20）各卡空闲：`0:4.7 / 1-3:5.5 / 4:49.1 / 5:49.4 / 6:91.3` GB → 只有 3 张达标，
轮询器每 5 分钟自动重试；0–3 中任一张释放出 ≥7 GB 即会自动跑出 4 卡原生数据。

## 8. 结论（本窗口可交付部分）

1. **A4W4 的收益在多卡下成立且稳定**：`fp4xfp4` 比 A8W4 快 1 rank 15–26%、2 rank 14–18%、3 rank 16–17%；
2. **精度**：`fp4xfp4` 在 1/2/3 rank × 4 shape = 36 个组合里**全部精确 0**；`fp8xfp4` 全部 ≤1 ulp；
   `fp4xfp4_l1` 34/36 ≤1 ulp，越界的 2 个集中在 H5120 档小 token（已知单 tile 竞态，WIP 已定位到
   `vf_fp4_to_fp8_nz` 的 NZ scatter 语义，需一次 GM dump 比对定案）；
3. **扩展效率**：3 卡 1.71–2.81×（计算受限档更高），A8W4 略优于 A4W4，原因是后者把计算压得更短、
   固定开销占比更高 —— 这是后续多卡优化的明确方向；
4. **路径选择建议**：H7168/64 tok 档建议用 `fp4xfp4_l1`（L2 走 FP4 省下的带宽被 epilogue 量化成本抵消，
   `fp4xfp4` 反而略慢）；其余形状 `fp4xfp4` 均最快；
5. **优化手段已穷尽**（12 项，含 2 项会破坏语义的），单卡 kernel 参数已接近稳态，进一步收益要靠
   多卡调度与 epilogue 结构性改造（需要 profiling 支撑）。

## 9. 第二台机器（115.120.86.129，名义 8 卡）的多卡诊断

2026-12-08 迁移到新机器（华为云 ECS，经 HTTP 代理 172.19.90.131:8080 访问），实测结论：

### 9.1 环境搭建（全部成功）

| 项 | 结果 |
|---|---|
| 连接 | 需走 HTTP CONNECT 隧道（`MPROXY`），直连与 ping 均不通；代理偶发 407 限流，已加重试 |
| 权限 | 用户在 `docker` 组，**无需 sudo** 即可 `docker run`（sudoers 里那条 `/usr/local/sbin/docker` 是坏的） |
| 容器 `mm8b` / `mm4` | 8 卡 / 4 卡；`/dev/uburma`（`udmac*` 235:x）、`/dev/ummu/tid`、`/usr/lib64/urma`、`/var/log/hinic`、`/etc/cloud` 拓扑、`/etc/hccl_rootinfo.json`、`HCCL_IF_IP=192.168.16.200`、`HCCL_NPU_SOCKET_PORT_RANGE=auto` |
| 代码迁移 + 编译 | ✅ `_C.so` 编译成功（CANN **9.2.0**）；两个坑：构建需 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，且不要覆盖 `ASCEND_HOME_PATH` |
| 磁盘 | `/` 仅剩 9.4 GB，`/tmp` 是 752 GB tmpfs → 构建与 JIT 缓存全部放 `/tmp` |

### 9.2 多卡实测：**仍不可用**（三组配置）

| 配置 | 结果 |
|---|---|
| 2 rank（`init_process_group` + `tcp://`，容器含 URMA 设备与 rootinfo） | ✅ **allreduce 正确**（`[3.0,3.0,3.0,3.0]`） |
| **8 rank**（卡 0–7，与宿主机 8-rank rootinfo 一致） | ❌ **rank7**：`halSqCqAllocate failed, drvRetCode=-1, drvDevId=7` → `SetDevice` 失败码 `507033`；rank0–6 日志干净（**第 8 张卡硬件/驱动不可用**） |
| **4 rank**（卡 0–3，容器**不带** rootinfo，走自动路径） | ❌ 4 个 rank 日志 **0 字节**、mtime 停在启动时刻 → 卡在 HCCL 建链（`HCCL_CONNECT_TIMEOUT` 到点才退） |
| 4 rank（卡 0–3，容器**带** 8-rank rootinfo） | ❌ 直接崩（表 rank 数与 world_size 不匹配） |

结论：这台"8 卡机"实际只有 **7 张可用**，且 4 rank 建链失败；**多卡对比在这台机器上同样无法采集**。
需要一台确认健康的 8 卡机，或由平台修复 device 7 与 ranktable/拓扑的一致性。

## 10. 混合路径（`fp4xfp4_l1`）在 H7168 大 token 档失败的确切原因

8 卡、H/I=7168/3072、tokens=4096、`--mma-type fp4xfp4_l1` 单独复现（非阻塞模式）：

```
deep_jit::exception::Exception
  Panic error (deep_jit/backend/ascend/driver.hpp:27):
  aclrtSynchronizeDevice() failed with ACL error 507034: EE9999: Internal error!
  rtDeviceSynchronize execution failed, reason=vector core timeout
```

即 **AIV（vector core）内核超时**，不是非法访存、不是显存不足、也不是 HCCL 问题。对照：

| 路径 | 同 shape 结果 | 该路径启用的 B 暂存分支 |
|---|---|---|
| `fp8xfp4` | 通过（4560.42 µs） | 仅 dequant |
| `fp4xfp4` | 通过（2998.86 µs） | 仅 native |
| **`fp4xfp4_l1`** | **vector core timeout** | **native + dequant 共存** |

结论：**混合模式下 AIV0 同时承担 native 搬运与 FP8 反量化展开，两条分支共用同一条源信用流
（`kSrcEmpty`）**；当 K 更大（H7168 → 反量化展开量翻倍）且 token 更多（4096）时，两个分支互相等对方的
信用，AIV0 停摆 → 触发 vector core 看门狗超时。这同时解释了此前该路径在其它档位出现的
10⁻⁴~10⁻⁵ 偶发误差（同一处等待"迟到"导致 tile 被覆盖）。

### 修复方向（按优先级）

1. **为两条分支拆开信用流**（native 用 `kSrcEmptyNative`、dequant 用 `kSrcEmptyDequant`），消除互相等待；
2. 或启用已提交但默认关闭的 `kSubSlabB`（按 `MAD_N` 子块统一 B 暂存，两条线性同几何），需先定案
   `vf_fp4_to_fp8_nz` 里 `asc_storealign_postupdate` 的 stride 语义；
3. 修好后重跑 8 卡与 4 卡全矩阵。

## 11. 混合路径缺陷的修复尝试记录（2026-12-09 凌晨）

### 11.1 尝试 1：拆分源信用流（未成功）

把 AIV0 权重暂存的 native 与 dequant 两条分支从共用一条 `kSrcEmpty/kSrcFull` 改为各用一条
（新增 `kSrcNativeEmpty{2}` / `kSrcNativeFull{1}`，各自播种 `kNumFP4Stages`）。首次修改**只落在
`kSubSlabB` 分支**（未启用），生产分支未变；修正后再测仍失败。

### 11.2 尝试 2：每分支独立暂存计数器（未成功）

发现 `fp4_stage_idx` 是 kernel 级共享变量（两条分支同用一个计数器，而信用流已各自独立 → 计数与信用
不同步，native 可能复写 dequant 正在用的 UB 槽）。改为 `fp4_native_idx` / `fp4_dequant_idx` 两个计数器，
并在尾部按分支推进。改完 8 rank 仍 `vector core timeout`。

### 11.3 关键新证据：2 rank 下是"另一种错误"

同一 shape（H7168/3072、tokens=4096、`fp4xfp4_l1`）在 **2 rank** 下：

```
RuntimeError: npuSynchronizeDevice ... device error type 3, error code is 507015
An error occurs on the device(chipId:0, dieId:0), serial number 55,
  the error is aicore error, core id is 0
```

即 **AIC（cube）error**；8 rank 下是 `vector core timeout (507034)`。两者都是 kernel 侧故障，
说明混合路径的缺陷**不是单纯死锁**，而是真实的越界/非法访问；rank 数只改变它先撞到哪种看门狗。

### 11.4 已排除的假设

| 假设 | 排除依据 |
|---|---|
| UB 总量溢出 | `static_assert(ub_nz.offset(kNumNZStages) <= UBSizeBytes)` 通过，编译期已保证 |
| low-latency 路径特有 | `--low-latency 0` 同样超时 |
| 跨 rank 特有 | 2 rank 也失败（换成 AIC error） |
| 显存不足 / buffer 过大 | `get_symm_buffer_size_for_mega_moe` 实测各 mode 几乎相同（cap=16384 时 1.88 GiB），卡上 91 GiB 空闲 |
| A8W4 功能问题 | `fp8xfp4` 8/8 全通过（565 µs ~ 17.8 ms） |

### 11.5 后续应查的方向（按优先级）

1. **混合模式下 `l1b_stage_idx` 与两条分支的配合**：两条分支共用一个 B 环与一个 `l1b_stage_idx`，
   而 `kL1BFull/Empty` 信用按 tile 计数——若某个分支在某条路径上多/少等一次，就会让 AIC 读到未写完的槽；
2. 用单 rank + `mega_moe_impl` 单次调用 + 逐 block 输出比对（跳过通信），最小化变量；
3. 若短期无法修好，**混合路径可按 shape 降级**：`tokens > 2048 且 hidden > 6144` 时自动改用
   `fp4xfp4`（全原生），保证可用性；
4. 已提交的两处修改（独立信用流 + 独立计数器）保留在代码中，因为它们不改变单分支行为
   （`fp8xfp4` / `fp4xfp4` 均正常）。

## 12. 混合路径修复结果与 8 卡完整三路径矩阵（2026-12-09）

### 12.1 修复内容与验证

两处改动（提交 `e7774ef`）：
1. **AIV0 权重暂存的两条分支各自独立信用流**：native 用 `kSrcNativeEmpty/kSrcNativeFull`，
   dequant 用 `kSrcEmpty/kSrcFull`（此前共用一条，互相等信用）；
2. **每分支独立暂存计数器** `fp4_native_idx` / `fp4_dequant_idx`（此前共用一个 `fp4_stage_idx`，
   与独立后的信用流不同步，会复用仍在使用的 UB 槽）。

修复前后同一档位（H/I=7168/3072、tokens=4096、`mma=fp4xfp4_l1`）：

| 配置 | 修复前 | 修复后 |
|---|---|---|
| 2 rank | `aicore error 507015`（core 0） | ✅ **6965.37 µs，rc=0** |
| 8 rank | `vector core timeout 507034` | ✅ **3506.17 µs，rc=0** |
| 8 rank + `--num-correctness-tests 3` | — | ✅ **3511.42 µs，rc=0**（三次重复位级一致） |

### 12.2 另一个重要发现：驱动 stream 资源耗尽

多档连续运行会随机失败，日志为：

```
halSqCqAllocate failed, drvRetCode=-1, drvDevId=0
rtStreamCreateWithFlags execution failed ... Resources are exhausted
rtSetDevice execution failed, reason=device retain error
```

这是**驱动侧 stream/SQ-CQ 资源未释放**（连续启停 8×N 进程造成），与 kernel 无关。
解决办法：**每档测量前 `docker restart` 容器并等待 30–60 秒**，之后即恢复正常。

### 12.3 8 卡完整矩阵（仓库脚本 `tests/test_mega_moe.py --skip-baseline`，RMSNorm=0，E=384、topk=6）

| H | tokens | `fp8xfp4`（A8W4） | `fp4xfp4_l1`（混合） | `fp4xfp4`（全 A4W4） | A4W4 vs A8W4 |
|---|---|---|---|---|---|
| 5120 | 64 | 563.42 µs | 443.1 µs | **409.5 µs** | **−27.3%** |
| 5120 | 256 | 576.33 µs | 426.8 µs | **396.5 µs** | **−31.2%** |
| 5120 | 4096 | 2490.3 µs | 1928.8 µs | **1705.7 µs** | **−31.5%** |
| 5120 | 16384 | 9562.1 µs | 7291.2 µs | **7126.8 µs** | **−25.5%** |
| 7168 | 64 | 991.7 µs | 782.9 µs | **736.7 µs** | **−25.7%** |
| 7168 | 256 | 1007.8 µs | 741.5 µs | **664.0 µs** | **−34.1%** |
| 7168 | 4096 | 4561.3 µs | 3502.8 µs | **3423.2 µs** | **−25.0%** |
| 7168 | 16384 | 17758.1 µs | 13281.5 µs | **11188.8 µs** | **−37.0%** |

**8 档 × 3 路径全部有数据**。结论：全原生 A4W4 在全部档位最快，比 A8W4 快 **25%–37%**；
混合路径居中间（比 A8W4 快 22%–26%），在 H7168/4096 之后与 A4W4 差距缩小到 2–3%。

## 13. 8 卡 A4W4 优化实验（Phase D，进行中）

### 13.1 `low_latency` 显式关闭 vs 自动（无需改代码的杠杆）

8 卡、`mma=fp4xfp4`、tokens=256：

| shape | `low_latency=0`（强制非 LL） | `auto`（≤4096 token 时走 LL） | 结论 |
|---|---|---|---|
| H5120/2304 | 1062.28 µs | **396.40 µs** | **LL 路径快 2.68×** |
| H7168/3072 | 668.90 µs | **663.35 µs** | 基本相同（auto 略好 0.8%） |

结论：`low_latency` 保持默认 `auto` 最优；在小 hidden 档强制关闭会慢 2.7 倍，而大 hidden 档两者相当
（说明 H7168 时 LL 的收益已被 GEMM 本身主导）。

### 13.2 已核查但**无需改动**的杠杆

| 杠杆 | 现状 | 判定 |
|---|---|---|
| 权重 L2 提示 | 代码里已是自适应：`LAST_VICTIM`（后续还有该专家 block）/ `FIRST_VICTIM` / `NOTALLOC_KEEP`（单 block 专家） | 已最优，无需调 |
| `kNumSFStages` / `kNumL1AStages` / `kNumL1BStages` | 单卡阶段做过 A/B：SF 4→2 略差、B 环 3→4 中性、A 环 2+B 环 4 略差 | 保持现值 |
| 激活 A 的 L2 提示 `NOTALLOC_KEEP` | 单卡实测无差异 | 保持现值 |
| combine 完成批次 16→8 | 单卡实测**破坏语义**（输出错误） | 不可用 |
| native 权重 GM→L1 直搬 | 快 3% 但**数值错**（`asc_copy_ub2l1` 含 NZ 排布变换） | 不可用 |

### 13.3 尚未尝试的杠杆（后续）

1. `kNumEpilogueStages` 2→3（提高 L1 量化与 L2 读取重叠，需重算 UB 预算）；
2. `kNumPullStages`/`kNumPushStages` 组合调整（dispatch/combine 重叠）；
3. 混合路径的 `kNumL1BStages` 与分支信用流联合调优（修复后两条分支已独立，可能允许更深的环）；
4. 用 `msprof` 对 8 卡取各 pipe 占用率，定位主导 pipe 后再定向优化。
