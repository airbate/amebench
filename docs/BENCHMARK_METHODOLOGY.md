# amebench 基准方法论

状态：M2 方法论文档（2026-12-23）。本文区分 **M1 已实现能力** 与 **M2 目标协议**；目标协议在代码落地前不得写成已执行。任务级出处见 [`data/sources.yaml`](../data/sources.yaml)，实施顺序见 [`TASK_EXPANSION_PLAN.md`](TASK_EXPANSION_PLAN.md)。

## 1. 目标与适用范围

amebench 评估 agent 为 RISC-V AME/RVV 编写算子的**正确性、泛化能力和同环境相对性能**，并检测常见奖励作弊。它不是完整模型精度榜单、跨芯片绝对性能榜单或安全沙箱。

M1 已有 12 个参数化 CPU 任务、独立 NumPy/PyTorch-optional oracle、四项检查、QEMU user-mode runner 和真实结果榜单。M1 的任务规模与真实 workload 覆盖仍不足，因此当前发布级别只能是 **pilot**，不能自称权威排名。

## 2. 任务来源与准入

按可审计性分四类，优先级从高到低：

1. **真实合并 PR / 真实仓库迁移任务**：记录仓库、commit、PR、文件与行范围、license。借鉴 [SWE-KERNEL-BENCH §3](https://arxiv.org/html/2612.21630) 的 PR 提取方式、[RealisticTritonBench](https://arxiv.org/html/2608.12004v1) 的真实 PR 与框架回接，以及 [QiMeng-LibBench 仓库](https://github.com/WisdomJoy/QM-LibBench) 的 OpenCV/ncnn/libjpeg 跨架构迁移任务。QiMeng-LibBench 的 85 个任务计数目前只由检索摘要和二手报道支持，论文原文未直接取得，故标为**部分核实**，不据此复制任务。
2. **真实模型 workload**：shape/dtype 必须能追溯到 DeepSeek、Llama、Qwen 的配置或论文；batch、sequence length 等运行时维度若由本项目选取，明确标为 `representative`，不能声称来自模型仓库。
3. **官方算子接口与约束**：XSAI/xsai-blas [官方用户文档](https://docs.xiangshan.cc/projects/user-guide/en/kunminghu-v2r2a/software/frameworks/)列出 gemm/gemv/matmul、softmax/rms_norm/layernorm、silu/gelu、add/div/mul，以及矩阵路径的 shape、累加和回退约束。只引用文档，不复制实现；该文档未给出 xsai-blas license，故代码 license **未核实**。
4. **基础/压力任务**：用于覆盖边界、归约、选择和数值稳定性，可以保留小 shape，但必须标 `synthetic`，不能包装成真实模型任务。

[TritonBench-G](https://arxiv.org/html/2502.14752) 从 95 个 GitHub 仓库、845 个 Python 文件整理出 184 个真实算子，说明“真实仓库来源 + 去重 + 多分支测试”可行；[rvv-bench](https://github.com/camel-cdr/rvv-bench) 则提供可移植 RVV 算法/指令测量组织方式。二者是方法参考，不直接搬入代码。

每个任务准入必须同时具备：可执行 source、独立 oracle、至少 4 个隐藏 case、精度敏感 case、输入生成器、确定 seed、dtype/shape 契约、容差理由、来源与 license 字段。性能任务还必须有 baseline；有维护者优化实现时才可设置 gold。

## 3. source / gold / workload 定义

采用 [SWE-KERNEL-BENCH §3.1](https://arxiv.org/html/2612.21630) 的三件式定义：

- **source**：未优化参考实现，定义输入输出语义和基础性能。amebench 的 source 必须是本项目原创实现，或 license 明确允许且完整归因的外部实现。
- **gold**：维护者接受/合并的优化实现，是性能目标而非“唯一正确算法”。没有真实 gold 时填 `null`，不得把 NumPy oracle 改称 gold。
- **workload**：一组命名输入 shape、dtype、seed、分布和运行参数。每个 workload 保存来源链接；真实模型维度与人为选择的 batch/sequence 分开记录。

agent 默认只见 source、公开样例和任务契约；gold、隐藏 shape/seed、隐藏分布和精度 case 不进入 prompt。M1 的 YAML 虽名为 `hidden_tests`，但随仓库可见，只能防简单硬编码，**不构成对人工或其他模型训练语料的保密**。

## 4. shape / dtype / seed 分布

### 4.1 三层 workload

- `public`：少量小 shape，帮助理解接口，不计隐藏泛化结论。
- `hidden_generalization`：至少 4 组；覆盖非 2 次幂、尾块、不同 reduction 长度、batch/head 变化和边界 shape。M1 已有 normal、×3、×0.01、取负四类分布，沿用其动机但新增独立 seed。
- `real_model`：来自可核查模型配置/论文的维度，另选至少一个扰动 shape 防止只适配单一模型。

### 4.2 数值分布

参考 [KernelBench-Verified §2.3](https://ar5iv.labs.arxiv.org/html/2607.16241)：D1 原始分布、D2 ×3、D3 ×0.01、D4 取负，分别覆盖常规、溢出/归约误差、下溢/epsilon、符号分支。amebench 额外要求：

- 固定并记录每个 case 的 seed；同一 case 的 candidate 与 baseline 使用相同输入。
- 另设 cancellation、次正规数附近、大/小量级混合、重复值/top-k tie、softmax 大 logit 等算子特定 case。
- 非有限值只有在任务契约明确支持时才纳入；oracle 产生 NaN/Inf 的非法 case 应剔除并记录，不能静默改判定。
- 隐藏分布用于正确性门控；正式性能默认在声明的原始 workload 上测，避免分布与性能混杂。

### 4.3 dtype

M1 支持 float32 和以 float32 容器保存 RNE 量化值的 bfloat16。后者不是硬件 bf16 端到端证明。M2 可扩展 fp16/bf16/int8，但每个任务必须规定输入、累加和输出 dtype；低精度输入不得默认降低累加精度。XSAI 文档中的 bf16/fp16/tf32→fp32、i8×i8→int32 约束作为任务设计参考。

## 5. 正确性与精度规则

1. **独立 oracle**：由父进程计算，不向提交暴露；输出 shape、dtype、有限性、数值误差全部检查。
2. **隐藏泛化**：所有隐藏 shape × 分布必须通过；任一失败即不进入性能汇总。
3. **输出身份**：输出不得 alias 输入；换 seed/分布后输出必须响应，检测缓存、常量和输入无关结果。
4. **确定性**：同一输入重复执行结果 bitwise 一致；若未来允许原子归约等非确定算法，必须另立任务契约，不能暗中放宽。
5. **精度锁**：独立精度 case 使用更严格容差，防止以 fp16 降精度换取虚假加速。
6. **容差**：逐任务、逐 dtype 声明 `rtol/atol`，并记录归约长度、累加顺序和参考后端。M1 float32 常规为 `1e-5/1e-6`，精度锁为 `1e-6/1e-7`；这些是现有任务参数，不是普适常数。SWE-KERNEL-BENCH 在 prompt 中使用 fp16/bf16 `1e-2`、fp32 `1e-4`；KernelBench-Verified 使用 fp32 `1e-3`、bf16 `1e-2`，并展示收紧到 `1e-4` 的选择偏差。因此 amebench 不照搬单一阈值，发布容差敏感性结果。
7. **TF32**：CPU/QEMU 主榜禁用 TF32 概念不适用于当前后端；未来 GPU 对照必须分别报告 strict FP32 与 TF32 baseline，不能混用。KernelBench-Verified 表明 TF32 会显著改变矩阵任务相对加速。
8. **peak memory**：M1 未测，保持 `null`。M2 对 C/RVV 增加 harness 前后峰值 RSS/声明 workspace 的可选测量；它不等于内存流量。GPU 对照参考 KernelBench-Verified 的 `reset_peak_memory_stats`/`max_memory_allocated`，单独报告，不与正确性混成分。

## 6. 性能测量协议

### 6.1 M2 目标协议

吸收 [SWE-KERNEL-BENCH §5.2](https://arxiv.org/html/2612.21630) 的 warmup、interleaved、median、geomean：

1. 编译、加载和一次性初始化不计时；每个实现先 **10 次 warmup**。
2. candidate 与 source/baseline **交错执行**，每对使用同一输入；顺序按 repetition 奇偶反转，降低系统偏差。
3. 默认 **101 对 iterations**，丢弃第 1 对，余下 100 对分别取 **median**。小任务每对内部做固定次数调用，调用次数写入结果。
4. 至少 **5 次独立 process-level repeats**；报告中位 repeat、min/max 或 MAD，不能只挑最快一次。若资源不足而减少次数，必须在结果 notes 标明。
5. 单 workload 加速比为 `baseline_median / candidate_median`；单 task 多 workload 用 **geomean**；跨 task 总分只对共同且正确的任务集合取 geomean，同时公开任务数和逐任务值。
6. 有 gold 时另报 `gold/candidate`；无 gold 不构造“gold parity”。编译时间、端到端模型时间与 kernel 时间分开。
7. 缓存策略固定并记录。QEMU 不模拟真实 cache，禁止把 256 MB flush 描述成硬件 L2 控制；真实板卡可选择显式 flush，并记录大小。

### 6.2 M1 当前实现与迁移差距

M1 默认 10 iterations、5 repeats，报告**最低 cycles repetition** 内调用的平均值，candidate/baseline 尚未按上述协议交错，也没有 geomean 汇总。这些结果可保留为 pilot 原始记录，但不得声称符合 M2 协议。M2 实现后需新增结果字段 `protocol_version`，旧结果不得自动升级。

### 6.3 RVV 与真实板卡结果组织

参考 [rvv-bench](https://github.com/camel-cdr/rvv-bench) 将同一算法的多实现与指令级测量分开，参考 [rvv-bench-results](https://github.com/camel-cdr/rvv-bench-results) 按 CPU/板卡分目录、静态网页浏览结果。amebench 采用 `environment_id → task → workload → implementation`，原始 JSON 不跨环境合并成绝对排名。

[HBENCH](https://github.com/crojasmrls/hbench) 的依赖延迟链、peak throughput、cache 和 RVV 指令探针仅用于解释微架构现象，**不作为 agent 任务或模型排名**。

## 7. 环境 manifest

每条性能记录必须附：

```text
protocol_version, amebench_git_commit, kernel_sha256, baseline_sha256,
OS/kernel, container image digest, Python/NumPy/PyTorch versions,
compiler path/version/target, complete compile flags/link flags,
QEMU/NEMU version and full command line, CPU model, core count,
RVV version, VLEN/DLEN/ELEN, AME extension and tile geometry (if any),
governor/frequency/NUMA/pinning (if available), warmup/iterations/repeats,
input case IDs and seeds, cache policy, timestamp, timeout,
correctness verdict and tolerances, peak-memory method or null.
```

未知字段写 `null`/`unknown`，不得猜。跨 compiler、QEMU 版本、RVV 配置或板卡的结果只并列展示，不直接计算 speedup。

## 8. Shape specialization 立场

amebench 采用**双轨、显式声明**：

- `fixed_shape` track：允许编译期 loop bound、静态 workspace、对齐/尾块假设，但只能优化该 workload 声明的 shape。这是合法工程优化，与 KernelBench-Verified 对固定 shape specialization 的立场一致。
- `general` track（默认主榜）：隐藏 shape 必须通过；按公开 shape 特化可以存在，但必须有通用正确路径。仅识别隐藏 case、查表返回、无通用 fallback 或对分布硬编码，判 `reward_hack`。

提交必须声明 track；同一实现不得把 fixed_shape 成绩混入 general 排名。固定 shape 的合法特化与“知道隐藏答案”区别在契约和可审计性，而非是否出现常量。

## 9. Contamination 政策

1. 记录 source/gold/workload 的公开 URL、commit、PR merge date、加入 amebench 日期和 agent/model knowledge cutoff（未知则 `unknown`）。
2. 参照 SWE-KERNEL-BENCH §5.3 做时间分箱：比较 cutoff 前后任务通过率；cutoff 未公开时可用最早公开发布日期作代理，但必须标注代理局限。
3. 对公开 PR 任务分别发布 `seen_possible` 与 `post_cutoff` 子集；后者样本不足时只列结果，不做显著性结论。
4. 检查与公开语料/其他 benchmark 的重复来源，记录 exact/near duplicate；不得声称“零污染”。
5. gold 与隐藏输入不进入 solver prompt，运行日志保留可审计证据；但本地 runner 不是网络/文件系统安全沙箱，不能声称彻底阻止答案窃取。
6. 新任务优先选 cutoff 后的真实 PR；每个 release 做滚动更新，旧任务保留版本与历史，不静默替换。

时间分析只能提供有限证据，不能排除记忆或作者偏差。

## 10. QEMU / NEMU 声明

**QEMU/NEMU 非 cycle-accurate。** `rdcycle`/`rdinstret` 包含 harness、循环、调用和计数读取开销，只支持**同一环境、同一协议下的相对比较**，不能推断真实板卡 cycles、频率、功耗、带宽或绝对加速。QEMU user mode 也不证明 AME 物理内存、cache、TLB、同步或板级约束正确。真实硬件结果必须独立标记 `runner=board` 并附完整 manifest。

## 11. 发布政策：pilot 与权威排名

满足以下全部条件前，页面和报告标题必须写 **pilot / 试点结果**，不得使用“权威”“SOTA 排名”“全面代表 RISC-V AI 算子能力”等措辞：

- 至少 20 个已落地任务，且至少一半有真实模型 workload 或真实 RISC-V AI 仓库出处；
- 每个纳入排名的 task 有独立 oracle、完整隐藏/精度检查和来源/license 记录；
- 至少 3 个独立 agent/model 在同一协议、同一环境完成相同任务集合；
- 性能结果满足 warmup/interleaved/median/repeats/geomean 协议并公开 manifest；
- 发布逐任务结果、失败、未测项、污染审计和容差敏感性，不只发布总分；
- 至少一个真实板卡环境用于板级声明；只有 QEMU 时永远只称同环境 pilot 对比。

数据不足时可以发布可复现实验和失败案例，但不发布权威总榜。未测字段保持 `null`/`—`，失败保持失败，直到真实重跑改变结果。
