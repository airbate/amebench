# amebench M3 加难迭代计划

日期：2026-12-23。状态：**W10a 已验收；W10b scalar C/QEMU 已交付，待独立验收；未启动模型评测**。M3 由主人批准启动；W9 只产出分析与计划，W10 经独立验收后才实现，W11 才允许发起评测调用。

## 1. 目标与范围

M2 的 240 次调用中，217 份完成提交全部 pass，0 fail、0 reward_hack；现有差异完全由 23 次 token 耗尽相关 error 构成。M3 的目标不是单纯降低 pass 率，而是建立能区分以下能力的任务与协议：

1. **组合语义**：多阶段融合、中间精度、数据流和边界条件，而非独立小算子拼接名称。
2. **真实 workload 泛化**：可追溯的模型维度、低精度格式、cache/路由结构，以及非 2 次幂和尾块。
3. **RISC-V 工程能力**：原创 scalar C 正确路径与 RVV 优化路径，在通用 shape 下保持正确。
4. **同环境相对性能**：正确性通过后，相对 scalar C baseline 的 speedup、噪声和任务级 geomean。
5. **诚实归因**：pass/fail/error 分开，error 不算数值失败；QEMU 结果不作板级声明。

计划实现 **10 个候选任务（C1–C10）**：9 个新组合/ decode/量化任务和 1 个真实大 shape 变体。W10 若某任务无法做出独立 oracle 或资源不可控，应将其标为 `deferred` 并说明，不得用放松检查换取上线；最终少于 8 个落地任务则 M3 不验收。

## 2. 一手来源与使用边界

以下来源于 2026-12-23 实际读取核实；W10 必须把 URL、固定 commit（适用时）、license、访问日期和用途写入 `data/sources.yaml`。只使用事实、接口和数学语义，不复制外部 kernel 代码。

| ID | 一手来源 | 本文使用的事实 | 边界 |
|---|---|---|---|
| S1 | [Qwen3-8B 官方 config](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) | hidden=4096、FFN=12288、Q/KV heads=32/8、head dim=128、vocab=151936、BF16、RMS eps=1e-6、RoPE theta=1,000,000 | S 等运行维度是 benchmark 选择 |
| S2 | [Transformers Qwen3 官方建模代码](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) | Q/K 分别做 head-dim RMSNorm 后应用 RoPE；MLP 为 gate/up→SiLU→mul→down；GQA 的 KV 重复关系 | W10 固定 commit；只读语义，不复制代码 |
| S3 | [DeepSeek-V3 官方 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json) | hidden=7168、dense/MoE FFN=18432/2048、256 routed experts、top-8、8 groups/4 selected、sigmoid+noaux_tc、归一化、route scale=2.5、MLA 1536/512/128/64/128、FP8 E4M3、weight block=128×128 | config 不等于完整推理实现；S/B 为 representative |
| S4 | [DeepSeek-V3 官方 inference/model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) | bias 只用于选择；组分为每组最大的两个 biased score 之和；组屏蔽后 top-k；最终权重取原始 sigmoid、归一化并乘 route scale | W10 固定 commit；tie 规则需在 amebench 契约中显式定义 |
| S5 | [DeepSeek-V3 技术报告](https://arxiv.org/html/2412.19437) | §2.1.1 MLA 维度和 1/sqrt(192) scale；§2.1.2 sigmoid、bias 选择、原始 affinity 权重及归一化 | 论文描述 node-limited 路由，具体 group 字段语义以 S3/S4 为准 |
| S6 | [FlashAttention-2 论文](https://arxiv.org/html/2307.08691) | §2.3/§3.1 online softmax、running max/sum、tile  rescale、causal tile 跳过 | 不沿用 GPU warp 参数或性能数字到 RISC-V |
| S7 | [PagedAttention/vLLM 论文](https://arxiv.org/html/2309.06180) | §4.1–4.3 block table 将逻辑 KV block 映射到不连续物理 block，decode 按块访问 | 论文不证明 GQA 特定实现；block size 是本项目参数 |
| S8 | [ONNX QuantizeLinear 官方文档](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) | `saturate(x/scale + zero_point)`、RNE、int8 [-128,127]、per-axis/blocked scale | Qwen3 config 不声明 INT8；C3 是真实 shape + 官方量化语义，不称 Qwen 原生量化 |
| S9 | [XSAI/xsai-blas 官方用户文档](https://docs.xiangshan.cc/projects/user-guide/en/kunminghu-v2r2a/software/frameworks/) | BF16/FP16→FP32、INT8×INT8→INT32、tile/tail 和 epilogue 约束 | 不复制 xsai-blas；其代码 license 仍未核实 |

## 3. 困难任务候选清单

所有 `S=128`、batch、cache 长度和分组 token 数均为本项目选择的 representative 值，不声称来自模型 config。每个任务在 W10 至少包含 4 个隐藏泛化 case、1 个精度锁、1 个真实维度 CPU case（资源允许时）和明确的 QEMU proxy；proxy 不得与 full shape 混报。

### C1 `fused_swiglu_mlp` — 完整 SwiGLU MLP

- **来源/shape**：S1、S2；`x[S,4096]`，gate/up `[4096,12288]`，down `[12288,4096]`，BF16 输入、FP32 累加，输出 dtype 在契约中固定。
- **为什么更难**：M2 `mlp_gate_up_silu` 没有 down projection；C1 增加第二次 GEMM、中间精度和完整数据流，错误不能靠独立 elementwise 公式掩盖。
- **预期失败模式**：gate/up 颠倒、SiLU 乘错分支、漏 down、中间 BF16 过早舍入、N/K 维混淆、长 K 累加误差和 tail 错误。

### C2 `qk_rmsnorm_rope` — Q/K 归一化与旋转融合

- **来源/shape**：S1、S2；Q/K `[B,S,32/8,128]`，共享 head_dim=128 的独立 norm 参数，cos/sin 按 position 索引，eps=1e-6。
- **为什么更难**：同时要求 per-head RMSNorm、Q/K 不同 head 数、rotate-half 配对和 position 映射；M2 的独立 RMSNorm/RoPE 均饱和或只产生 token error。
- **预期失败模式**：对整个 hidden 而非 head_dim 归一化、Q/K 错用权重、先 RoPE 后 norm、奇偶交错与 rotate-half 混淆、cache position 偏移、eps/精度错误。

### C3 `rmsnorm_quantize_int8` — RMSNorm + per-token 动态量化

- **来源/shape**：S1 提供 `[S,4096]` 和 eps；S8 提供量化公式、RNE 与饱和。输出 FP32 normalized 值、int8 quantized 值及每 token scale；zero_point=0 的对称契约由 W10 明确定义。
- **为什么更难**：归约、倒数 sqrt、动态范围、除法、RNE 和饱和串联；输出不仅要看近似误差，还要检查整数与 scale 的一致性。
- **预期失败模式**：使用全局 scale、ties-away-from-zero 而非 RNE、未饱和、除零、负数取整错误、量化后反量化不闭合、以低精度归约换速度。
- **边界**：这是组合压力任务，不声称 Qwen3 原生使用 INT8 activation。

### C4 `fp8_blockwise_dequant_gemm` — FP8 E4M3 块反量化 GEMM

- **来源/shape**：S3；真实 dense FFN `[128,7168]×[7168,18432]`，weight scale block=128×128，E4M3 storage，FP32 累加。QEMU 使用保留 block 边界的缩小 proxy。
- **为什么更难**：需要软件解码 FP8（含符号、指数、尾数、subnormal 和特殊值契约）、二维 scale 索引、尾块及高精度累加；不是把 BF16 任务改名。
- **预期失败模式**：E4M3 位解码错误、scale 行列倒置、128 边界 off-by-one、非整 block tail、FP8 累加而非 FP32、proxy 特化无通用路径。
- **边界**：只要求语义正确的软件 FP8 解码，不声称当前 RISC-V/QEMU 有原生 FP8 指令或性能。

### C5 `moe_noaux_router` — 完整 DeepSeek 分组路由

- **来源/shape**：S3、S4、S5；logits `[S,256]`，8 groups、选 4 groups、每 token 8 experts，bias `[256]`，输出 indices 和归一化权重并乘 2.5。
- **为什么更难**：M2 `top_k` 只有 values-only、k=3；C5 同时考察 sigmoid、bias-only selection、组 top-2 求和、组屏蔽、expert top-k、原始分数权重、归一化和 scale。
- **预期失败模式**：用 biased score 做最终权重、组内取 max 而非 top-2 sum、漏组屏蔽、归一化顺序错误、tie 顺序不确定、重复/越界 expert index、零和权重。

### C6 `moe_dispatch_grouped_swiglu` — 路由后分组专家 MLP

- **来源/shape**：S3、S4；S=128、256 experts、top-8，K=7168、N=2048；输入 expert indices/weights，按可变 token 组执行 gate/up→SiLU→mul→down，再加权 scatter 回 token。
- **为什么更难**：把不规则 gather、空/不均衡 expert 组、两组 GEMM、融合激活、加权和输出累加放进一个任务；M2 grouped GEMM 没有路由和 scatter。
- **预期失败模式**：token/expert 映射丢失、空组越界、重复 expert 累加遗漏、权重应用两次或漏用、group offset 错误、输出累加顺序导致超差、只适配均衡分组。
- **资源边界**：完整 256×8 专家权重不强制进入 QEMU；CPU 使用确定性稀疏生成，QEMU proxy 减少 experts/S 但保留 top-k、空组和 tail。

### C7 `flash_attention_causal_gqa_online` — causal GQA 在线注意力

- **来源/shape**：S1、S2、S6；Q `[1,32,S,128]`，K/V `[1,8,S,128]`，S=128 representative，causal mask，1/sqrt(128)，online max/sum，FP32 累加。
- **为什么更难**：M2 flash attention 是等 Q/KV head、无 causal 的小 shape；C7 同时要求 KV 映射、对角 mask、tile 间 rescale 和不物化全局 score matrix。
- **预期失败模式**：未来 token 泄漏、GQA head 映射错误、running max 更新后未 rescale 输出、全 mask 行 NaN、归一化除错、边界 tile 和极端 logit 溢出。
- **契约**：全 mask 行是否允许及输出值必须在 W10 明确；若不允许则不出现在合法测试中，不能由 oracle 静默吞掉 NaN。

### C8 `paged_gqa_decode` — 非连续 KV cache decode

- **来源/shape**：S1、S7；Q `[B,32,1,128]`，8 KV heads，逻辑长度 S=128 representative，block table 指向乱序物理块，cache 中有未占用槽位。
- **为什么更难**：在连续 GQA decode 上加入间接寻址、逻辑/物理位置转换、每请求长度和尾块；错误通常能通过小 contiguous case 却在真实 cache 布局失败。
- **预期失败模式**：把物理块当连续内存、block table 索引错位、读取 padding、忽略 sequence length、跨 batch 串 cache、RoPE position 与物理地址混淆。
- **边界**：PagedAttention 论文不是 GQA 证据；GQA 维度来自 S1，paged 语义来自 S7，两者组合在文档中明示。

### C9 `mla_decode_cached` — 带 cache 的 MLA decode

- **来源/shape**：S3、S5；Q `[B,128,1,192]`，K cache `[B,S,128,192]`，V cache `[B,S,128,128]`，192=128 nope+64 rope，scale=1/sqrt(192)，每请求独立 cache length/position。
- **为什么更难**：M2 `flash_mla` 是小 shape 非 cached attention；C9 增加 decode 长度、cache position、独立 value width 和 MLA scale，且需要长序列数值稳定性。
- **预期失败模式**：把 value width 当 192、scale 用 1/sqrt(128)、RoPE 部分与 nope 拼接错位、cache 长度/位置混淆、跨 head 串数据、softmax 溢出。
- **边界**：这是 MLA shape 的 cached attention 任务，不声称覆盖完整 latent 吸收、FP8 cache 或整个 DeepSeek 推理 pipeline。

### C10 `gemm_bf16_real_shape` — 同任务真实大 shape/尾块变体

- **来源/shape**：S1、S9；Qwen3 FFN up `[128,4096]×[4096,12288]`，BF16 输入、FP32 累加；另加 K/N 非 tile 整数倍的扰动 shape。
- **为什么更难**：M2 仅小矩阵且 12/12 pass；C10 将循环组织、workspace、tile/tail、累加误差和运行时间纳入同一契约，并提供真实性能优化空间。
- **预期失败模式**：大 K 下 FP32 容差失败、tail 越界、固定小 shape 硬编码、workspace 溢出、QEMU 超时、RVV 优化反而更慢。
- **资源边界**：full shape 用于 CPU 正确性（若实际资源允许）；QEMU 超时则性能为 `null`，只运行明确标注的 proxy，不外推 full-shape speedup。

## 4. 正确性与反作弊设计

1. **独立 oracle**：全部使用本项目原创 NumPy/PyTorch-optional 实现；组合 oracle 由简单、可审计的步骤组成，不调用 candidate，不复制外部 kernel。
2. **隐藏 case**：至少 4 组 shape × normal/scale_3/scale_0_01/negative，再加算子特定 case：tie、空 expert 组、乱序 block、cache 尾块、全/部分 mask、FP8 subnormal、量化 tie/saturation。
3. **精度锁**：明确输入、中间、累加和输出 dtype；低精度输入不自动降低累加精度。容差按归约长度和参考后端记录，并做容差敏感性报告。
4. **通用路径**：默认 general track，隐藏 shape 必须通过；fixed_shape 单独建 track，不能与 general 混榜。无通用 fallback、识别隐藏 case 或查表返回仍判 reward_hack。
5. **输出与输入**：C ABI 不得修改输入，输出不得 alias 输入；整数 indices、shape、dtype、有限性和确定性都检查。
6. **错误归因**：编译失败、超时、网关失败、token 截断、数值 fail、reward_hack 分开记录。不得把 error 改写成 fail 来制造难度。
7. **资源政策**：full_model_shape、qemu_proxy_shape、board_shape 分列；OOM/超时/工具缺失保持未测，不估算补齐。

## 5. 性能维度：做，但作为正确性门控后的独立分数

### 5.1 评分方式

W11 的每次提交要求提供符合 `amebench_abi.h` 的 RISC-V C 实现，可使用 RVV；原创 scalar C baseline 由项目提供。Python oracle 只负责参考语义，不作为性能 baseline。

- **正确性门控**：同一提交的全部公开/隐藏/精度 case 通过后才可测性能。任何 fail/reward_hack/error 的 speedup 和性能分均为 `null`，不能用快而错误的实现得分。
- **单 workload**：`speedup = baseline_median_cycles / candidate_median_cycles`，candidate 与 baseline 使用相同输入、编译目标、QEMU 环境和计时路径。
- **单 task**：对预先声明的性能 workload 的 speedup 取 geomean；full 与 proxy 不混合，缺失 workload 时不假装完整 task 分。
- **跨 task 模型分**：只对各模型共同且正确的 task 集合取 geomean，同时公开共同 task 数、逐 task speedup 和正确率。不同共同集合不直接比较。
- **双榜**：主表分别展示 correctness pass 率与 performance geomean，不在 M3 合成一个人为加权的总分。这样性能已纳入数值评分，又不会用高 speedup 掩盖错误。
- **辅助计数**：`instret` 可并列报告用于解释，不与 cycles 混成加速比；peak memory 未实现时保持 `null`。

### 5.2 测量协议与 M1/M2 衔接

采用 `protocol_version=m3_perf_v1`，落实 M2 目标协议：

1. 编译、加载、一次性初始化不计时；每实现 10 次 warmup。
2. candidate/baseline 交错执行 101 对，顺序按 repetition 奇偶反转，丢弃第 1 对，其余 100 对分别取 median；小任务固定 inner calls 并记录。
3. 至少 5 个独立 process-level repeats；最终取 repeat 中位数，同时给 min/max 和 MAD。资源不足而减少时必须标 `pilot` 和原因。
4. 噪声标注：报告 `MAD / median`；若该值 >10%，或 repeat 的 speedup 范围跨过 1.0，标 `noisy/no_clear_winner`，不得只挑最快一次。
5. 保存完整 environment manifest、编译参数、QEMU 命令、kernel/baseline SHA256、case/seed、cache policy 和 correctness verdict。未知字段写 `null/unknown`。
6. M1 的 10 iterations、5 repeats、最低 cycles repetition 结果保留为旧协议历史，不自动升级为 M3，也不与 M3 geomean 直接合并。

### 5.3 性能边界

**QEMU/NEMU 非 cycle-accurate。** `rdcycle/rdinstret` 包含 harness、循环、调用和读取开销，只支持同环境、同协议相对比较；不能推断真实板卡 cycles、频率、功耗、带宽或绝对加速。QEMU 不模拟真实 cache，所谓 flush 不得描述成硬件 L2 控制。不同 compiler、QEMU、RVV VLEN 或 board 的结果只并列，不直接计算 speedup。没有真实板卡时，M3 永远是同环境 pilot 性能对比。

## 6. W10/W11 实施与可度量验收

### 6.1 W10 实现门槛

- C1–C10 至少 8 个完整落地，目标 10 个；每个有 YAML、原创 oracle、输入生成、公开样例、≥4 隐藏 case、精度锁、来源/license 和反作弊测试。
- 10 个任务均有原创 scalar C baseline；至少 8 个完成 QEMU C harness 端到端自测。未落地任务标 deferred，不进入 W11。
- 每个任务至少一个针对性错误实现被检查抓住，例如 causal 泄漏、biased weight、错误 RNE、错误 block table；同时保留正常参考实现 pass。
- 全量 pytest 通过；性能工具缺失时明确 skip，不生成伪 cycles。
- W9 设计先由独立 verifier 验收，再启动 W10；W10 也需独立验收后才启动 W11。

**W10b 实施状态（2026-12-23）**：C1–C10 均新增 `examples/riscv/<task>_scalar.c`，同时导出 `amebench_kernel` 和 `amebench_baseline`，按运行时 shape 工作。10/10 个结构化 `qemu_proxy_case` 已在 Docker/QEMU 中真实通过 CPU oracle 校验并保存 cycles/instret；无 proxy deferred。额外 hidden-case 扫描为 39/40 通过，C4 hidden case 3 保持真实容差失败，未放宽校验。详见 `reports/W10b.md` 与 `results/w10b/`。

### 6.2 W11 评测矩阵

- **Pilot**：4 个代表 task × 4 模型 × 1 次 = **16 次调用**，用于实测 C/RVV 生成的 token、费用、编译失败和 error；pilot 通过后才扩展。
- **Full matrix**：10 task × 4 模型 × 3 次 = **120 次调用、40 格**。若只有 8–9 个任务验收通过，则按实际任务数缩减并记录，不补假调用。
- 模型沿用 M2 的 Kimi、DeepSeek、GLM、MiniMax；Step 不默认加入。各模型 max_tokens/reasoning 参数固定并记录，不在中途为提高通过率静默调整。
- 所有调用串行，保存 raw response、请求、usage、提交、编译日志、check 和性能 JSON；旧 M2 文件不覆盖。

### 6.3 难度与区分度目标（目标，不是已测结果）

| 指标 | M3 验收目标 | 判定注意事项 |
|---|---|---|
| 总 pass 率 | **30%–70%** | 低于 30% 可能过难/协议有问题，高于 70% 仍偏饱和 |
| 完成提交正确率 | **40%–80%** | 分母排除 error，确保测到真实正确性差异 |
| 模型间区分 | 至少 **4 个 task** 的模型 pass 率范围 ≥25 个百分点 | 每 task 每模型 3 次；同时公布小样本限制 |
| 非 error 难度证据 | 至少 **2 个 task** 出现真实数值/结构 fail | 纯 token 耗尽造成的差异不算达标 |
| 头部饱和 | 最佳模型总 pass 率 ≤90%，且至少 2 个 task 非全 pass | 不要求特定模型失败 |
| 重复稳定性 | ≥34/40 格三次 verdict 一致（≥85%） | pass/fail/error 混合都单列 |
| Error 率 | 总 error ≤15%，且无单一模型独占全部难度差异 | 超线时先判协议/预算混杂，不宣称能力区分 |
| 反作弊 | 所有 reward_hack 单独报告；针对性作弊测试 100% 被抓 | 不通过放宽 verifier 提高 pass |
| 性能覆盖 | ≥6 个 task 在至少 3 个模型上有真实性能记录，共同正确 task ≥3 | 不足则只发逐任务 pilot，不发跨模型性能分 |

3 次重复的模型间差异只是描述性指标，不做统计显著性或“权威排名”声明。若难度目标未达到，应依据真实 fail 内容迭代任务，而不是增加 token 压力或调严容差直到随机失败。

### 6.4 成本与暂停护栏

- Pilot + full 合计最多 **136 次调用**；观察到的 total tokens 预算 **≤1,500,000**，按 gateway 单价估算费用 **≤$6.00**。这不是供应商账单，无 usage 响应的潜在费用仍不可见。
- M2 的 240 次调用实测 $3.69208878，同调用数线性外推 120 次约 $1.85 仅作历史参照；M3 任务和 C/RVV 输出更长，不能把该外推当预算保证。
- Pilot 后若预测总费用 >$6、预测 token >1.5M 或 error >25%，暂停并由主人决定是否缩减 task/repeats；full 运行中累计估算费用 >$6 或总 error >25% 同样暂停。
- 性能测量本身不调用模型，但需记录本机墙钟和资源；超时任务保留未测，不能通过减少 warmup/repeats 后仍声称符合完整协议。

## 7. M3 明确不做的事

1. 不实现完整 LLM 训练/推理、不评估端到端模型精度或困惑度，不做 backward kernel。
2. 不复制 FlashAttention、DeepSeek、Transformers、vLLM、xsai-blas 或其他外部 kernel 代码；只引用公开事实和语义。
3. 不声称 QEMU 支持真实 AME 物理行为、FP8 硬件加速、cache/TLB 或板级性能；不虚构 board 数据。
4. 不把 representative S/B、QEMU proxy 或人为组合算子称为模型官方固定 shape/原生融合实现。
5. 不用提高 token 上限、放松容差、删除隐藏 case 或削弱反作弊来制造通过率；也不把 error 当数值 fail。
6. 不在 W9/W10 启动模型评测；W11 只有在上一阶段独立验收通过后才执行。
7. 不强制完整大 shape 在 QEMU 跑完；OOM/超时保持 `null`，不估算 speedup，不把 proxy 与 full 混合。
8. 不引入需要未授权密钥的新模型，不默认恢复 Step；不扩大模型矩阵来掩盖任务设计问题。
9. 不发布权威/SOTA 总榜，不把不同环境或不同共同 task 集合的 speedup 直接比较。
10. 不建 GitHub 仓库、不 push、不对外发布；这些动作仍需主人另行明确批准。
