# amebench 任务扩展计划（M2）

日期：2026-12-23。目标：从 12 个 pilot 任务扩展到 **24 个已定义任务**，其中 **20/24** 规划接入真实模型 workload；其余 4 个为官方接口/基础压力任务。W6 已实现 12 个新增任务的 YAML、原创 NumPy oracle、诚实 Python 参考实现和小 shape 自测；真实模型 shape 仅记录来源，尚未运行，新 C 实现也尚未完成。

## 1. 来源基线

- 官方接口：[XSAI/xsai-blas 用户文档](https://docs.xiangshan.cc/projects/user-guide/en/kunminghu-v2r2a/software/frameworks/)，只引用算子类别和约束，不复制代码。
- DeepSeek：[DeepSeek-V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)，hidden=7168、dense FFN=18432、MoE FFN=2048、256 routed experts、每 token 8 个 active experts、q/kv LoRA rank=1536/512、qk nope/rope=128/64、value=128。
- Llama：[Llama 3 论文 Table 3](https://arxiv.org/html/2407.21783)，8B hidden=4096、FFN=14336、Q/KV heads=32/8；精确 vocab=128256 来自[公开镜像 config](https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/raw/main/config.json)。官方 Meta config 返回 401，未直接核实。
- Qwen：[Qwen3-8B config](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json)，hidden=4096、FFN=12288、Q/KV heads=32/8、head dim=128、vocab=151936。
- 真实仓库/PR 方法：[TritonBench](https://arxiv.org/html/2502.14752)、[RealisticTritonBench](https://arxiv.org/html/2608.12004v1)、[QiMeng-LibBench](https://github.com/WisdomJoy/QM-LibBench)。后续若引入其具体任务，必须逐任务记录 PR/commit/license；本轮不复制任何实现。

`S=128`、decode token 数等运行维度是本项目选择的 representative 参数，不是模型 config 中的固定值。完整字段和 license 状态见 `data/sources.yaml`。

## 2. 24 个任务清单

“真实”表示计划中有可溯源的真实模型 shape；现有 12 个任务的当前小 shape 仍是 synthetic。“oracle 已有”仅指 M1 小 shape CPU oracle，真实 dtype/shape 仍需扩展验证。

| # | Task | 状态 | 来源 | 计划 workload（除注明外均为真实模型维度） | 真实 | Oracle | 新 C 实现 |
|---:|---|---|---|---|:---:|---|---|
| 1 | vec_add | 已有 | 官方 add + Qwen3 | residual `[S,4096]+[S,4096]` | 是 | 已有，扩 bf16 | 已有 scalar/RVV，扩 workload |
| 2 | reduce_sum | 已有 | 基础归约 | 现有 `[3,12]` 等 + 长尾/消减 case | 否 | 已有 | 已有 scalar/RVV |
| 3 | sigmoid | 已有 | DeepSeek-V3 router | `[S,256]` sigmoid scores | 是 | 已有 | 已有 scalar/RVV，扩 shape |
| 4 | silu | 已有 | 官方 silu + Qwen3 | SwiGLU 中间激活 `[S,12288]` | 是 | 已有，扩 bf16 | 需要 scalar + RVV |
| 5 | softmax | 已有 | 官方 softmax + Qwen3 | attention `[1,32,S,S]`，最后维归一化 | 是 | 已有 | 需要 scalar + RVV |
| 6 | rms_norm | 已有 | 官方 rms_norm + Qwen3 | `[S,4096]`，eps=`1e-6` | 是 | 已有，扩 bf16 | 需要 scalar + RVV |
| 7 | matmul_bf16 | 已有 | 官方 matmul + DeepSeek-V3 | `[128,7168]×[7168,18432]` | 是 | 已有 | 需要 scalar + RVV/AME |
| 8 | group_gemm | 已有 | DeepSeek-V3 MoE | 8 组 `[1,7168]×[7168,2048]` | 是 | 已有 | 需要 scalar + RVV/AME |
| 9 | rope | 已有 | Qwen3 | `x[1,S,32,128]`，cos/sin `[S,64]` | 是 | 已有，扩 bf16 | 需要 scalar + RVV |
| 10 | flash_attention | 已有 | Qwen3 prefill | `q/k/v[1,32,S,128]`，显式 KV 扩展简化 | 是 | 已有 | 需要 scalar + RVV |
| 11 | flash_mla | 已有 | DeepSeek-V3 MLA | `q/k[1,128,S,192]`，`v[1,128,S,128]` | 是 | 已有 | 需要 scalar + RVV |
| 12 | top_k | 已有 | DeepSeek-V3 router | `[S,256]`，k=8；需新增 indices/tie 契约 | 是 | 已有 values-only，不足 | 需要 scalar + RVV |
| 13 | vec_mul | 已实现 | 官方 mul + Qwen3 | SwiGLU gate `[S,12288]*[S,12288]` | 是 | 已有 | 需要 scalar + RVV |
| 14 | vec_div | 已实现 | 官方 div | `[S,4096]` + 近零除数/尾块；不称真实模型 | 否 | 已有 | 需要 scalar + RVV |
| 15 | gelu | 已实现 | 官方 gelu | `[S,4096]`；exact/tanh 分任务参数；不称真实模型 | 否 | 已有 | 需要 scalar + RVV |
| 16 | layernorm | 已实现 | 官方 layernorm | `[S,4096]` + weight/bias；不称真实模型 | 否 | 已有 | 需要 scalar + RVV |
| 17 | gemv_bf16 | 已实现 | 官方 gemv + Llama-3.1-8B | decode LM head `[1,4096]×[4096,128256]` | 是 | 已有 | 需要 scalar + RVV |
| 18 | gemm_bf16 | 已实现 | 官方 gemm + Qwen3 | FFN up `[128,4096]×[4096,12288]` | 是 | 已有 | 需要 scalar + RVV/AME |
| 19 | mlp_gate_up_silu | 已实现 | Qwen3 SwiGLU | `x[S,4096]`，gate/up `[4096,12288]` | 是 | 已有（组合 oracle） | 需要 scalar + RVV/AME |
| 20 | moe_grouped_gemm | 已实现 | DeepSeek-V3 MoE | 8 experts，可变 tokens/group，K=7168、N=2048 | 是 | 已有 | 需要 scalar + RVV/AME |
| 21 | mla_q_projection | 已实现 | DeepSeek-V3 MLA | `[S,7168]×[7168,1536]` | 是 | 已有 | 需要 scalar + RVV/AME |
| 22 | mla_kv_compression | 已实现 | DeepSeek-V3 MLA | `[S,7168]×[7168,576]`，576=512+64 | 是 | 已有 | 需要 scalar + RVV/AME |
| 23 | gqa_attention_decode | 已实现 | Qwen3 GQA | `q[1,32,1,128]`，`k/v[1,8,S,128]` | 是 | 已有 | 需要 scalar + RVV |
| 24 | embedding_lookup | 已实现 | Qwen3 embedding | table `[151936,4096]`，indices `[S]` | 是 | 已有 | 需要 scalar + RVV |

合计：24 个任务；20 个真实模型 workload 计划，4 个非真实基础任务。矩阵、归一化、attention、MoE、位置编码、内存访问均有覆盖，不是 vec_add 类任务的简单改名集合。

## 3. 实施批次与验收

### M2-A：协议和来源先行

1. 给结果 JSON 增加 `protocol_version`、环境 manifest、source/gold/workload ID；旧结果保留 M1 协议标记。
2. 实现 warmup=10、101 对 interleaved iterations、去首对、100 对 median、5 个独立 repeats、逐 workload/task geomean。
3. 校验 `data/sources.yaml`：task 名唯一、URL/license/public 字段齐全、planned 不得被报告为已运行。
4. 将 fixed_shape/general 两轨写进任务契约和报告。

### M2-B：低内存真实 workload（先做 8 个）

优先 `vec_add`、`sigmoid`、`silu`、`rms_norm`、`rope`、`vec_mul`、`top_k`、`embedding_lookup`。每个至少：4 个隐藏泛化 case + 1 个真实模型 shape + 1 个精度 case；真实 shape 在 CPU oracle 验证，QEMU 若资源不足则使用明确标注的 scaled proxy，性能字段不能与 full shape 混报。

### M2-C：矩阵和 MoE（8 个）

`matmul_bf16`、`group_gemm`、`gemv_bf16`、`gemm_bf16`、`mlp_gate_up_silu`、`moe_grouped_gemm`、`mla_q_projection`、`mla_kv_compression` 实际为 8 个。先落地独立 source/oracle 和小 shape 正确性，再运行真实 K/N 的 CPU 校验；AME 任务必须记录 tile、累加 dtype、tail 和 fallback。完整大矩阵若在 QEMU 超时，记 `not_measured`，不得用估算值补齐。

### M2-D：attention 与官方补全（8 个）

`softmax`、`flash_attention`、`flash_mla`、`gqa_attention_decode`、`reduce_sum`、`vec_div`、`gelu`、`layernorm`。重点覆盖长序列稳定 softmax、GQA head 映射、MLA 独立 value width、除零契约、GELU 变体和归约误差。

## 4. 真实 shape 的资源政策

真实维度不等于必须在 QEMU 跑完整模型。每个任务分别保存：

- `full_model_shape`：用于 CPU oracle 正确性和未来板卡测量；
- `qemu_proxy_shape`：可选，保持相同尾块/归约/head 关系但缩小 M/S，名称和结果明确标 `proxy`；
- `board_shape`：真实板卡实际执行 shape，附环境 manifest。

proxy 结果不得写成 full-model 性能，也不得与 full shape 求 geomean。OOM、超时、工具缺失均保留失败/未测状态。

## 5. 后续真实仓库扩展

在 24 个任务稳定后，再增加一个 `migration` split：从 QiMeng-LibBench 的 OpenCV/ncnn/libjpeg RISC-V 任务或真实合并 PR 选择至少 4 个，逐项确认 license、固定上游 commit、移除目标实现、回接原库单元测试，并尽可能做端到端验证。QiMeng-LibBench 的“85”计数目前仅部分核实，且仓库自动板测并不完整，不能直接当作 amebench 已验证结果。

## 6. 从 pilot 升级的门槛

24 个任务全部“文档定义”仍不够。至少 20 个真实落地、20 个真实来源比例保持、三类以上 agent 同环境跑完、M2 测量协议与 manifest 完整、污染/容差审计公开后，才可讨论正式排名；只有 QEMU 时仍不得作板级或权威性能声明。

## 7. M3-W10b scalar C baseline 状态

以下 10 个 M3 task 均有原创通用-shape scalar C，同时导出 kernel/baseline；proxy 数字来自真实 Docker/QEMU 执行，完整 JSON 在 `results/w10b/`。QEMU 非 cycle-accurate，下表不是板级性能声明。

| ID | Task | Scalar C | QEMU proxy / oracle |
|---|---|---|
| C1 | fused_swiglu_mlp | `examples/riscv/fused_swiglu_mlp_scalar.c` | passed |
| C2 | qk_rmsnorm_rope | `examples/riscv/qk_rmsnorm_rope_scalar.c` | passed（双输出） |
| C3 | rmsnorm_quantize_int8 | `examples/riscv/rmsnorm_quantize_int8_scalar.c` | passed（FP32/int8/scale 三输出） |
| C4 | fp8_blockwise_dequant_gemm | `examples/riscv/fp8_blockwise_dequant_gemm_scalar.c` | passed；额外 hidden case 3 容差失败，保留记录 |
| C5 | moe_noaux_router | `examples/riscv/moe_noaux_router_scalar.c` | passed（indices/weights 双输出） |
| C6 | moe_dispatch_grouped_swiglu | `examples/riscv/moe_dispatch_grouped_swiglu_scalar.c` | passed |
| C7 | flash_attention_causal_gqa_online | `examples/riscv/flash_attention_causal_gqa_online_scalar.c` | passed |
| C8 | paged_gqa_decode | `examples/riscv/paged_gqa_decode_scalar.c` | passed |
| C9 | mla_decode_cached | `examples/riscv/mla_decode_cached_scalar.c` | passed |
| C10 | gemm_bf16_real_shape | `examples/riscv/gemm_bf16_real_shape_scalar.c` | passed |

完整模型 shape 未在本轮 QEMU 运行；proxy 与 full 不混报。逐 task cycles/instret 和隐藏 case 细节见 `reports/W10b.md`。
