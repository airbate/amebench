# amebench 状态板

> 更新人：开源工坊。每次任务状态变化时更新；主人只看这个文件和「需要主人决定」。

## 当前里程碑
- M1：一周 MVP —— RISC-V AME/RVV 算子 agent 的诚实基准 + 测谎仪 ✅ 已完成（2026-12-23，独立验收 7/7）
- M2：权威化迭代 —— 任务来源与评测方法 ✅ 已完成（2026-12-23，W5/W6/W7/W8 全部独立验收通过）
- M3：加难迭代 —— 困难任务 + 性能维度（2026-12-23 晚主人批准启动，持续推进）
  - 流程：W9 区分度分析 + M3 计划 → 独立验收 → W10 实现新 task → 独立验收 → W11 评测矩阵 → 汇报。
  - 验收：A. docs/BENCHMARK_METHODOLOGY.md（含测量协议、环境 manifest、contamination、QEMU 声明、pilot 发布政策）；B. data/sources.yaml（每 task 来源/license/可公开性，真实 shape 带一手链接）；C. ≥20 task，≥一半来自真实模型 workload 或真实 RISC-V AI 仓库；D. ≥5 agent/模型 × 20 task × 3 次重复，原始 JSON 全保存；E. 榜单只发真实数据，不足标 pilot，不写权威排名。
  - 交付顺序：方法论 + sources + 扩展计划（W5）→ 独立验收 → 任务实现（W6）→ 评测矩阵（W7）。
  - 模型权限（主人 2026-12-23 确认）：全部走本机 magpie gateway（http://127.0.0.1:3425），无需新增 key。已 curl 核实 5 个模型在线：`fireworks-nexus/kimi-k3p1-pro-ultrafast`、`fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast`、`fireworks-nexus/glm-5p3-flash-ultrafast`、`fireworks-nexus/minimax-m4`、`stepfun-cn/step-5`。评测记录实际 provider/model id 和原始响应。
  - 成本约束（主人 2026-12-23）：Nexus Pro 月度额度有限，**先跑 pilot（5 task × 5 模型 × 1 次）**估算 token/费用和失败率，再决定是否扩到 20 task × 3 次；矩阵规模调整须写进本文件。
  - 主人决定（2026-12-23，pilot 后）：① Step 5 本轮标未覆盖，不阻塞，保留原始 400 响应；② 修复轮完成后**扩到 20 task × 3 次**，实测记录 token/费用/失败率，原始 JSON 全保存；实际成本或失败率明显超外推（~182k tokens/$1.33）时先暂停并汇报；③ **暂缓建 GitHub 仓库和对外公开**，等修复轮 + 20×3 数据 + README/方法论稳定后再由主人批准。

## 任务状态
| 任务 | 状态 | Worker / 会话 | 证据 | 下一步 |
|---|---|---|---|---|
| W1 骨架+tasks+oracle+verify+作弊测试 | done | amebench-w1（已交付并合并 main） | reports/W1.md + verifier 独立复现：18 passed、12 task、3 个 CLI 自测 pass、5 个作弊用例全被抓、无假检查、无抄袭 | — |
| W1-fix 堵 verifier 发现的 2 个作弊漏洞 | done | amebench-w1 | V3 verifier 通过：四类攻击全拦截、全 shape 探针有效 | — |
| W1-fix2 去 pickle 反序列化 + 堵孙进程逃逸 | done | amebench-w1 | V5 verifier 6/6 通过：pickle/孙进程/oracle-import 全拦截、IPC 无 pickle、README 威胁模型点名 | — |
| W2 runner（qemu/nemu）+ report 榜 | done | amebench-w2（已交付并合并 main） | reports/W2.md + V2 verifier 独立复核通过：24 passed+1 skipped、bench 诚实 exit 2、榜单无假数字、无造假路径 | colima 启动后补真实 RISC-V bench |
| W3 SKILL.md + AGENTS.md + 榜单条目（3 个 agent kernel 真跑） | done | amebench-w3 | V4 verifier 通过：文档与 CLI 一致、榜单 3 条真实、复现一致；3 条非阻塞整改已处理（刷新 JSON、修 SKILL 文案） | — |
| RISC-V 真实 bench（docker/colima） | done（vec_add） | 编排方直接执行 | 真实结果：vec_add RVV 450 cycles vs 标量 467，speedup 1.0378，输出与 oracle 比对误差 0；已上榜单 | W4 补 reduce_sum/sigmoid |
| W4 再补 2 个 task 端到端（reduce_sum、sigmoid） | done | amebench-w4（已合并 main） | 真实 QEMU：reduce_sum 338 vs 338（1.0×）、sigmoid 4188 vs 2246（0.536×，RVV 更慢，如实呈现）；31 passed+1 skipped | — |
| M1 最终端到端独立验收 | done | verifier（sonnet） | 7/7 通过；真实重跑 vec_add 4 次可复现；sigmoid「RVV 更慢」稳健复现 | M1 完成 |
| V1 独立 verifier 验收（不同模型） | done | verifier（sonnet，独立于实现模型） | 独立复现全部属实；额外 4 个攻击测试，2 个被抓、2 个漏（已转 W1-fix） | — |
| M2-W5 方法论 + sources.yaml + 任务扩展计划 | done | amebench-w5（commit 70a104e，已合并 main b12c91b） | 独立 verifier（sonnet）A–E 全 PASS：10 条链接实抓核实、24 task 字段齐全、20/24 真实 workload、命名边界干净 | — |
| M2-W6 任务实现（12 个新 task：yaml+oracle+测试） | done | amebench-w6（commit 56c1a95，已合并 main 31a6f3a） | 独立 verifier（sonnet）6/6 PASS：67 passed+1 skipped 复现、12/12 check pass、7 个作弊用例全抓、BF16 修复非放松标准、真实 shape 与一手 config 一致、oracle 原创 | — |
| M2-W7 评测矩阵 pilot + 修复轮 | done | amebench-w7（修复轮 commit 3dda3a8，已合并 main c71f914） | 修复轮独立 verifier（sonnet）全 PASS：10 retry 真实可复现、旧 raw 未覆盖、统计重算一致、73 passed+1 skipped；25 格 20 pass/5 error（仅 Step），累计 80,425 tokens/$0.272 | — |
| M2-W8 扩展矩阵 20 task × 4 模型 × 3 次（240 调用） | done | amebench-w8（commit 2e8e61f，已合并 main 173c54a） | 独立 verifier（sonnet）全 PASS：240 raw/check 一一对应、219 response id 唯一、统计重算一致、3 模型抽查复现 pass、74 passed+1 skipped。217 pass/23 error（全为 token 耗尽）、934,394 tokens/$3.69、70/80 格三次稳定 | M2 A–E 全部完成 |
| M3-W9 区分度分析 + M3 计划 | done | amebench-w9（commit beace6b，已合并 main 5d13484） | 独立 verifier（sonnet）全 PASS：20 task 数字重算一致、S1–S9 九个来源实抓核实、性能方案完整、未启动评测、74 passed+1 skipped | — |
| M3-W10a 实现 C1–C10（YAML+oracle+examples+反作弊测试） | done | amebench-w10a（commit 1fe94f1，已合并 main 85435e1） | 独立 verifier（sonnet）全 PASS：116 passed+1 skipped、10/10 examples pass、6 个自构造作弊全抓、verify.py 多输出逐输出检查未放松、真实 shape 一致 | — |
| M3-W10b scalar C baseline + QEMU 端到端自测（≥8/10） | done | amebench-w10b（commit ee6c662，已合并 main 461505d） | 独立 verifier（sonnet）全 PASS：10/10 validated、Docker 重跑复现、runner 改动未放松校验、C4 case3 经 NumPy 复现确为大 K 抵消的 FP32 限制（保留失败不放宽）、118 passed+11 skipped | — |
| M3-W11 评测矩阵 pilot（C/RVV：4 task × 4 模型 × 1 次） | done（full 被护栏暂停，待主人决定） | amebench-w11（commit ef3e52b，已合并 main b4ca7d9） | 独立 verifier（sonnet）全 PASS：16 响应真实、统计重算一致、2 格 Docker 重跑复现、124 passed+11 skipped。9 pass / 7 token_truncation（43.75% error）、83,568 tokens/$0.447 | 已按主人决定执行 max_tokens=65536 重跑，见下一行 |
| M3-W11 重跑 pilot（max_tokens=65536，4 task × 4 模型 × 1 次，run label `m3_pilot_max65536`） | done（16/16 pass） | 主人直接指示执行（2026-12-24） | `results/m3/pilot_max65536/`：16 pass / 0 error、全部 finish_reason=stop、237,883 tokens（reasoning 约 202,269）、1106.4s、$0.810；124 passed+11 skipped；详见 `docs/M3_PILOT_MAX65536_RESULTS.md` | — |
| M3-W11 full（10 task × 4 模型 × 3 次，max_tokens=65536，护栏 $7/2.0M） | done | amebench-w11（commit 201b54b，已合并 main ea01786） | 独立 verifier（sonnet）全 PASS：120 raw 与 summary 逐字段一致、统计重算 0 误差、Docker 复现 2 pass + 3 失败日志吻合、126 passed+11 skipped。111 pass/1 compile_fail/3 run_fail/2 timeout/3 gateway_error；1,770,622 tokens/$5.34；35/40 稳定。Kimi 30/30、GLM 29/30、DeepSeek 28/30、MiniMax 24/30 | M3 正确性矩阵完成；饱和目标未达（pass 92.5%），性能协议（m3_perf_v1 speedup）未跑 |
| M3-W12 性能协议 m3_perf_v1（W11 通过提交 vs scalar baseline speedup） | done | amebench-w12（commit eda1d90，已合并 main 996ff2d） | 独立 verifier（sonnet）全 PASS：111 实测/9 gated、10 task 全模型、8/111 noisy、geomean Kimi 1.1945/DeepSeek 1.2250/GLM 1.0006/MiniMax 1.2783、138 passed+12 skipped | M3 完成 |

## 需要主人决定
- **M3 正确性矩阵完成，但难度目标未达**：pass 率 92.5%（目标 30–70%）、完成提交正确率 96.5%（目标 40–80%）、Kimi 30/30 饱和。真实非 error 失败只出现在 2 个 task（moe_dispatch_grouped_swiglu、moe_noaux_router）。下一步选项：① 跑 M3 性能协议（m3_perf_v1：C/RVV vs scalar baseline speedup + 噪声标注，不调模型，成本低）——推荐，这是真正区分度所在；② 再加更难的 task（成本更高）；③ M3 到此为止。
- 主人 2026-12-26 决定：批准建 GitHub 仓库并公开 amebench、重写 README（含结果数据表）；仍不自动发传播稿。

## 今日进展（有实质进展才写）
- 2026-12-26：amebench 公开仓库上线（https://github.com/airbate/amebench），README 重写并附 M2/M3 结果数据表；清理提交历史中的 AI 署名，Contributors 仅保留仓库所有者。
- 2026-12-24：按主人选项 ① 执行 max_tokens 重跑 pilot。`tools/eval_matrix_m3.py` 增加 `--run-label` 与 `protocol` 记录、MiniMax 不再单独覆盖 max_tokens、输出路径改为绝对路径；`tests/test_eval_matrix_m3.py` 同步。新 run label `m3_pilot_max65536`、新输出目录，旧 pilot 全部保留。结果 16/16 pass、0 error、$0.810；full 预测略超 $6/1.5M 护栏，暂停待主人决定。
- 2026-12-23：项目立项；当天完成 M1 全部工作（W1/W2/W3/W4 + 两轮反作弊加固），5 个 worker 交付、5 轮独立 verifier 验收，M1 7/7 通过。
- 2026-12-23：M2 当天完成。W5 方法论+24 task 来源（20/24 真实 workload）、W6 全量任务实现、W7 pilot+修复轮、W8 全量矩阵 240 次真实调用。矩阵结果：Kimi 60/60、DeepSeek 60/60、GLM 52/60、MiniMax 45/60（error 全为 token 耗尽，非作弊）；0 fail / 0 reward_hack；总成本 $3.69 + pilot $0.27。

## 风险与边界
- QEMU/NEMU 非 cycle-accurate：cycles 只做相对比较，README 与报告必须标注。
- 不 copy xsai-blas 代码（license 未核实）：参考实现全部自己写（numpy/torch CPU）。
- 没有真实数字不写榜单结论；不冒充板级数据。
- 名称：amebench，MIT；不使用 KernelBench-RISC-V / 香炉峰 / XiangShan。
- 已获主人 2026-12-26 批准建 GitHub 仓库（airbate/amebench）并 push；传播稿仍待批准。
