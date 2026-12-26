# amebench M3-W11 full 交付报告

日期：2026-12-25。范围：10 个 M3 task × 4 模型 × 3 次独立生成，**120/120 次真实串行调用完成**，所有可提取提交均真实经过 Docker/QEMU proxy 编译与验证。未覆盖任何 pilot 数据，未建仓库或 push。

> **QEMU/NEMU 非 cycle-accurate。** cycles/instret 只支持同环境相对观察；三次重复是独立生成，不是同一二进制的完整性能重复协议。未传 baseline，不计算 speedup/geomean，不作权威排名。

## 1. 交付物

- 扩展 `tools/eval_matrix_m3.py`：full 120 调用、固定协议记录、断点续跑、每次调用后的 $7 / 2M tokens / 25% error 立即暂停护栏、40 格稳定性、性能 spread 和 §6.3 目标汇总。
- `results/m3/full_summary.json`：120 次逐次结果、协议、分类、token/费用/耗时、每模型/task、稳定性、性能和目标对照。
- `results/m3/full/raw/`：120 份完整 raw 请求/响应；`submissions/`：115 份 C；`logs/`：115 份编译/运行日志；`bench/`：111 份 `validated=true` JSON。
- `docs/M3_RESULTS.md`：40 格三次 verdict、失败模式、§6.3 逐项对照、40 格 cycles/instret 中位数/min/max 与 spread 说明。
- `leaderboard/README.md`、`leaderboard/results.json` 由 CLI 重新生成；111 行 full 记录的 notes 标有 `M3 m3_full_max65536`、单次 QEMU proxy、非权威排名。失败/error 不生成伪性能行。
- 新增/更新 harness 测试，覆盖 full 路径、固定 MiniMax reasoning、error 护栏、timeout 归因和空性能 null。

## 2. 实际执行命令

```bash
python3 tools/eval_matrix_m3.py --full-matrix \
  --max-tokens 65536 --timeout 900 \
  --output results/m3/full --run-label m3_full_max65536 \
  > results/m3/full_run.log 2>&1

# 首次后台命令达到 2 小时工具时限被停止后，从已保存的 101 格继续：
python3 tools/eval_matrix_m3.py --full-matrix \
  --max-tokens 65536 --timeout 900 \
  --output results/m3/full --run-label m3_full_max65536 \
  >> results/m3/full_run.log 2>&1

# 仅从保存的 raw 重新归因 timeout 并重建汇总，无新模型调用：
python3 tools/eval_matrix_m3.py --full-matrix --summarize-only \
  --output results/m3/full
python3 -m amebench report --md --json
python3 -m pytest tests/ -q
```

环境：gateway `http://127.0.0.1:3425`；Docker host `unix:///Users/airbate/.colima/default/docker.sock`；镜像 `amebench-riscv:latest`，image ID `sha256:1bda3c1344c884a415752657896a4e63665d8ab0a8147229ddc01ceab17d54f3`。

每次 bench 的实际命令保存在 raw `bench_process.command` 和对应 log，形式为：

```bash
docker run --rm -v "$PWD:/work" -w /work amebench-riscv:latest \
  bench /work/results/m3/full/submissions/<model>/<task>/repeat_<N>.c \
  --task <task> --proxy --json
```

协议：四模型均 max_tokens=65536、temperature=0、gateway timeout=900s；仅 MiniMax reasoning=low；GLM 使用指定 router id。未在中途提高 token、修改 reasoning、放松容差或改变 runner 校验。

## 3. 结果与护栏

| 分类 | 数量 |
|---|---:|
| pass | 111 |
| compile_fail | 1 |
| run_fail | 3 |
| timeout | 2 |
| token_truncation | 0 |
| gateway_error | 3 |

- Kimi 30 pass；DeepSeek 28 pass + 2 run_fail；GLM 29 pass + 1 compile_fail；MiniMax 24 pass + 1 run_fail + 2 timeout + 3 gateway_error。
- 总 pass 率 92.5%；非 error 完成提交正确率 96.5217%（111/115）；error 率 4.1667%。
- 实测 1,770,622 tokens（103,853 prompt + 1,666,769 completion），估算 $5.33749411；gateway 11,193.335230s，bench 84.196345s。
- $7、2,000,000 tokens、25% error 三条护栏均未触发，最终 `status=complete`。无 usage 的 5 个 error 不计入已观测 token/费用，但实际供应商收费不可见。
- 真实数值失败：DeepSeek grouped SwiGLU 两次 `max_abs_error=2.01562`；MiniMax noaux router 一次 expert index `max_abs_error=24`。
- 编译失败：GLM real-shape GEMM repeat 1 缺少 `<stddef.h>`。
- 35/40 格三次分类一致，达到 ≥34/40；5 个不稳定格完整列于结果文档。

## 4. §6.3 验收结论

达到：至少 4 个 task 的模型 pass 率范围 ≥25pp（实测 5）、至少 2 个 task 有真实 run_fail（实测 2）、重复稳定性 ≥34/40（35）、error ≤15%（4.1667%）、性能覆盖数量目标。

未达到：总 pass 率 30%–70%（实际 92.5%）、完成提交正确率 40%–80%（实际 96.5217%）、头部饱和（Kimi 100%，10/10 task 全 pass）。因此 **M3 难度目标没有全部通过，整体仍明显饱和**。模型区分中有多项受 MiniMax infra error 影响，不能包装成能力差异。

反作弊目标本轮保持 `null`：QEMU proxy validated 不等于四项 Python anti-cheat checks；W10 针对性测试由完整 pytest 另行覆盖。性能覆盖虽达标，但未执行完整 101 对/5 process repeats/MAD 协议，不发布跨模型性能分。

## 5. 最终测试与审计

```text
126 passed, 11 skipped in 8.85s
```

11 个 skip 均为宿主机缺少本地 RISC-V compiler/emulator；full 的真实 Docker/QEMU 证据独立保存在上述 bench/log 中。

自动审计确认：120 raw、115 submissions、111 validated bench JSON、115 logs、111 条 full leaderboard 行。未修改 `verify.py`、`oracle.py` 或 runner 校验逻辑；所有未测性能保持 `null`。
