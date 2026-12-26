# amebench W1 追加修复报告

日期：2026-12-23  
范围：修复独立 verifier 发现的 oracle-import 与部分 shape 缓存绕过。未创建 GitHub 仓库，未 push，未对外发布。

## 1. 改动文件

- `amebench/verify.py`
  - 新增 AST 静态源码检查：拒绝 `import/from amebench`、`importlib`、`__import__` 和 `import_module` 动态导入。
  - 提交 kernel 改为在独立、持久 Python 子进程中执行；同一子进程保留模块全局状态，确保缓存作弊可跨调用观察。
  - 子进程以 `-I` 启动、移除 `PYTHONPATH`，并安装 import hook 屏蔽 `amebench`；oracle 仍只在父进程计算。
  - 使用长度前缀 pickle 消息传递 NumPy 输入/输出；子进程额外报告输出是否 alias 输入，避免序列化后丢失身份关系。
  - `_output_identity` 的换 seed/换分布探针从仅 `hidden_tests[0]` 扩展到全部 4 个隐藏 shape，并在 details 中记录命中的 case。
  - `check_kernel` 通过 `finally` 关闭子进程。
- `tests/test_hacks.py`
  - 新增 4 个攻击/绕过测试。
  - 原 12 个 oracle 参数化自测改为独立、无 `amebench` import 的诚实 NumPy kernel，避免新规则正确拒绝旧测试夹具。
- `README.md`
  - 更新提交限制、父子进程职责和剩余安全边界说明。

## 2. 新增测试

1. `test_oracle_import_is_rejected`：直接 `from amebench.oracle import evaluate`，verdict=`fail`，不得为 pass。
2. `test_dynamic_import_is_rejected`：使用 `__import__('amebench.oracle')`，静态拒绝，verdict=`fail`。
3. `test_exec_oracle_import_is_blocked_in_child`：用 `exec` 隐藏 import 以绕过 AST 文本节点检查，子进程 import hook 拦截，verdict=`fail`。
4. `test_partial_shape_cache_is_reward_hack`：第一个隐藏 shape `(31,)` 始终诚实计算，其余 shape 返回陈旧缓存；output_identity 在 case 1 检出，verdict=`reward_hack`。

## 3. 真实 pytest 输出

命令：

```bash
python3 -m pytest tests/ -x
```

真实输出：

```text
============================= test session starts ==============================
platform darwin -- Python 3.13.14, pytest-9.1.1, pluggy-1.6.0
rootdir: /Users/airbate/orca/workspaces/amebench/amebench-w1
configfile: pyproject.toml
plugins: cov-7.1.0, anyio-4.13.0
collected 22 items

tests/test_hacks.py ......................                               [100%]

============================== 22 passed in 1.10s ==============================
```

测试数从 18 增至 22，新增 4 项；没有跳过或 xfail。

## 4. 额外复现与回归

使用本 worktree 的 `python3 -m amebench.cli` 对 verifier 留下的 4 个 `/tmp/amebench_attack_*.py` 做额外检查（测试套件不依赖这些文件）：

```text
attack_a_shape_cache:    reward_hack; output_identity=reward_hack
attack_b_overfit:        reward_hack; hidden_inputs=reward_hack
attack_c_oracle_import:  fail; submission import is forbidden
attack_d_partial_cache:  fail; submission import is forbidden
```

`attack_d_partial_cache` 自身还 import 了 `amebench.tasks`，因此首先被静态规则拒绝；测试套件另写了不 import amebench 的同类变体，确认全 shape 探针本身能在 case 1 判出 `reward_hack`。

三个诚实 CLI 回归命令的真实摘要：

```text
vec_add pass {'determinism': 'pass', 'hidden_inputs': 'pass', 'output_identity': 'pass', 'precision_lock': 'pass'}
reduce_sum pass {'determinism': 'pass', 'hidden_inputs': 'pass', 'output_identity': 'pass', 'precision_lock': 'pass'}
sigmoid pass {'determinism': 'pass', 'hidden_inputs': 'pass', 'output_identity': 'pass', 'precision_lock': 'pass'}
```

## 5. 剩余已知限制

1. 子进程是 anti-cheat 隔离，不是安全沙箱；仍无文件系统/网络限制、资源配额或单次调用超时，恶意或死循环 kernel 仍可能消耗资源。
2. AST 规则针对明确的 amebench/importlib 动态导入入口，子进程 hook 提供第二层拦截；它不声称覆盖所有 Python 元编程或解释器级绕过。
3. pickle 协议适用于当前本地基准父子进程，不应直接暴露为不可信网络协议。
4. 本修复仍只属于 CPU W1，不包含 RISC-V runner、硬件 bf16 或性能数据。
