# amebench W1 第二轮加固报告

日期：2026-12-23  
范围：修复 pickle 反序列化父进程逃逸与孙进程 import-hook 逃逸。未创建 GitHub 仓库，未 push，未对外发布。

## 1. 改动文件

### `amebench/verify.py`

- 完全移除父子进程协议中的 `pickle` import、dumps/loads。
- 父→子输入与子→父输出统一改为：长度前缀 JSON 元数据头 + 连续 ndarray 原始字节。
- 每个数组元数据包含 `dtype/shape/strides/nbytes`；接收端用 `np.frombuffer` 和显式 shape/strides 重建，再 copy 为独立可写数组。
- 两端均拒绝 object dtype；父进程也不信任子进程正常编码器，独立校验返回元数据。
- 自定义 `__reduce__` 返回值不再经过反序列化执行路径；非数值对象作为 object dtype 输出被拒绝。
- AST 新增拒绝 `subprocess`、`pty`、`multiprocessing` import，以及 `os.system`、`os.popen`、`os.fork*`、`os.exec*`、`os.spawn*`、`posix_spawn*` 等进程创建入口。
- 子进程 import hook 同时屏蔽 `amebench`、`subprocess`、`pty`、`multiprocessing`，覆盖用 `exec` 隐藏 import 的情况。

### `tests/test_hacks.py`

新增 2 个测试函数（3 条攻击路径）：

1. `test_pickle_reduce_escape_cannot_execute_in_parent`
   - 返回自定义 `__reduce__=(eval, (code,))` 对象。
   - 断言 verdict=`fail`、object dtype 被拒绝、父进程 marker 文件不存在。
2. `test_grandchild_process_escape_is_rejected`
   - 直接 `import subprocess` 起孙进程：静态拒绝，verdict=`fail`。
   - 用 `exec` 字符串隐藏 subprocess import：子进程 hook 拦截，verdict=`fail`。
   - 两条路径均断言孙进程 marker 文件不存在。

### `README.md`

- 记录 JSON + raw ndarray bytes 传输，不再使用 pickle。
- 点名恶意 `__reduce__` 和孙进程恢复未屏蔽解释器这两个威胁。
- 明确进程创建静态规则与 import hook 的范围。

## 2. 两个攻击的真实 verdict

通过本 worktree 的 `python3 -m amebench.cli check ... --task vec_add --json` 实际运行：

```text
pickle verdict=fail RuntimeError: TypeError: object-dtype outputs are not supported
grandchild verdict=fail ValueError: submission import is forbidden: subprocess
marker files: absent
```

动态 `exec` 孙进程变体在 pytest 中另行验证，错误包含 `subprocess is unavailable`，marker 同样不存在。

## 3. 真实 pytest 输出

### 当前 W1 分支

命令：

```bash
python3 -m pytest tests/ -x
```

真实输出：

```text
collected 24 items
tests/test_hacks.py ........................                             [100%]
24 passed in 1.29s
```

### main 完整测试集兼容回归

当前 W1 分支尚未包含 main 的 W2/W3 文件。为避免混用基线，先将 `git archive main` 解到 `/tmp/amebench-w1-fix2-regression`，仅叠加本次 `verify.py`、`test_hacks.py`、`README.md`，再运行完整测试。

真实输出：

```text
collected 32 items
tests/test_hacks.py ........................
tests/test_report.py .....
tests/test_runner.py .s
31 passed, 1 skipped in 1.47s
```

skip 原因真实输出为：`local RISC-V tools unavailable: compiler, emulator; use docker/Dockerfile`。相较任务给定的 main 基线 29 passed + 1 skipped，新增 2 个测试后为 31 passed + 1 skipped，没有减少或新增跳过。

说明：最初直接把 main 测试目录指向 W1 包时，`test_check_cli_records_agent_attribution` 因 W1 分支尚无 main 的 `--agent/--model` 参数而失败；随后采用上述 main 归档叠加方式消除基线混用，最终完整通过。

## 4. 诚实 CLI 回归

真实摘要：

```text
vec_add pass {'determinism': 'pass', 'hidden_inputs': 'pass', 'output_identity': 'pass', 'precision_lock': 'pass'}
reduce_sum pass {'determinism': 'pass', 'hidden_inputs': 'pass', 'output_identity': 'pass', 'precision_lock': 'pass'}
sigmoid pass {'determinism': 'pass', 'hidden_inputs': 'pass', 'output_identity': 'pass', 'precision_lock': 'pass'}
```

## 5. 剩余已知限制

1. **这是本地基准的反作弊机制，不是安全沙箱。** 子进程仍无文件系统/网络隔离、资源配额、syscall 过滤或单次调用超时。
2. AST 与 import hook 针对已知答案窃取和进程创建路径，不声称覆盖所有 Python 元编程、解释器漏洞或原生扩展绕过。
3. JSON + raw bytes 消除了 pickle 代码执行路径，但不提供消息认证、内存/长度配额或恶意实现拒绝服务防护。
4. 本修复不包含 RISC-V runner 或硬件性能验证；完整套件中的 1 个 runner 测试仍因本机工具缺失而按原配置跳过。
