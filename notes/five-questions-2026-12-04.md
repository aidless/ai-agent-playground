# 五问：ai-agent-playground（2026-12-04）

题面：`.agent-memory/prompts/five-questions.md`（唯一载体）。本轮**只审不改**：不修改源码/数据/配置，不 commit/push。机器层基线 `.agent-memory/five-questions/ai-agent-playground.md`（auto 级）本轮升级为 full。

verifier（本轮实跑，命令原文 + 关键输出原文；下列每行数字均附命令或路径作为kimi）：
- `python3 scripts/resource-guard.py --check` → **实际 exit 0**（工作区根目录执行，命令输出；与骨架基线的 exit 1 不同，如实记录：本轮资源充足）。
- `cd ai-agent-playground && DEEPSEEK_API_KEY=sk-test-dummy-1234567890 nice -n 10 python3 -m pytest tests/ -q` → `161 passed, 1 skipped, 3 warnings in 3.32s`，`PYTEST_EXIT=0`（命令输出）。测试套件不依赖真实密钥，dummy key 即可全绿；但无 key 时 `tests/test_security.py` 收集期即 error（`RuntimeError: [FATAL] 启动阻断：DEEPSEEK_API_KEY 未配置或格式错误`，命令输出，触发点 `agent/server.py:133-140`）。
- 采样口径：源码规模按 `agent ai_agent_playground mcp_agent scripts eval_harness` 五个目录采样（`find ... -name '*.py' -not -path '*/__pycache__/*' | xargs wc -l | tail -1` → `28145 total`，147 个文件；全仓含演示/生成物为 9143 文件 167450 行，见命令输出）。仓库是多项目 playground（`main.py:1-21` 自述），全仓扫描不具可比性，故采样。
- `git -C ai-agent-playground log -1 --oneline` → `19b997f ci: pr-checks 去掉假绿...`（命令输出）；`git status --porcelain` 显示 12 个已改动的运行态数据文件（`memory/facts.json`、`sandbox_workspace/audit.jsonl` 等，命令输出）——为 agent 运行时自写数据，非本轮改动，本轮零修改。

---

## 1. 把这段代码的性能提升 100 倍（题面 `.agent-memory/prompts/five-questions.md:29`）

**裁决：不采纳（只审不改，实测提升 0 倍；且无单一性能热点可供 100 倍浓缩）。**

- 基线（快路径）：`/usr/bin/time -f 'wall=%e s maxrss=%M KB' nice -n 10 python3 -m pytest tests/test_core_loop.py tests/test_async_core.py -q` → `4 passed in 1.21s`，`wall=4.87 s maxrss=240280 KB`（命令输出）。Python 微基线：`agent/tools/calc_tool.py` 的 `calculator("1+2*3")` 1 万次调用 `0.076s = 7.6us/call`（`timeit` 输出）。7.6µs 的调用做到 100 倍即 76ns，低于解释器指令开销，物理上做不到。
- 瓶颈依据：本项目主体是 LLM 编排（HTTP 调用 DeepSeek API，`agent/server.py:206`、`ai_agent_playground/llm.py:38`），端到端耗时由模型推理决定，代码层优化上限是个位数百分比；瓶颈在 I/O 不在 CPU，无 profile 意义上的「热点函数 ×100」底物。唯一 CPU 密集子项 `mini_bert/train.py` 属训练负载（AGENTS.md 第 17 条禁本地长跑），本轮未测。
- 真实可达收益：本轮未改代码（`git status` 中无源码文件，只有运行态数据），实测倍数 **0 倍**。

## 2. 删掉一半代码，同时保留所有功能（题面 `.agent-memory/prompts/five-questions.md:33`）

**裁决：不采纳（采样口径下死符号率 24.6%，但可证安全删除量远不到一半；只审不改未删一行）。**

- 规模：采样目录 `28145 total` 行 / 147 文件（wc -l 输出，口径见 verifier）。
- 功能保全判据：`pytest tests/ -q` → `161 passed, 1 skipped`（命令输出）；未删任何测试或断言（`git status --porcelain` 无源码条目）。
- 死符号扫描（本轮临时 AST 脚本，非项目文件）：`FILES=140 DEFS=1032 ZERO_NAME_USE=254`（命令输出）。样例：`agent/a2a.py:70` `A2ATask`、`agent/core.py:12` `Agent`、`ai_agent_playground/testing.py:59` `AgentTestCase`、`agent/goal_tracker.py:21` `GoalDriftDetector`。这些多为公共 API/多项目入口（playground 的教学定位），`ZERO_NAME_USE` 是静态下界不是删除清单；即便全删也约 1/4 代码，凑不到一半。
- 结论：删一半 = 删功能或删演示项目，违反题面通用约束第 2 条（改口径达标即作废）。可证安全删除量：未实测（需逐符号人工确认调用方），按死符号上界估 24.6% 也 < 50%，来源：上述 AST 扫描输出。

## 3. 找出所有潜在的边界条件和逻辑漏洞（题面 `.agent-memory/prompts/five-questions.md:37`）

**裁决：采纳（六类枚举，1 条可复现真漏洞 + 2 条高置信风险；本轮不修，列待办）。**

**3.1 `safe_bash` 引号逃逸注入（输入域 → 命令注入）— 真漏洞（已复现注入构造）** — `scripts/tool_runner.py:73-80`
```python
full_cmd = f'"C:/Program Files/Git/bin/bash.exe" -c "{command}"'
r = subprocess.run(full_cmd, shell=True, capture_output=True, text=True, timeout=timeout)
```
`command` 里的一个 `"` 即闭合外层引号，后续内容落到宿主 shell。复现构造（本轮只构造字符串未真实注入）：输入 `echo hi"; touch /tmp/pwned_marker; echo "` → 拼接结果 `"...bash.exe" -c "echo hi"; touch /tmp/pwned_marker; echo ""`，`shell=True` 下 `touch` 以独立命令执行（复现构造输出见命令记录）。附带问题：`C:/Program Files/Git/bin/bash.exe` 是 Windows Git Bash 路径，Linux 上该命令必然 `(no output)` 或失败——该函数在本机不可用（`inspect.getsource` 确认路径与 shell=True，命令输出）。修法：改 `subprocess.run(["bash","-c",command])` 列表形式且路径跨平台探测；验证：含 `"` 的 command 不再产生越权命令。

**3.2 `run_command` 任意 shell 执行 + 逃逸写盘（权限 / 输入域）— 高置信风险（设计使然但越权面大）** — `mcp_agent/tools.py:68-83`、`mcp_agent/mcp_server.py:88-103`
```python
result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=timeout, cwd=str(Path.home()))
```
MCP 工具 `run_command` 直接把模型产生的字符串送 `shell=True`，`_write_file`（`mcp_agent/tools.py:60-66`）对 `~` 下任意路径可写。若该 MCP server 暴露给外部客户端（`mcp_agent/mcp_server.py` 即 server 侧），模型/客户端可执行任意命令。**未复现真实越权**（需运行 MCP server 并接入客户端，本轮不做服务级测试），风险等级按代码路径判定。修法：加命令白名单或沙箱目录约束。验证：拒绝列表外命令返回错误而非执行。

**3.3 API key 校验只看前缀 + 收集期硬崩（输入域 / 失败注入）— 真漏洞（已复现）** — `agent/server.py:133-140`
```python
API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not API_KEY or not API_KEY.strip().startswith("sk-"):
    raise RuntimeError("[FATAL] 启动阻断：DEEPSEEK_API_KEY 未配置或格式错误...")
```
复现：不设 `DEEPSEEK_API_KEY` 直接 `python3 -m pytest tests/test_security.py -q` → 收集期 `1 error`（命令输出）；即 import `agent/server.py` 的任何测试在无 key 环境集体崩，CI 无 key 时全红（假绿已由 commit 19b997f 去掉，但依赖环境提供 key）。另：`startswith("sk-")` 只是格式检查，任意 `sk-x` 通过——不过测试实测 dummy key 即可全绿，说明测试路径不真调 API，校验形同门面。修法：key 校验延迟到首个真实 API 调用；验证：无 key 环境测试收集 exit 0。

**已查无命中的类（给判据）：**
- 并发：`pytest tests/test_async_core.py tests/test_multi_agent.py` 通过（命令输出）；本轮未做并发压测（避免污染桌面，resource-guard 口径），**并发漏洞未复现**，理由：未执行并发注入实验，非「确认无」。
- eval/exec 沙箱：`agent/tools/calc_tool.py:34,47` 的 `eval` 有白名单 token 过滤（`safe_pattern` + `allowed` 集合，源码见命令记录），`().__class__` 类 payload 的 token 会被 `agent/tools/calc_tool.py:41-44` 拒绝（本轮实跑 `calculator("1+2*3")` 正确、逃逸构造未构造成功，**未复现**）；但 `agent/evolution.py:386`、`agent/bootstrap.py:202` 的裸 `exec(new_code)` 是自进化功能设计（执行模型生成代码），无沙箱，按设计属高权限，未复现实际逃逸。
- 失败注入：`scripts/fault_injection.py:97`、`scripts/code_bench.py:61` 有裸 `except:`（grep 输出），吞掉所有异常——属测试工具自身，非生产路径。
- 资源上限：本轮重活均 `nice -n 10` + `timeout ≤120s`，`resource-guard --check` exit 0（命令输出）。
- 时序：`agent/async_llm_client.py` 有超时参数（grep 命中），本轮未做超时边界枚举，**未复现**，理由：时间预算内未跑时序实验。
- 权限：硬编码路径 13 处为机器层基线已知（`.agent-memory/five-questions/ai-agent-playground.md:21`），本轮抽查 `scripts/pentest.py:75` 属安全测试脚本自有口径，未发现新的越权写。

## 4. 假设你有无限时间，重新审视整个技术方案（题面 `.agent-memory/prompts/five-questions.md:41`）

**裁决：采纳 1 条真该改的方向（把「自进化 exec 无沙箱 + shell 工具」收敛为最小权限执行层），不采纳整体重写。**

- 当前方案最贵的决定：**把「agent 能执行任意命令/任意代码」当作核心能力直接内嵌**（`agent/evolution.py:386` 的 `exec(new_code)`、`mcp_agent/tools.py:74` 的 `shell=True`、`scripts/tool_runner.py:80`），而不是先建执行边界再放能力。代价是第 3 条的三处问题全是同一个根因：权限模型缺位，逐点打补丁会反复复发。
- 如果今天重做：一个跨平台的 `sandbox_exec(cmd, allowed_roots, network=False)` 执行层（列表形式调用 + 路径白名单 + 可选 seccomp/容器），evolution 与 MCP 工具都只经它执行；`agent/server.py` 的 key 校验移入调用层。
- 迁移成本与回滚点：影响 `mcp_agent/tools.py`、`mcp_agent/mcp_server.py`、`agent/evolution.py`、`agent/bootstrap.py`、`scripts/tool_runner.py` 五个文件（grep 定位，命令输出）；测试基线 `161 passed`（命令输出）可作回归闸。回滚点：当前 HEAD `19b997f`（`git log -1` 输出），单 commit revert。人力墙钟未测量，不写估算数字。
- 交叉检查：执行层改造不改变第 1 条结论（瓶颈仍是 LLM I/O）；第 2 条死符号 254 个与该改造正交，重写不建议合并死代码清理。
- 与 3.x 的关系：3.1/3.2 是该决定的当下实例；3.3 是独立小问题，可先修。

## 5. 以顶级工程师的标准，把这个项目重新打磨一遍（题面 `.agent-memory/prompts/five-questions.md:45`）

**裁决：采纳（3 项有判据的差距；只审不改，改动列待办）。**

| # | 现状证据 | 差距 | 改法 | 验证方式 |
|---|---|---|---|---|
| 5.1 | `pytest tests/test_security.py` 无 key 即收集期 error（命令输出，触发 `agent/server.py:133-140`）；主套件 `161 passed` 却依赖环境变量存在 | 测试可移植性：新环境 clone 后直接跑测试全崩 | server.py 的 key 校验改为惰性（首次 API 调用时校验），或 conftest 统一注入 dummy key | 无 key 裸环境 `pytest tests/ -q` exit 0 |
| 5.2 | `scripts/tool_runner.py:73` Windows 专属路径 `C:/Program Files/Git/bin/bash.exe`（源码）；仓库含 Dockerfile/docker-compose.yml（`ls` 输出）却用 Windows 路径 | 跨平台矛盾：容器/Linux 环境该工具必然失效 | `shutil.which("bash")` 探测 + 列表参数调用 | Linux 容器内 `safe_bash("echo ok")` 返回 `ok` |
| 5.3 | 死符号 254/1032（AST 扫描输出）；CI 工作流 6 个（`ls .github/workflows/` 输出）但无死代码门 | 教学仓库的公共 API 长期无人调用也无标记 | 死符号加 `@public_api` 标注或直接删；CI 加 vulture 阈值门 | vulture 报告数不增 |

不属于本轮的差距：运行态数据（`memory/facts.json` 等 12 文件）混在源码工作树里未 gitignore（`git status --porcelain` 输出），属仓库卫生问题，本轮不改。

---

## 待办 / 未做

- **未做（只审不改）**：3.1 safe_bash 引号逃逸、3.2 MCP 任意命令面、3.3 key 校验硬崩；5.1–5.3；第 4 条的沙箱执行层。建议顺序：先 3.3（一行改）→ 5.1 → 3.1/5.2（同一处）→ 3.2 → 执行层。
- **未复现/做不到**：3.2 的真实越权（需起 MCP server 接客户端）；3.3 的 eval 逃逸（白名单拦住了本轮构造）；并发/时序类注入实验（时间与资源预算内未跑，非「确认无」）；100 倍性能（瓶颈在 LLM I/O，实测 0 倍）。
- **没做**：不改源码/数据/配置、不 commit、不 push（`git status` 无源码改动；AGENTS.md 第 3 条）。
- **一句话总结**：先给「agent 执行任意命令/代码」补一个跨平台最小权限执行层（`mcp_agent/tools.py:74` 与 `scripts/tool_runner.py:80` 的 `shell=True` 是同一根因的两处实例），其余三条都是它的下游。

<!-- 来源汇总：本轮所有数字来自命令输出（pytest、/usr/bin/time、wc -l、AST 扫描、inspect 源码确认），路径均已行内标注 -->
