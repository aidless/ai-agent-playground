import os

# 部分被测模块在 import 时校验 DEEPSEEK_API_KEY（缺失即 FATAL 阻断收集）。
# 测试不需要真 key：conftest 最先给一个占位值，保独立 clone 下 pytest 可收集；
# 真实联调（e2e/真模型）仍走 README 命令里的显式环境变量。
os.environ.setdefault("DEEPSEEK_API_KEY", "sk-test-dummy-not-real")

import pytest
from agent.tools.registry import ToolRegistry
from agent.state import AgentContext


@pytest.fixture
def tool_registry():
    reg = ToolRegistry()
    reg.register(
        "calc",
        "加法计算",
        {"properties": {"a": {"type": "int"}, "b": {"type": "int"}}, "required": ["a", "b"]},
        lambda a, b: a + b,
    )
    return reg


@pytest.fixture
def fresh_context():
    return AgentContext(trace_id="pytest_001", max_steps=3)
