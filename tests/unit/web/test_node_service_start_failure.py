"""``/api/distributed/node-service/start`` 失败路径回归测试。

对应 2026-12-18 审计 P0：
- 旧实现中 ``TTSNodeService.start()`` 抛异常（如未配置 ``PPC_API_TOKEN``
  时绑定 ``0.0.0.0`` 被 ``ensure_safe_listen_binding`` 拒绝）仍返回
  200 ``{"status": "started"}`` 且 ``_node_service`` 残留为「运行中」。
- 修复后应返回 500 + 错误信息、清理全局状态并允许再次启动；默认 host
  改为回环地址 ``127.0.0.1``。
"""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def reset_distributed_globals() -> Any:
    import src.web.api.distributed as dist

    orig = (
        dist._node_service,
        dist._node_service_loop,
        dist._node_service_thread,
    )
    yield
    (
        dist._node_service,
        dist._node_service_loop,
        dist._node_service_thread,
    ) = orig


class _FailingNodeService:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.stopped = False

    async def start(self) -> None:
        raise RuntimeError(
            "Refusing to bind to non-loopback address '0.0.0.0' without PPC_API_TOKEN"
        )

    async def stop(self) -> None:
        self.stopped = True


class _RecordingNodeService:
    instances: list[_RecordingNodeService] = []

    def __init__(self, config: Any, host: str, port: int, max_concurrency: int) -> None:
        self.host = host
        self.port = port
        self.stopped = False
        _RecordingNodeService.instances.append(self)

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        self.stopped = True


def _fake_manager() -> MagicMock:
    fake_config = MagicMock()
    fake_config.distributed.node_max_concurrency = 2
    fake_manager = MagicMock()
    fake_manager.get_config.return_value = fake_config
    return fake_manager


def _client(monkeypatch: pytest.MonkeyPatch, service_cls: type):
    import src.config.manager_core as manager_core
    import src.distributed.node_server as node_server
    from src.web.app import create_app

    monkeypatch.setattr(node_server, "TTSNodeService", service_cls)
    monkeypatch.setattr(manager_core, "get_default_manager", _fake_manager)
    app = create_app("testing")
    app.config["TESTING"] = True
    return app.test_client()


def test_start_failure_returns_500_and_cleans_state(
    reset_distributed_globals: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.web.api import distributed as dist

    client = _client(monkeypatch, _FailingNodeService)
    resp = client.post("/api/distributed/node-service/start", json={"host": "0.0.0.0", "port": 0})
    assert resp.status_code == 500, resp.get_json()
    body = resp.get_json()
    assert body["success"] is False
    assert body["error"]["code"] == "NODE_SERVICE_START_ERROR"
    assert "Refusing to bind" in body["error"]["message"]

    assert dist._node_service is None
    assert dist._node_service_loop is None
    assert dist._node_service_thread is None

    # 失败后仍可再次尝试启动（不应报 ALREADY_RUNNING）
    resp2 = client.post("/api/distributed/node-service/start", json={"host": "0.0.0.0", "port": 0})
    assert resp2.status_code == 500
    assert resp2.get_json()["error"]["code"] == "NODE_SERVICE_START_ERROR"


def test_start_default_host_is_loopback(
    reset_distributed_globals: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _RecordingNodeService.instances = []
    client = _client(monkeypatch, _RecordingNodeService)
    try:
        resp = client.post("/api/distributed/node-service/start", json={"port": 0})
        assert resp.status_code == 200, resp.get_json()
        assert resp.get_json()["data"]["host"] == "127.0.0.1"
        assert _RecordingNodeService.instances[0].host == "127.0.0.1"
        # 等待线程进入 run_forever 后再停
        for _ in range(100):
            if _RecordingNodeService.instances[0].stopped:
                break
            loop = __import__("src.web.api.distributed", fromlist=["x"])._node_service_loop
            if loop is not None and loop.is_running():
                break
            time.sleep(0.01)
    finally:
        client.post("/api/distributed/node-service/stop")
