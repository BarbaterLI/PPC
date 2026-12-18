"""Web 配置接口回归：数组项不再展开为下标键，未知键写入被拒绝。"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config.manager_core import ConfigManager


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import src.config.manager_core as manager_mod
    from src.web.app import create_app

    mgr = ConfigManager(tmp_path)
    monkeypatch.setattr(manager_mod, "get_default_manager", lambda: mgr)
    app = create_app("testing")
    app.config["TESTING"] = True
    return app.test_client(), mgr


class TestConfigArrayFlattening:
    def test_array_fields_are_single_readonly_items(self, client) -> None:
        http, mgr = client
        resp = http.get("/api/config")
        assert resp.status_code == 200
        items = resp.get_json()["data"]

        keys = [item["key"] for item in items]
        assert not any("[" in k for k in keys), "不应出现 tts.punctuations[0] 之类的下标键"

        punct = next(item for item in items if item["key"] == "tts.punctuations")
        assert punct["type"] == "array"
        assert punct["editable"] is False
        assert "。" in punct["value"]

        nodes = next((item for item in items if item["key"] == "distributed.nodes"), None)
        if nodes is not None:
            assert nodes["editable"] is False

    def test_put_index_key_is_rejected_and_does_not_pollute(self, client) -> None:
        http, mgr = client
        before = list(mgr.get("tts.punctuations"))
        resp = http.put("/api/config", json={"key": "tts.punctuations[0]", "value": "XXX"})
        assert resp.status_code == 400
        assert resp.get_json()["success"] is False
        assert mgr.get("tts.punctuations") == before
        assert "punctuations[0]" not in mgr._config_dict["tts"]

    def test_put_unknown_key_is_rejected(self, client) -> None:
        http, _ = client
        resp = http.put("/api/config", json={"key": "tts.backend", "value": "auto"})
        assert resp.status_code == 400
        assert resp.get_json()["success"] is False

    def test_put_whole_array_updates_real_list(self, client) -> None:
        http, mgr = client
        resp = http.put("/api/config", json={"key": "tts.punctuations", "value": ["。", "！"]})
        assert resp.status_code == 200
        assert mgr.get("tts.punctuations") == ["。", "！"]
