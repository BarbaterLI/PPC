"""配置批量写入回归测试。

背景：``set(persist=True)`` 每次都用 ruamel 重写整份 config.yml（实测 ~340 ms）；
向导/Web 批量接口逐键保存导致 29 个键约 10 s。本文件锁住优化后契约：
* ``ConfigManager.set_many`` 逐键校验、合并为一次落盘；
* 无效键仅记入 errors，不影响其它合法键；
* CLI 向导与 Web ``/api/config/batch`` 都只触发一次保存。
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.config.manager_core import ConfigManager


@pytest.fixture
def manager(tmp_path: Path):
    mgr = ConfigManager(tmp_path)
    calls = {"save": 0}
    original_save = mgr._persistence.save

    def counting_save() -> bool:
        calls["save"] += 1
        return original_save()

    mgr._persistence.save = counting_save  # type: ignore[method-assign]
    return mgr, calls


def test_set_many_persists_once_and_updates_values(manager):
    mgr, calls = manager
    updates = {
        "tts.voice": "zh-CN-YunxiNeural",
        "tts.rate": "+10%",
        "tts.concurrency": 7,
        "split.preset": "auto",
    }
    applied, errors, save_ok = mgr.set_many(updates)

    assert save_ok is True
    assert errors == {}
    assert applied == list(updates)
    assert calls["save"] == 1
    assert mgr.get("tts.voice") == "zh-CN-YunxiNeural"
    assert mgr.get("tts.concurrency") == 7
    assert mgr.get("split.preset") == "auto"
    assert mgr.config_path.exists()

    # 落盘内容与内存一致
    reloaded = ConfigManager(mgr.config_dir)
    assert reloaded.get("tts.rate") == "+10%"
    assert reloaded.get("tts.concurrency") == 7


def test_set_many_invalid_key_does_not_block_valid(manager):
    mgr, calls = manager
    applied, errors, save_ok = mgr.set_many(
        {"tts.backend": "auto", "tts.voice": "zh-CN-XiaoxiaoNeural", "tts.concurrency": 9}
    )

    assert save_ok is True
    assert calls["save"] == 1
    assert applied == ["tts.voice", "tts.concurrency"]
    assert "tts.backend" in errors
    assert mgr.get("tts.voice") == "zh-CN-XiaoxiaoNeural"
    assert "backend" not in mgr._config_dict["tts"]


def test_set_many_invalid_value_does_not_block_valid(manager):
    mgr, _ = manager
    applied, errors, save_ok = mgr.set_many({"tts.concurrency": "not-an-int", "tts.rate": "+20%"})

    assert save_ok is True
    assert applied == ["tts.rate"]
    assert "tts.concurrency" in errors
    assert mgr.get("tts.rate") == "+20%"


def test_set_many_empty_no_save(manager):
    mgr, calls = manager
    applied, errors, save_ok = mgr.set_many({})
    assert (applied, errors, save_ok) == ([], {}, True)
    assert calls["save"] == 0


def test_apply_config_patch_persists_once(manager):
    mgr, calls = manager
    changed = mgr.apply_config_patch({"tts.rate": "+15%", "split.preset": "auto"})
    assert changed == ["tts.rate", "split.preset"]
    assert calls["save"] == 1


def test_cli_wizard_uses_single_save(manager):
    from src.cli.commands.config import _config_wizard

    mgr, calls = manager
    output = MagicMock()
    output.config_wizard.return_value = {
        "tts.voice": "zh-CN-YunxiNeural",
        "tts.rate": "+30%",
        "tts.concurrency": 5,
    }

    _config_wizard(output, mgr, full=False)

    assert calls["save"] == 1
    output.success_panel.assert_called_once()
    assert mgr.get("tts.rate") == "+30%"


def test_web_batch_uses_single_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import src.config.manager_core as manager_mod
    from src.web.app import create_app

    mgr = ConfigManager(tmp_path)
    calls = {"save": 0}
    original_save = mgr._persistence.save

    def counting_save() -> bool:
        calls["save"] += 1
        return original_save()

    mgr._persistence.save = counting_save  # type: ignore[method-assign]
    monkeypatch.setattr(manager_mod, "get_default_manager", lambda: mgr)
    app = create_app("testing")
    app.config["TESTING"] = True
    http = app.test_client()

    resp = http.put(
        "/api/config/batch",
        json=[
            {"key": "tts.voice", "value": "zh-CN-YunxiNeural"},
            {"key": "tts.rate", "value": "+40%"},
            {"key": "tts.concurrency", "value": 11},
            {"key": "tts.backend", "value": "auto"},
        ],
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True
    assert set(body["data"]["updated_keys"]) == {"tts.voice", "tts.rate", "tts.concurrency"}
    assert any(item["key"] == "tts.backend" for item in body["data"]["failed"])
    assert calls["save"] == 1
    assert mgr.get("tts.concurrency") == 11
