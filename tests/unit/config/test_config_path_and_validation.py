"""``-C/--config`` 配置文件路径语义 + 配置写入键校验回归测试。

对应 2026-12-18 审计 P0：
1. ``ConfigManager`` 旧实现把传入路径当配置目录，CLI 的 ``-C config.yml``
   全部失败（``FileExistsError``）。
2. ``ConfigAccessor.set`` 接受 schema 中不存在的键（``tts.backend``、
   ``tts.punctuations[0]`` 等），静默无效且污染 config.yml。
3. CLI 向导原先写入 ``tts.backend`` / ``tts.proxy`` 两个不存在的键。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.config.manager_core import ConfigManager
from src.core.exceptions import CLIError


def _write_config(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


class TestConfigFileOption:
    def test_config_file_reads_exact_file_and_writes_back(self, tmp_path: Path) -> None:
        cfg_file = _write_config(tmp_path / "custom.yml", "tts:\n  voice: test-voice\n")
        mgr = ConfigManager(config_file=cfg_file)

        assert mgr.config_dir == tmp_path
        assert mgr.config_path == cfg_file
        assert mgr.get("tts.voice") == "test-voice"
        # 不应在父目录另建 config.yml
        assert not (tmp_path / "config.yml").exists()

        assert mgr.set("tts.concurrency", 7, persist=True) is True
        reloaded = ConfigManager(config_file=cfg_file)
        assert reloaded.get("tts.concurrency") == 7
        assert reloaded.get("tts.voice") == "test-voice"

    def test_positional_yml_path_is_treated_as_file(self, tmp_path: Path) -> None:
        cfg_file = _write_config(tmp_path / "custom.yml", "tts:\n  voice: test-voice\n")
        mgr = ConfigManager(cfg_file)
        assert mgr.config_path == cfg_file
        assert mgr.get("tts.voice") == "test-voice"

    def test_positional_missing_yml_path_is_file_not_dir(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "not-created.yml"
        mgr = ConfigManager(cfg_file)
        assert mgr.config_path == cfg_file
        assert not cfg_file.is_dir()

    def test_directory_argument_still_uses_default_filename(self, tmp_path: Path) -> None:
        mgr = ConfigManager(tmp_path)
        assert mgr.config_path == tmp_path / "config.yml"
        assert mgr.config_dir == tmp_path

    def test_doctor_accepts_existing_config_file(self, tmp_path: Path) -> None:
        from src.cli.commands import doctor as doc

        cfg_file = _write_config(tmp_path / "custom.yml", "tts:\n  voice: test-voice\n")
        rep = doc.run_doctor(cfg_file, use_network=False)
        checks = [c for c in rep.checks if c.name == "配置文件"]
        assert checks and checks[0].status == "ok", checks[0].detail if checks else ""
        assert "test-voice" in checks[0].detail

    def test_distributed_status_uses_config_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``ppc dist status -C <file>`` 不再把文件当目录而崩溃。"""
        from src.cli.commands import distributed as dist_mod

        cfg_file = _write_config(
            tmp_path / "dist.yml",
            "distributed:\n  node_max_concurrency: 7\n",
        )
        captured: dict[str, object] = {}

        class _FakeExecutor:
            def __init__(self, config) -> None:
                captured["config"] = config

            async def initialize(self) -> None:
                return None

            async def get_cluster_status(self) -> dict:
                return {"nodes": [], "tasks": {}, "stats": {}}

            async def shutdown(self) -> None:
                return None

        monkeypatch.setattr(dist_mod, "DistributedTTSExecutor", _FakeExecutor)
        monkeypatch.setattr(dist_mod, "run_cli_async", lambda coro, **kw: asyncio.run(coro))

        output = dist_mod.get_output()
        output.set_mode(json_output=True)
        try:
            dist_mod.distributed_status(cfg_file, None, human=False)
        finally:
            output.set_mode(json_output=False)

        assert captured["config"].distributed.node_max_concurrency == 7


class TestConfigWriteValidation:
    def _mgr(self, tmp_path: Path) -> ConfigManager:
        cfg_file = _write_config(tmp_path / "config.yml", "tts:\n  voice: test-voice\n")
        return ConfigManager(config_file=cfg_file)

    @pytest.mark.parametrize(
        "bad_key",
        ["tts.backend", "tts.proxy", "tts.punctuations[0]", "tts.does_not_exist", "nope.x"],
    )
    def test_unknown_key_rejected_without_polluting_dict(self, tmp_path: Path, bad_key: str) -> None:
        mgr = self._mgr(tmp_path)
        before = mgr.config_path.read_text(encoding="utf-8")

        with pytest.raises(ValueError, match="配置键"):
            mgr.set(bad_key, "auto", persist=True)

        tts_dict = mgr._config_dict["tts"]
        assert "backend" not in tts_dict
        assert "proxy" not in tts_dict
        assert "punctuations[0]" not in tts_dict
        assert mgr.config_path.read_text(encoding="utf-8") == before

    def test_valid_nested_and_list_keys_accepted(self, tmp_path: Path) -> None:
        mgr = self._mgr(tmp_path)
        assert mgr.set("tts.anti_risk_control.backend", "builtin", persist=False) is True
        assert mgr.get("tts.anti_risk_control.backend") == "builtin"

        assert mgr.set("tts.punctuations", ["。", "！"], persist=False) is True
        assert mgr.get("tts.punctuations") == ["。", "！"]

        assert mgr.set("output.default_format", "wav", persist=False) is True
        assert mgr.get("output.default_format") == "wav"

    def test_cli_config_set_reports_unknown_key(self, tmp_path: Path) -> None:
        from src.cli.commands.config import _config_set

        mgr = self._mgr(tmp_path)
        with pytest.raises(CLIError, match="未知配置键"):
            _config_set(MagicMock(), mgr, "tts.backend", "auto", temp=False)


class TestWizardKeys:
    def test_output_network_writes_schema_valid_keys(self, tmp_path: Path, monkeypatch) -> None:
        from rich.console import Console

        from src.cli import wizard as wizard_mod
        from src.cli.wizard import WizardMixin

        answers = iter(["mp3", "builtin", "50", "http://127.0.0.1:7890"])

        class _Dummy(WizardMixin):
            console = Console()

        monkeypatch.setattr(wizard_mod.Prompt, "ask", staticmethod(lambda *a, **k: next(answers)))
        cfg: dict[str, object] = {}
        _Dummy()._wizard_output_network(cfg)

        assert cfg == {
            "output.default_format": "mp3",
            "tts.anti_risk_control.backend": "builtin",
            "tts.rate_limit": 50,
            "tts.anti_risk_control.proxy": "http://127.0.0.1:7890",
        }

        mgr = ConfigManager(tmp_path)
        for key, value in cfg.items():
            assert mgr.set(key, value, persist=False) is True, key
