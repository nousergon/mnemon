"""Tool-only setup and inert legacy recall hooks are the defaults."""

import json
from unittest.mock import patch

import pytest

from mnemon import setup
from mnemon.hooks import context_surfacing


@pytest.mark.parametrize("remote_url", [None, "https://example.test/mcp"])
def test_setup_removes_only_mnemon_hooks(tmp_path, monkeypatch, remote_url):
    monkeypatch.setattr(setup.Path, "home", lambda: tmp_path)
    for name in ("_refuse_if_remote_configured", "_preflight_remote_endpoint",
                 "_ensure_remote_url", "_register_claude_code_mcp_stdio",
                 "_register_claude_code_mcp_remote"):
        monkeypatch.setattr(setup, name, lambda *a: None)
    monkeypatch.setattr(setup, "_ensure_local_token", lambda *a: "test-token")
    monkeypatch.setattr(setup, "_dual_config_info_lines", lambda *a: [])
    remote_file = tmp_path / "remote_url"
    remote_file.write_text("https://example.test/mcp")
    monkeypatch.setattr(setup, "REMOTE_URL_FILE", remote_file)
    path = tmp_path / ".claude/settings.json"
    path.parent.mkdir()
    keep = {"type": "command", "command": "echo unrelated"}
    hooks = setup._hooks_config(remote_url="https://example.test/mcp")
    for entries in hooks.values():
        entries[0]["hooks"].append(keep)
    original = {"hooks": hooks, "permissions": {"deny": ["Bash(rm:*)"]}}
    path.write_text(json.dumps(original))
    result = setup.setup_claude_code(remote_url=remote_url)
    actual = json.loads(path.read_text())
    assert actual["permissions"] == original["permissions"]
    for entries in actual["hooks"].values():
        assert entries[0]["hooks"] == [keep]
    assert "tool-only" in result


@pytest.mark.parametrize("value", [None, "0", "false", "invalid"])
def test_legacy_recall_is_silent_without_explicit_opt_in(monkeypatch, capsys, value):
    monkeypatch.delenv("MNEMON_AUTO_CONTEXT", raising=False)
    if value is not None:
        monkeypatch.setenv("MNEMON_AUTO_CONTEXT", value)
    with patch("mnemon.hooks.framework.read_stdin") as read, \
         patch("mnemon.hooks._client.get_client") as client:
        context_surfacing.main()
    read.assert_not_called()
    client.assert_not_called()
    assert capsys.readouterr().out == ""


def test_explicit_hooks_opt_in():
    hooks = setup._hooks_config()
    command = hooks["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert "MNEMON_AUTO_CONTEXT=1" in command


def test_preserves_warmup_for_unrelated_service():
    hooks = setup._hooks_config(remote_url="https://other.test/mcp")
    command = hooks["UserPromptSubmit"][0]["hooks"][0]
    setup._strip_mnemon_hooks(hooks, remote_urls=("https://mnemon.test/mcp",))
    assert hooks["UserPromptSubmit"][0]["hooks"] == [command]
