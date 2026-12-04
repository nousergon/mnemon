"""Tests for server-side ``source_client`` stamping in ``memory_save``."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from pytest import MonkeyPatch

import mnemon.embedder
import mnemon.server as server


def _make_context(
    name: str | None = "claude-ai",
    version: str | None = "1.0",
    *,
    has_client_params: bool = True,
) -> Any:
    if not has_client_params:
        return SimpleNamespace(session=SimpleNamespace(client_params=None))
    return SimpleNamespace(
        session=SimpleNamespace(
            client_params=SimpleNamespace(
                client_info=SimpleNamespace(name=name, version=version)
            )
        )
    )


def _patch_store(monkeypatch: MonkeyPatch) -> MagicMock:
    fake_store = MagicMock()
    fake_store.save.return_value = 1
    fake_store.get.return_value = SimpleNamespace(hash="hash")
    monkeypatch.setattr(server, "store", fake_store)
    monkeypatch.setattr(mnemon.embedder, "embed_document", MagicMock())
    return fake_store


def test_explicit_source_client_wins(monkeypatch: MonkeyPatch) -> None:
    fake_store = _patch_store(monkeypatch)

    server.memory_save(
        "Title",
        "Content",
        content_type="note",
        source_client="explicit",
        ctx=_make_context(),
    )

    assert fake_store.save.call_args.kwargs["source_client"] == "explicit"


def test_derived_source_client_when_absent(monkeypatch: MonkeyPatch) -> None:
    fake_store = _patch_store(monkeypatch)

    server.memory_save(
        "Title",
        "Content",
        ctx=_make_context(name="claude-ai", version="1.0"),
    )
    server.memory_save(
        "Title",
        "Content",
        ctx=_make_context(name="claude-code", version="2.0"),
    )

    sources = [call.kwargs["source_client"] for call in fake_store.save.call_args_list]
    assert sources[0] == "claude-ai@1.0"
    assert sources[1] == "claude-code@2.0"
    assert sources[0] != sources[1]


def test_source_client_none_without_client_info(monkeypatch: MonkeyPatch) -> None:
    fake_store = _patch_store(monkeypatch)

    server.memory_save("Title", "Content", ctx=_make_context(has_client_params=False))

    assert fake_store.save.call_args.kwargs["source_client"] is None
