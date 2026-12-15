"""Tests for Ollama runtime option wiring (num_ctx / num_gpu)."""

from __future__ import annotations

from openjarvis.engine.ollama import _ollama_request_options


def test_with_explicit_runtime_kwargs() -> None:
    opts = _ollama_request_options(
        temperature=0.5,
        max_tokens=512,
        kwargs={"num_ctx": 64000, "num_gpu": 12},
    )
    assert opts["num_ctx"] == 64000
    assert opts["num_gpu"] == 12


def test_default_num_ctx_when_omitted(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("JARVIS_NUM_CTX", "24576")
    opts = _ollama_request_options(
        temperature=0.7,
        max_tokens=1024,
        kwargs={},
    )
    assert opts["num_ctx"] == 24576
    assert "num_gpu" not in opts


def test_configured_num_ctx_precedence(monkeypatch) -> None:  # noqa: ANN001
    from openjarvis.core.config import JarvisConfig, validate_config_key
    from openjarvis.core.registry import EngineRegistry
    from openjarvis.engine._discovery import _make_engine
    from openjarvis.engine.ollama import OllamaEngine, _default_num_ctx

    assert validate_config_key("engine.ollama.num_ctx") is int

    monkeypatch.delenv("JARVIS_NUM_CTX", raising=False)
    assert _default_num_ctx(4096) == 4096

    # Env override takes precedence over configured num_ctx.
    monkeypatch.setenv("JARVIS_NUM_CTX", "8192")
    assert _default_num_ctx(4096) == 8192

    # Invalid env value falls back to configured num_ctx.
    monkeypatch.setenv("JARVIS_NUM_CTX", "bad")
    assert _default_num_ctx(4096) == 4096

    # Explicit per-call kwarg overrides both env and configured num_ctx.
    opts = _ollama_request_options(
        temperature=0.7,
        max_tokens=512,
        kwargs={"num_ctx": 2048},
        default_num_ctx=4096,
    )
    assert opts["num_ctx"] == 2048

    if not EngineRegistry.contains("ollama"):
        EngineRegistry.register_value("ollama", OllamaEngine)
    cfg = JarvisConfig()
    cfg.engine.ollama.num_ctx = 4096
    eng = _make_engine("ollama", cfg)
    try:
        assert getattr(eng, "_num_ctx", None) == 4096
    finally:
        eng.close()
