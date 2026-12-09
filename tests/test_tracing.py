"""Tracing: what reaches an exporter, and what is said when it cannot."""

from __future__ import annotations

import pytest

from faultfinder import tracing


def test_an_otlp_endpoint_without_the_extra_is_reported_not_ignored(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import builtins  # noqa: PLC0415

    real_import = builtins.__import__

    def no_otlp(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("opentelemetry.exporter.otlp"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    monkeypatch.setattr(builtins, "__import__", no_otlp)
    assert tracing._otlp_processor() is None
    assert "otlp extra is not installed" in caplog.text
