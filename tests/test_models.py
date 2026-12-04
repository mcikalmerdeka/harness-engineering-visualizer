import pytest

from harnessviz import models


def test_model_constants():
    assert models.MODEL_ID == "gpt-6-luna"
    assert models.MODEL_LABEL == "GPT-6 Luna"
    assert models.EFFORT_LEVELS == ("None", "Low", "Medium", "High")
    assert models.DEFAULT_EFFORT == "Low"
    assert models.LLM_MAX_TOKENS == 8192


def test_invalid_effort_raises(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ValueError):
        models.build_language_model("Extreme", 60)


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(models.MissingAPIKeyError):
        models.build_language_model("Low", 60)


def test_build_language_model_uses_responses_api(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    model = models.build_language_model("Low", 60)
    assert model.model_name == "gpt-6-luna"
    assert model.reasoning_effort == "low"
    assert model.use_responses_api is True
    assert model.max_tokens == 8192
    assert model.temperature is None
    assert model.request_timeout == 60.0
