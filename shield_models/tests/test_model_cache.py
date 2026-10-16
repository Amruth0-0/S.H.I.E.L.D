"""Offline model cache: resolvers prefer cached files and fall back to model names."""

from __future__ import annotations

from shield_models import model_cache


def test_resolvers_fall_back_to_names_when_cache_empty(tmp_path):
    assert model_cache.resolve_tokenizer("distilbert-base-uncased", tmp_path) == "distilbert-base-uncased"
    assert model_cache.resolve_whisper("tiny", tmp_path) == "tiny"


def test_resolvers_use_cached_files(tmp_path):
    tok = model_cache.tokenizer_dir("distilbert-base-uncased", tmp_path)
    tok.mkdir(parents=True)
    (tok / "tokenizer_config.json").write_text("{}")
    ckpt = model_cache.whisper_checkpoint("tiny", tmp_path)
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"weights")

    assert model_cache.resolve_tokenizer("distilbert-base-uncased", tmp_path) == str(tok)
    assert model_cache.resolve_whisper("tiny", tmp_path) == str(ckpt)


def test_cache_dir_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv(model_cache.CACHE_DIR_ENV, raising=False)
    assert model_cache.cache_dir() == model_cache.DEFAULT_CACHE_DIR

    monkeypatch.setenv(model_cache.CACHE_DIR_ENV, str(tmp_path / "env"))
    assert model_cache.cache_dir() == tmp_path / "env"
    assert model_cache.cache_dir(tmp_path / "explicit") == tmp_path / "explicit"
    # Relative paths are anchored at the repository root, not the working directory.
    assert model_cache.cache_dir("rel/cache") == model_cache.REPO_ROOT / "rel/cache"


def test_faster_whisper_resolver(tmp_path):
    assert model_cache.resolve_faster_whisper("tiny.en", tmp_path) == "tiny.en"
    local = model_cache.faster_whisper_dir("tiny.en", tmp_path)
    local.mkdir(parents=True)
    # A directory without model.bin (e.g. an interrupted fetch) is not used.
    assert model_cache.resolve_faster_whisper("tiny.en", tmp_path) == "tiny.en"
    (local / "model.bin").write_bytes(b"weights")
    assert model_cache.resolve_faster_whisper("tiny.en", tmp_path) == str(local)


def test_fetch_faster_whisper_pins_revision(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: calls.append((repo, kw)))
    target = model_cache.fetch_faster_whisper("base.en", tmp_path)

    assert target == tmp_path / "faster-whisper" / "base.en"
    [(repo, kwargs)] = calls
    assert repo == "Systran/faster-whisper-base.en"
    assert kwargs["revision"] == model_cache.FASTER_WHISPER_REVISIONS["base.en"]
    assert kwargs["local_dir"] == str(target)
    assert "model.bin" in kwargs["allow_patterns"]
