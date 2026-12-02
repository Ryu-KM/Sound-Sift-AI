"""Shared pytest setup.

Run from the repository root:
    pip install -r tests/requirements.txt
    pytest tests

The backend (src/API/claudeMain.py) loads an embedding model, opens the Chroma DB
and creates a Claude client as soon as it is imported. Unit tests shouldn't need a
model download, a database, an API key or the network, so those three libraries
are replaced with small fakes before the module is imported.
"""
import io
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "API"))
sys.path.insert(0, str(ROOT / "src" / "webservice"))


# --- Fakes for the backend's heavy dependencies ------------------------------

def _fake_anthropic():
    mod = types.ModuleType("anthropic")

    class APIConnectionError(Exception):
        pass

    class APIStatusError(Exception):
        def __init__(self, message="error", status_code=500):
            super().__init__(message)
            self.message = message
            self.status_code = status_code

    class RateLimitError(APIStatusError):  # same hierarchy as the real SDK
        def __init__(self, message="rate limited"):
            super().__init__(message, status_code=429)

    mod.APIConnectionError = APIConnectionError
    mod.APIStatusError = APIStatusError
    mod.RateLimitError = RateLimitError
    mod.Anthropic = MagicMock(name="Anthropic")
    return mod


def _fake_sentence_transformers():
    mod = types.ModuleType("sentence_transformers")

    class SentenceTransformer:
        def __init__(self, *args, **kwargs):
            self.tokenizer = types.SimpleNamespace(eos_token=None, padding_side="left")
            self.max_seq_length = 256

        def encode(self, texts, **kwargs):
            return np.full((len(texts), 384), 0.05)

    mod.SentenceTransformer = SentenceTransformer
    return mod


def _fake_chromadb():
    mod = types.ModuleType("chromadb")
    mod.PersistentClient = MagicMock(name="PersistentClient")
    return mod


@pytest.fixture(scope="session")
def backend(tmp_path_factory):
    """The src/API/claudeMain.py module, imported with fakes in place."""
    mp = pytest.MonkeyPatch()
    mp.setenv("CHROMA_PATH", str(tmp_path_factory.mktemp("chroma")))
    mp.setitem(sys.modules, "anthropic", _fake_anthropic())
    mp.setitem(sys.modules, "sentence_transformers", _fake_sentence_transformers())
    mp.setitem(sys.modules, "chromadb", _fake_chromadb())
    import claudeMain
    yield claudeMain
    mp.undo()


@pytest.fixture
def api(backend):
    """FastAPI test client for the backend."""
    from fastapi.testclient import TestClient
    return TestClient(backend.app)


@pytest.fixture
def fake_claude(backend, monkeypatch):
    """A fresh mock Claude client for each test."""
    client = MagicMock(name="claude")
    monkeypatch.setattr(backend, "claude", client)
    return client


@pytest.fixture
def fake_collection(backend, monkeypatch):
    """A fresh mock Chroma collection for each test."""
    collection = MagicMock(name="collection")
    monkeypatch.setattr(backend, "collection", collection)
    return collection


# --- Frontend ------------------------------------------------------------------

@pytest.fixture(scope="session")
def frontend(tmp_path_factory):
    """The src/webservice/flaskapp.py module."""
    mp = pytest.MonkeyPatch()
    # Spotipy needs credentials at import time; it doesn't contact Spotify until a search.
    mp.setenv("SPOTIPY_CLIENT_ID", "test-id")
    mp.setenv("SPOTIPY_CLIENT_SECRET", "test-secret")
    # flaskapp creates ./uploads on import; keep that out of the repo.
    mp.chdir(tmp_path_factory.mktemp("web"))
    import flaskapp
    mp.undo()
    return flaskapp


@pytest.fixture
def web(frontend, monkeypatch, tmp_path):
    """Flask test client, saving uploads into a per-test temp folder."""
    monkeypatch.setattr(frontend, "UPLOAD_FOLDER", str(tmp_path))
    frontend.app.config["TESTING"] = True
    return frontend.app.test_client()


class FakeResponse:
    """Stand-in for a `requests` response from the FastAPI backend."""

    def __init__(self, json_data=None, status_code=200):
        self._json = json_data or {}
        self.status_code = status_code

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


# --- Audio helpers ----------------------------------------------------------------

SAMPLE_RATE = 22050


def tone(freq_hz, seconds, sr=SAMPLE_RATE):
    """A pure sine tone as float32 samples."""
    t = np.arange(int(sr * seconds)) / sr
    return (0.5 * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)


def wav_bytes(samples, sr=SAMPLE_RATE):
    """Encode samples as 16-bit PCM WAV bytes."""
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
