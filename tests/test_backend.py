"""Unit tests for the FastAPI backend (src/API/claudeMain.py)."""
import os
from types import SimpleNamespace

import pytest


def chroma_results(*songs):
    """Build a Chroma query() result from (artist, title, lyrics, distance) tuples."""
    return {
        "metadatas": [[{"artist": a, "title": t, "lyrics": l} for a, t, l, _ in songs]],
        "distances": [[d for *_, d in songs]],
    }


def claude_response(text, stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text)] if text is not None else [],
    )


# --- add_user_friendly_score ----------------------------------------------------

class TestUserFriendlyScore:
    def test_unrelated_song_scores_zero(self, backend):
        assert backend.add_user_friendly_score(backend.COSINE_BOTTOM_THRESHOLD) == 0

    def test_very_similar_song_scores_100(self, backend):
        assert backend.add_user_friendly_score(backend.COSINE_TOP_THRESHOLD) == 100

    def test_values_outside_range_are_clamped(self, backend):
        assert backend.add_user_friendly_score(-0.5) == 0
        assert backend.add_user_friendly_score(0.99) == 100

    def test_middle_value_is_scaled(self, backend):
        # 0.5 is ~73% of the way from 0.10 to 0.65
        assert backend.add_user_friendly_score(0.5) == 72

    def test_higher_similarity_never_scores_lower(self, backend):
        cosines = [i / 100 for i in range(-20, 101)]
        scores = [backend.add_user_friendly_score(c) for c in cosines]
        assert scores == sorted(scores)


# --- /query_lyrics ----------------------------------------------------------------

class TestQueryLyrics:
    def test_returns_one_result_per_song(self, api, fake_collection):
        fake_collection.query.return_value = chroma_results(
            ("Adele", "Hello", "hello from the other side", 0.9),
            ("Drake", "Hotline Bling", "you used to call me", 1.2),
        )
        response = api.get("/query_lyrics", params={"query": "calling an ex"})

        assert response.status_code == 200
        body = response.json()
        assert body["query"] == "calling an ex"
        assert [r["title"] for r in body["results"]] == ["Hello", "Hotline Bling"]
        assert body["results"][0]["lyric_sections"] == ["hello from the other side"]
        assert body["results"][0]["youtube_query"].endswith("Adele - Hello")

    def test_distance_is_converted_to_user_score(self, api, backend, fake_collection):
        # squared L2 distance 0.9 -> cosine 1 - 0.9/2 = 0.55
        fake_collection.query.return_value = chroma_results(("A", "Song", "la", 0.9))
        result = api.get("/query_lyrics", params={"query": "x"}).json()["results"][0]
        assert result["similarity_score"] == backend.add_user_friendly_score(0.55)

    def test_duplicate_songs_are_merged_and_keep_best_score(self, api, backend, fake_collection):
        fake_collection.query.return_value = chroma_results(
            ("A", "Song", "verse", 1.2),
            ("A", "Song", "chorus", 0.8),
        )
        results = api.get("/query_lyrics", params={"query": "x"}).json()["results"]

        assert len(results) == 1
        assert results[0]["lyric_sections"] == ["verse", "chorus"]
        assert results[0]["similarity_score"] == backend.add_user_friendly_score(1 - 0.8 / 2)

    def test_defaults_to_50_results(self, api, fake_collection):
        fake_collection.query.return_value = chroma_results(("A", "Song", "la", 1.0))
        api.get("/query_lyrics", params={"query": "x"})
        assert fake_collection.query.call_args.kwargs["n_results"] == 50

    def test_n_results_is_passed_to_chroma(self, api, fake_collection):
        fake_collection.query.return_value = chroma_results(("A", "Song", "la", 1.0))
        api.get("/query_lyrics", params={"query": "x", "n_results": 120})
        assert fake_collection.query.call_args.kwargs["n_results"] == 120

    @pytest.mark.parametrize("n_results", [0, 201])
    def test_n_results_out_of_range_is_rejected(self, api, fake_collection, n_results):
        response = api.get("/query_lyrics", params={"query": "x", "n_results": n_results})
        assert response.status_code == 422
        fake_collection.query.assert_not_called()

    def test_missing_query_is_rejected(self, api):
        assert api.get("/query_lyrics").status_code == 422

    def test_empty_query_is_rejected(self, api):
        assert api.get("/query_lyrics", params={"query": ""}).status_code == 400

    def test_no_matches_returns_404(self, api, fake_collection):
        fake_collection.query.return_value = {"metadatas": [[]], "distances": [[]]}
        assert api.get("/query_lyrics", params={"query": "x"}).status_code == 404


# --- generate_summary / /generate_summary ----------------------------------------------

class TestGenerateSummary:
    def test_returns_claude_text(self, backend, fake_claude):
        fake_claude.beta.messages.create.return_value = claude_response("  A song about love.  ")
        assert backend.generate_summary("Adele", "Hello", ["line 1"]) == "A song about love."

    def test_sends_song_and_lyrics_to_claude(self, backend, fake_claude):
        fake_claude.beta.messages.create.return_value = claude_response("ok")
        backend.generate_summary("Adele", "Hello", ["line 1", "line 2"])

        request = fake_claude.beta.messages.create.call_args.kwargs
        assert request["model"] == backend.CLAUDE_MODEL
        assert request["messages"][0]["content"] == "Song: Hello by Adele. Lyrics:\nline 1\nline 2"

    def test_enables_fallbacks_for_supported_model(self, backend, fake_claude, monkeypatch):
        monkeypatch.setattr(backend, "CLAUDE_MODEL", "claude-opus-5-5")
        fake_claude.beta.messages.create.return_value = claude_response("ok")
        backend.generate_summary("A", "B", ["c"])

        request = fake_claude.beta.messages.create.call_args.kwargs
        assert request["fallbacks"] == "default"
        assert request["betas"] == ["server-side-fallback-2026-07-01"]

    def test_no_fallbacks_for_unsupported_model(self, backend, fake_claude, monkeypatch):
        monkeypatch.setattr(backend, "CLAUDE_MODEL", "claude-haiku-5-5")
        fake_claude.beta.messages.create.return_value = claude_response("ok")
        backend.generate_summary("A", "B", ["c"])

        request = fake_claude.beta.messages.create.call_args.kwargs
        assert "fallbacks" not in request
        assert "betas" not in request

    def test_refusal_returns_unavailable(self, backend, fake_claude):
        fake_claude.beta.messages.create.return_value = claude_response(None, stop_reason="refusal")
        assert backend.generate_summary("A", "B", ["c"]) == "Summary unavailable."

    def test_empty_reply_returns_placeholder(self, backend, fake_claude):
        fake_claude.beta.messages.create.return_value = claude_response("   ")
        assert backend.generate_summary("A", "B", ["c"]) == "No summary available."

    def test_rate_limit_is_handled(self, backend, fake_claude):
        fake_claude.beta.messages.create.side_effect = backend.anthropic.RateLimitError()
        assert "rate limited" in backend.generate_summary("A", "B", ["c"])

    def test_api_error_is_handled(self, backend, fake_claude):
        fake_claude.beta.messages.create.side_effect = backend.anthropic.APIStatusError("bad", 500)
        assert backend.generate_summary("A", "B", ["c"]) == "Summary unavailable."

    def test_connection_error_is_handled(self, backend, fake_claude):
        fake_claude.beta.messages.create.side_effect = backend.anthropic.APIConnectionError()
        assert backend.generate_summary("A", "B", ["c"]) == "Summary unavailable."

    def test_endpoint_returns_summary_json(self, api, fake_claude):
        fake_claude.beta.messages.create.return_value = claude_response("Summary text.")
        response = api.post("/generate_summary", json={"artist": "A", "title": "B", "lyrics": ["c"]})
        assert response.status_code == 200
        assert response.json() == {"summary": "Summary text."}

    def test_endpoint_rejects_missing_fields(self, api):
        assert api.post("/generate_summary", json={"artist": "A"}).status_code == 422


# --- /transcribe_audio --------------------------------------------------------------

class TestTranscribeAudio:
    def test_returns_transcription(self, api, backend, monkeypatch):
        monkeypatch.setattr(backend, "transcribe_audio_blob_to_text", lambda blob: "hello world")
        response = api.post("/transcribe_audio", files={"file": ("a.wav", b"RIFF...", "audio/wav")})
        assert response.status_code == 200
        assert response.json() == {"transcription": "hello world"}

    def test_failure_returns_500(self, api, backend, monkeypatch):
        def boom(blob):
            raise ValueError("bad audio")
        monkeypatch.setattr(backend, "transcribe_audio_blob_to_text", boom)
        response = api.post("/transcribe_audio", files={"file": ("a.wav", b"x", "audio/wav")})
        assert response.status_code == 500


# --- /match_snippet ----------------------------------------------------------------------

class TestMatchSnippet:
    def test_returns_best_match_and_cleans_up(self, api, backend, monkeypatch):
        seen = {}

        def fake_process(path, db_name):
            seen["path"] = path
            seen["db_name"] = db_name
            return {"best_match_id": 1, "filename": "song.mp3", "distance": 3.5}

        monkeypatch.setattr(backend, "process_snippet", fake_process)
        monkeypatch.setenv("AUDIO_DB_PATH", "/data/audio/test.db")
        response = api.post("/match_snippet", files={"file": ("clip.wav", b"audio", "audio/wav")})

        assert response.status_code == 200
        assert response.json() == {"match_filename": "song.mp3", "match_distance": 3.5}
        assert seen["db_name"] == "/data/audio/test.db"
        assert not os.path.exists(seen["path"]), "temp upload should be deleted"

    def test_no_match_returns_404(self, api, backend, monkeypatch):
        monkeypatch.setattr(
            backend, "process_snippet",
            lambda path, db: {"best_match_id": None, "filename": None, "distance": float("inf")},
        )
        response = api.post("/match_snippet", files={"file": ("clip.wav", b"audio", "audio/wav")})
        assert response.status_code == 404

    def test_processing_error_returns_500(self, api, backend, monkeypatch):
        def boom(path, db):
            raise RuntimeError("db missing")
        monkeypatch.setattr(backend, "process_snippet", boom)
        response = api.post("/match_snippet", files={"file": ("clip.wav", b"audio", "audio/wav")})
        assert response.status_code == 500
