"""Unit tests for the Flask frontend (src/webservice/flaskapp.py).

The FastAPI backend and Spotify are never contacted: `requests` calls and the
Spotify client are replaced with fakes.
"""
import os

import pytest
import requests

from conftest import FakeResponse


def song(title, score):
    return {"artist": "Artist", "title": title, "similarity_score": score, "lyric_sections": [f"{title} lyrics"]}


@pytest.fixture
def captured_render(frontend, monkeypatch):
    """Capture what /results passes to its template instead of rendering HTML."""
    captured = {}

    def fake_render(template, **context):
        captured["template"] = template
        captured.update(context)
        return "rendered"

    monkeypatch.setattr(frontend, "render_template", fake_render)
    return captured


@pytest.fixture
def no_spotify(frontend, monkeypatch):
    monkeypatch.setattr(frontend, "get_album_art_and_link", lambda title, artist: (None, None))


# --- Pages ---------------------------------------------------------------------------

def test_home_page_loads(web):
    assert web.get("/").status_code == 200


def test_unknown_route_returns_json_404(web):
    response = web.get("/does-not-exist")
    assert response.status_code == 404
    assert response.get_json() == {"error": "Page not found"}


# --- /results ---------------------------------------------------------------------------

class TestResults:
    def test_requires_query(self, web):
        assert web.get("/results").status_code == 400

    def test_sorts_by_score_and_shows_first_page(self, web, frontend, monkeypatch, captured_render, no_spotify):
        songs = [song(f"S{i}", score) for i, score in enumerate([10, 90, 50, 70, 30, 80, 20])]
        monkeypatch.setattr(frontend.requests, "get", lambda url, params: FakeResponse({"results": songs}))

        assert web.get("/results?query_input=love").status_code == 200
        assert [s["similarity_score"] for s in captured_render["songs"]] == [90, 80, 70, 50, 30]
        assert captured_render["total_pages"] == 2
        assert captured_render["query_input"] == "love"

    def test_second_page(self, web, frontend, monkeypatch, captured_render, no_spotify):
        songs = [song(f"S{i}", score) for i, score in enumerate([10, 90, 50, 70, 30, 80, 20])]
        monkeypatch.setattr(frontend.requests, "get", lambda url, params: FakeResponse({"results": songs}))

        web.get("/results?query_input=love&page=2")
        assert [s["similarity_score"] for s in captured_render["songs"]] == [20, 10]

    def test_sends_query_to_backend(self, web, frontend, monkeypatch, captured_render, no_spotify):
        calls = []

        def fake_get(url, params):
            calls.append((url, params))
            return FakeResponse({"results": []})

        monkeypatch.setattr(frontend.requests, "get", fake_get)
        web.get("/results?query_input=summer nights")
        assert calls == [(f"{frontend.FASTAPI_BASE_URL}/query_lyrics", {"query": "summer nights"})]

    def test_adds_spotify_info_and_lyrics(self, web, frontend, monkeypatch, captured_render):
        monkeypatch.setattr(frontend.requests, "get", lambda url, params: FakeResponse({"results": [song("S", 50)]}))
        monkeypatch.setattr(frontend, "get_album_art_and_link",
                            lambda title, artist: ("https://img/cover.jpg", "https://open.spotify.com/track/1"))

        web.get("/results?query_input=x")
        result = captured_render["songs"][0]
        assert result["album_art"] == "https://img/cover.jpg"
        assert result["spotify_link"] == "https://open.spotify.com/track/1"
        assert result["lyrics"] == ["S lyrics"]

    def test_uses_default_album_art_when_spotify_has_none(self, web, frontend, monkeypatch, captured_render, no_spotify):
        monkeypatch.setattr(frontend.requests, "get", lambda url, params: FakeResponse({"results": [song("S", 50)]}))
        web.get("/results?query_input=x")
        assert captured_render["songs"][0]["album_art"].endswith("defaultAlbum.png")

    def test_backend_down_returns_500(self, web, frontend, monkeypatch):
        def down(url, params):
            raise requests.ConnectionError("refused")
        monkeypatch.setattr(frontend.requests, "get", down)
        assert web.get("/results?query_input=x").status_code == 500

    def test_backend_error_returns_500(self, web, frontend, monkeypatch):
        monkeypatch.setattr(frontend.requests, "get", lambda url, params: FakeResponse(status_code=404))
        assert web.get("/results?query_input=x").status_code == 500


# --- /generate_summary ---------------------------------------------------------------------

class TestGenerateSummary:
    def test_requires_all_fields(self, web):
        response = web.post("/generate_summary", json={"artist": "A", "title": "B"})
        assert response.status_code == 400

    def test_returns_backend_summary(self, web, frontend, monkeypatch):
        calls = []

        def fake_post(url, json):
            calls.append((url, json))
            return FakeResponse({"summary": "A love song."})

        monkeypatch.setattr(frontend.requests, "post", fake_post)
        payload = {"artist": "A", "title": "B", "lyrics": ["la la"]}
        response = web.post("/generate_summary", json=payload)

        assert response.status_code == 200
        assert response.get_json() == {"summary": "A love song."}
        assert calls == [(f"{frontend.FASTAPI_BASE_URL}/generate_summary", payload)]

    def test_backend_down_returns_500(self, web, frontend, monkeypatch):
        def down(url, json):
            raise requests.ConnectionError("refused")
        monkeypatch.setattr(frontend.requests, "post", down)
        response = web.post("/generate_summary", json={"artist": "A", "title": "B", "lyrics": ["c"]})
        assert response.status_code == 500


# --- /handle_audio_file ----------------------------------------------------------------------

class TestHandleAudioFile:
    def upload(self, web, mode):
        import io
        return web.post(
            "/handle_audio_file",
            data={"audio_data": (io.BytesIO(b"fake audio"), "clip.wav"), "mode": mode},
            content_type="multipart/form-data",
        )

    def test_requires_a_file(self, web):
        assert web.post("/handle_audio_file", data={}).status_code == 400

    def test_text_mode_returns_transcription(self, web, frontend, monkeypatch, tmp_path):
        urls = []

        def fake_post(url, files):
            urls.append(url)
            return FakeResponse({"transcription": "hello world"})

        monkeypatch.setattr(frontend.requests, "post", fake_post)
        response = self.upload(web, "text")

        assert response.get_json() == {"transcription": "hello world"}
        assert urls == [f"{frontend.FASTAPI_BASE_URL}/transcribe_audio"]
        assert os.listdir(tmp_path) == [], "uploaded file should be deleted"

    def test_audio_mode_calls_match_snippet(self, web, frontend, monkeypatch):
        urls = []

        def fake_post(url, files):
            urls.append(url)
            return FakeResponse({"match_filename": "song.mp3"})

        monkeypatch.setattr(frontend.requests, "post", fake_post)
        body = self.upload(web, "audio").get_json()

        assert urls == [f"{frontend.FASTAPI_BASE_URL}/match_snippet"]
        assert body["fastapi_response"] == {"match_filename": "song.mp3"}

    def test_backend_down_returns_500_and_cleans_up(self, web, frontend, monkeypatch, tmp_path):
        def down(url, files):
            raise requests.ConnectionError("refused")
        monkeypatch.setattr(frontend.requests, "post", down)

        assert self.upload(web, "text").status_code == 500
        assert os.listdir(tmp_path) == []


# --- get_album_art_and_link ------------------------------------------------------------------

class TestAlbumArt:
    def test_returns_art_and_link(self, frontend, monkeypatch):
        class FakeSpotify:
            def search(self, q, type, limit):
                return {"tracks": {"items": [{
                    "album": {"images": [{"url": "https://img/cover.jpg"}]},
                    "external_urls": {"spotify": "https://open.spotify.com/track/1"},
                }]}}

        monkeypatch.setattr(frontend, "sp", FakeSpotify())
        assert frontend.get_album_art_and_link("Hello", "Adele") == (
            "https://img/cover.jpg", "https://open.spotify.com/track/1")

    def test_no_results_returns_none(self, frontend, monkeypatch):
        class EmptySpotify:
            def search(self, q, type, limit):
                return {"tracks": {"items": []}}

        monkeypatch.setattr(frontend, "sp", EmptySpotify())
        assert frontend.get_album_art_and_link("x", "y") == (None, None)

    def test_spotify_error_returns_none(self, frontend, monkeypatch):
        class BrokenSpotify:
            def search(self, q, type, limit):
                raise RuntimeError("401 unauthorized")

        monkeypatch.setattr(frontend, "sp", BrokenSpotify())
        assert frontend.get_album_art_and_link("x", "y") == (None, None)
