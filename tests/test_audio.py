"""Unit tests for the audio helpers (src/API/audio_utils.py and src/API/utils.py)."""
import io
import shutil
import sqlite3

import librosa
import numpy as np
import pytest
import soundfile as sf

import audio_utils
import utils
from conftest import SAMPLE_RATE, tone, wav_bytes


def make_feature_db(path, songs):
    """Create an audio_features.db with MFCC features for {filename: samples}."""
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE features (id INTEGER PRIMARY KEY, filename TEXT, feature BLOB)")
    for filename, samples in songs.items():
        mfcc = librosa.feature.mfcc(y=samples, sr=SAMPLE_RATE, n_mfcc=13)
        buf = io.BytesIO()
        np.save(buf, mfcc)
        conn.execute("INSERT INTO features (filename, feature) VALUES (?, ?)", (filename, buf.getvalue()))
    conn.commit()
    conn.close()


# --- process_snippet ----------------------------------------------------------------

class TestProcessSnippet:
    @pytest.fixture
    def db(self, tmp_path):
        path = tmp_path / "audio_features.db"
        make_feature_db(path, {
            "low_tone.wav": tone(220, 2.0),
            "high_tone.wav": tone(880, 2.0),
        })
        return str(path)

    def write_clip(self, tmp_path, samples):
        path = tmp_path / "clip.wav"
        sf.write(path, samples, SAMPLE_RATE)
        return str(path)

    def test_finds_the_song_the_snippet_came_from(self, tmp_path, db):
        snippet = tone(880, 2.0)[512 * 10 : 512 * 10 + SAMPLE_RATE // 2]  # 0.5s from the middle
        result = audio_utils.process_snippet(self.write_clip(tmp_path, snippet), db)

        assert result["filename"] == "high_tone.wav"
        assert result["best_match_id"] == 2

    def test_snippet_longer_than_every_song_has_no_match(self, tmp_path, db):
        result = audio_utils.process_snippet(self.write_clip(tmp_path, tone(880, 5.0)), db)
        assert result["filename"] is None
        assert result["best_match_id"] is None
        assert result["distance"] == float("inf")

    def test_empty_database_has_no_match(self, tmp_path):
        empty_db = tmp_path / "empty.db"
        make_feature_db(empty_db, {})
        result = audio_utils.process_snippet(self.write_clip(tmp_path, tone(440, 0.5)), str(empty_db))
        assert result["filename"] is None


# --- transcribe_audio_blob_to_text ---------------------------------------------------------

class TestTranscribe:
    def test_returns_recognized_text(self, monkeypatch):
        monkeypatch.setattr(utils.sr.Recognizer, "recognize_google",
                            lambda self, audio, language=None: "hello world")
        assert utils.transcribe_audio_blob_to_text(wav_bytes(tone(440, 0.5))) == "hello world"

    def test_unintelligible_audio_returns_empty_string(self, monkeypatch):
        def cannot_understand(self, audio, language=None):
            raise utils.sr.UnknownValueError()
        monkeypatch.setattr(utils.sr.Recognizer, "recognize_google", cannot_understand)
        assert utils.transcribe_audio_blob_to_text(wav_bytes(tone(440, 0.5))) == ""

    def test_service_error_returns_empty_string(self, monkeypatch):
        def service_down(self, audio, language=None):
            raise utils.sr.RequestError("offline")
        monkeypatch.setattr(utils.sr.Recognizer, "recognize_google", service_down)
        assert utils.transcribe_audio_blob_to_text(wav_bytes(tone(440, 0.5))) == ""


# --- convert_audio_to_wav -------------------------------------------------------------------

class TestConvertAudioToWav:
    def test_missing_input_returns_none(self, tmp_path):
        assert utils.convert_audio_to_wav(str(tmp_path / "nope.mp3"), str(tmp_path / "out.wav")) is None

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
    def test_converts_audio_file(self, tmp_path):
        source = tmp_path / "in.wav"
        sf.write(source, tone(440, 0.5), SAMPLE_RATE)
        out = utils.convert_audio_to_wav(str(source), str(tmp_path / "out.wav"))

        assert out == str(tmp_path / "out.wav")
        samples, sr = sf.read(out)
        assert sr == SAMPLE_RATE and len(samples) > 0
