"""Community-1 contributes turns. The worker owns voice extraction and corrections."""

import io
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
import wave

import pytest

from src.app import db
from src.models import Recording, User
from src.services import community_transcribe, local_voice_embeddings

from src.services.community_transcribe import local_audio_path
from src.services.transcription.base import TranscriptionCapability, TranscriptionRequest
from src.services.transcription.connectors.openai_transcribe import OpenAITranscribeConnector
from tests.test_diarization_label_normalization import _ingest, recording  # noqa: F401


def test_only_the_open_recording_can_supply_a_path_for_diarization(tmp_path):
    path = tmp_path / "talk.wav"
    path.write_bytes(b"recording on disk")
    stream = io.BytesIO(b"different recording")
    assert local_audio_path(stream) is None
    stream.name = str(path)
    assert local_audio_path(stream) is None

    other = tmp_path / "other.wav"
    other.write_bytes(b"another recording")
    with path.open("rb") as audio:
        assert local_audio_path(audio) == str(path)
        assert local_audio_path(SimpleNamespace(name=str(other), fileno=audio.fileno)) is None
    assert local_audio_path(audio) is None


def _connector(monkeypatch, **config):
    monkeypatch.setenv("SPEAKR_COMMUNITY_DIARIZATION", "true")
    connector = OpenAITranscribeConnector({"api_key": "test", "model": "gpt-transcribe", **config})
    connector.client = Mock()
    connector.client.audio.transcriptions.create.return_value = SimpleNamespace(text="hello")
    return connector


@pytest.mark.parametrize("config,language,expected", [
    ({}, None, ["zh", "en"]),
    ({}, "fr", ["fr"]),
    ({"language_hints": [" EN ", "de", "en"]}, None, ["en", "de"]),
    ({"language_hints": []}, None, None),
    ({"language_hints": ["de"]}, "ja", ["ja"]),
])
@pytest.mark.parametrize("diarize", [False, True])
def test_language_choice_applies_to_both_paths(monkeypatch, config, language, expected, diarize):
    connector = _connector(monkeypatch, **config)
    request = TranscriptionRequest(io.BytesIO(), "test.wav", language=language, diarize=diarize)
    with patch.object(community_transcribe, "transcribe") as turns:
        connector.transcribe(request)
    speech = connector.client.audio.transcriptions.create
    if diarize:
        speech.assert_not_called()
        params = turns.call_args.args[2]
    else:
        turns.assert_not_called()
        params = speech.call_args.kwargs
    assert "language" not in params
    if expected is None:
        assert "languages" not in params
    else:
        assert params["languages"] == expected


def test_worker_owns_local_voices_and_corrects_the_normalized_turn_once(monkeypatch, recording):
    monkeypatch.setenv("TRANSCRIPTION_CONNECTOR", "openai_transcribe")
    monkeypatch.setenv("TRANSCRIPTION_MODEL", "gpt-transcribe")
    connector = _connector(monkeypatch)
    assert connector.supports_diarization
    assert connector.supports(TranscriptionCapability.SPEAKER_COUNT_CONTROL)
    assert not connector.supports(TranscriptionCapability.SPEAKER_EMBEDDINGS)
    # Real audio decoding, with both the diarizer and the paid calls replaced.
    with wave.open(recording.path, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(2 * 16000 * 20))
    row = db.session.get(Recording, recording.id)
    owner = row.user_id
    db.session.get(User, owner).transcription_corrections = "Alice => Alicia\nAlicia => Ally"
    db.session.commit()
    with patch.object(community_transcribe, "diarize", return_value=[("A", 0, 20)]) as diarize, \
            patch.object(community_transcribe, "normalize_names", return_value=["Alice"]) as normalize, \
            patch.object(local_voice_embeddings, "extract", return_value=None) as extract:
        _ingest(recording, connector)
    diarize.assert_called_once()
    sent = connector.client.audio.transcriptions.create.call_args.kwargs
    assert sent["languages"] == ["zh", "en"] and "user_id" not in sent
    assert normalize.call_args.kwargs["user_id"] == owner
    extract.assert_called_once()
    [(path, segments)] = extract.call_args.args[0]
    assert path == recording.path and [s.speaker for s in segments] == ["SPEAKER_00"]
    db.session.expire_all()
    stored = db.session.get(Recording, recording.id)
    assert json.loads(stored.transcription)[0]["sentence"] == "Alicia"
    assert stored.transcript_corrections_applied == 1
    assert stored.speaker_embeddings_space_id is None
