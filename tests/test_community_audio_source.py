"""A stream's display name alone must never select a local recording."""

import io
from types import SimpleNamespace

from src.services.voice_embeddings import local_audio_path


def test_only_the_open_recording_can_supply_a_path_for_voice_extraction(tmp_path):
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
