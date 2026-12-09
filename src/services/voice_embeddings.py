"""Compute a CAM++ voiceprint from diarized, non-overlapping speech on this host."""

import math
import os
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby

import numpy as np

MODEL_PATH = "/opt/speakr/campplus.onnx"


def local_audio_path(audio):
    """Only trust a name that refers to the open audio file itself."""
    path = getattr(audio, "name", None)
    if not isinstance(path, (str, os.PathLike)):
        return None
    try:
        if os.path.isfile(path) and os.path.samefile(path, audio.fileno()):
            return path
    except (AttributeError, OSError, TypeError, ValueError):
        pass
    return None


@lru_cache(maxsize=1)
def extractor():
    import sherpa_onnx

    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=MODEL_PATH, num_threads=2, provider="cpu"
    )
    return sherpa_onnx.SpeakerEmbeddingExtractor(config)


def solo_intervals(segments):
    events = []
    for segment in segments:
        start, end = segment.start_time, segment.end_time
        if (
            segment.speaker
            and start is not None
            and end is not None
            and math.isfinite(start)
            and math.isfinite(end)
            and 0 <= start < end
        ):
            events.extend([(start, segment.speaker, 1), (end, segment.speaker, -1)])

    intervals = defaultdict(list)
    active = Counter()
    previous = 0
    for timestamp, changes in groupby(sorted(events), key=lambda entry: entry[0]):
        if len(active) == 1:
            turns = intervals[next(iter(active))]
            if turns and turns[-1][1] == previous:
                turns[-1] = (turns[-1][0], timestamp)
            else:
                turns.append((previous, timestamp))
        for _, speaker, delta in changes:
            active[speaker] += delta
            if not active[speaker]:
                del active[speaker]
        previous = timestamp
    return intervals


def extract_embeddings(path, segments):
    model = extractor()
    vectors = {}
    for speaker, turns in solo_intervals(segments).items():
        # Bound decoding and inference even for multi-hour recordings.
        remaining = 24.0
        clips = []
        for start, end in sorted(
            turns, key=lambda turn: turn[1] - turn[0], reverse=True
        )[:8]:
            duration = min(end - start, remaining)
            if duration < 0.6:
                break
            pcm = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-ss",
                    str(start),
                    "-i",
                    path,
                    "-t",
                    str(duration),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "f32le",
                    "-",
                ],
                check=True,
                capture_output=True,
                timeout=60,
            ).stdout
            samples = np.frombuffer(pcm, dtype="<f4")
            if samples.size and np.max(np.abs(samples)) > 0.001:
                clips.append(samples)
                remaining -= samples.size / 16000
        if not clips or sum(clip.size for clip in clips) < 2 * 16000:
            continue
        stream = model.create_stream()
        stream.accept_waveform(16000, np.concatenate(clips))
        stream.input_finished()
        if model.is_ready(stream):
            vector = np.asarray(model.compute(stream), dtype=np.float32)
            if np.isfinite(vector).all() and np.linalg.norm(vector) > 0:
                vectors[speaker] = vector.tolist()
    return vectors
