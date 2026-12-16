"""Community-1 timestamps on the Mac and OpenAI ASR for each speaker turn."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import io
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

from src.services.job_control import JobCanceled
from src.services.pinyin_names import normalize_names
from src.services.transcription.base import TranscriptionResponse, TranscriptionSegment

logger = logging.getLogger(__name__)
RATE = 16000
MAX_TURN = 600  # A mono PCM16 WAV of 600 seconds stays under the API's 25 MB limit.
PORT = 18991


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


def diarize(wav, request):
    token = Path("/run/secrets/speakr-community-token").read_text().strip()
    headers = {"Authorization": "Bearer " + token, "Content-Type": "audio/wav",
               "Content-Length": str(wav.stat().st_size)}
    for value, name in ((request.min_speakers, "X-Min-Speakers"), (request.max_speakers, "X-Max-Speakers")):
        if value:
            headers[name] = str(value)
    conn = HTTPConnection("host.docker.internal", PORT, timeout=1900)
    try:
        with wav.open("rb") as data:
            conn.request("POST", "/diarize", body=data, headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Community-1 returned HTTP {response.status}")
        return json.load(response)["segments"]
    finally:
        conn.close()


def prepare_turns(raw, duration):
    turns = []
    labels = {}
    for speaker, start, end in sorted(raw, key=lambda s: s[1]):
        if not all(math.isfinite(t) for t in (start, end)):
            raise ValueError("Invalid Community-1 timestamp")
        start, end = max(0.0, start), min(duration, end)
        if end <= start:
            continue
        label = labels.setdefault(speaker, f"SPEAKER_{len(labels):02d}")
        # Divide long monologues evenly so the final request still has context.
        count = math.ceil((end - start) / MAX_TURN)
        for i in range(count):
            turns.append(TranscriptionSegment(
                speaker=label, text="", start_time=start + (end-start)*i/count,
                end_time=start + (end-start)*(i+1)/count,
            ))
    return sorted(turns, key=lambda turn: turn.start_time)


def transcribe(connector, request, params):
    def check_cancel():
        if request.should_cancel and request.should_cancel():
            raise JobCanceled()

    check_cancel()
    with tempfile.TemporaryDirectory(prefix="speakr-asr-") as temp:
        source = local_audio_path(request.audio_file)
        if source is None:
            source = Path(temp) / "source"
            request.audio_file.seek(0)
            with source.open("wb") as dest:
                shutil.copyfileobj(request.audio_file, dest)
        wav = Path(temp) / "audio.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source),
                        "-vn", "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(wav)], check=True)
        with wave.open(str(wav)) as audio:
            duration = audio.getnframes() / RATE
        turns = prepare_turns(diarize(wav, request), duration)
        if not turns:
            raise ValueError("Community-1 detected no speech in this recording")
        check_cancel()
        options = {k: v for k, v in params.items() if k != "file"}

        def recognize(turn):
            with wave.open(str(wav)) as src:
                start = max(0, int((turn.start_time - .12) * RATE))
                end = min(src.getnframes(), math.ceil((turn.end_time + .12) * RATE))
                src.setpos(start)
                pcm = src.readframes(end-start)
            clip = io.BytesIO()
            with wave.open(clip, "wb") as dest:
                dest.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                dest.writeframes(pcm)
            clip.seek(0)
            result = connector.client.audio.transcriptions.create(file=("turn.wav", clip, "audio/wav"), **options)
            turn.text = result.text.strip()

        # Keep only two requests in flight. Cancellation stops new requests and
        # the caller persists one complete response after all turns succeed.
        logger.info("Community-1 detected %d turns for %.1fs of audio", len(turns), duration)
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = deque()
            queue = iter(turns)
            for turn in queue:
                pending.append(pool.submit(recognize, turn))
                if len(pending) == 2:
                    break
            done = 0
            while pending:
                pending.popleft().result()
                check_cancel()
                done += 1
                if request.report_progress:
                    request.report_progress(done, len(turns))
                turn = next(queue, None)
                if turn is not None:
                    pending.append(pool.submit(recognize, turn))
        segments = [s for s in turns if s.text]
        if not segments:
            raise ValueError("OpenAI returned no text for the detected speech")
        texts = normalize_names([s.text for s in segments], check_cancel,
                                keywords=options.get("keywords", ()), user_id=request.user_id)
        for segment, text in zip(segments, texts):
            segment.text = text
        check_cancel()
        speakers = sorted({s.speaker for s in segments})
        return TranscriptionResponse(
            text="\n".join(f"[{s.speaker}]: {s.text}" for s in segments),
            segments=segments, speakers=speakers, duration=duration,
            provider=connector.PROVIDER_NAME, model=params["model"],
        )
