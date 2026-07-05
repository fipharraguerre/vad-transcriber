#!/usr/bin/env python3
"""
voicenotes_daemon.py

Always-on microphone daemon: detects speech via VAD, records each
utterance to a wav buffer, transcribes it with faster-whisper (CPU),
and appends the result to a daily plain-text file.

Pipeline:
    mic -> webrtcvad silence/speech detection -> in-memory wav segment
         -> faster-whisper (CPU, int8) -> append to VoiceNotes_YYYY-MM-DD.txt

Dependencies:
    pip install faster-whisper webrtcvad sounddevice numpy --break-system-packages

Usage:
    python3 voicenotes_daemon.py
    python3 voicenotes_daemon.py --model small --min-silence-ms 700 --output-dir ~/VoiceNotes
"""

import argparse
import datetime
import io
import logging
import queue
import sys
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
import webrtcvad
from faster_whisper import WhisperModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("voicenotes")

SAMPLE_RATE = 16000          # required by webrtcvad: 8000/16000/32000/48000
FRAME_MS = 30                # required by webrtcvad: 10/20/30 ms
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)
FRAME_BYTES = FRAME_SAMPLES * 2  # 16-bit PCM


class Segmenter:
    """
    Consumes 30ms int16 frames, applies VAD, and yields complete
    speech segments (as int16 numpy arrays) once trailing silence
    exceeds min_silence_ms.
    """

    def __init__(self, vad_aggressiveness, min_silence_ms, min_speech_ms, padding_ms):
        self.vad = webrtcvad.Vad(vad_aggressiveness)
        self.min_silence_frames = max(1, min_silence_ms // FRAME_MS)
        self.min_speech_frames = max(1, min_speech_ms // FRAME_MS)
        self.padding_frames = max(0, padding_ms // FRAME_MS)

        self._ring = []          # rolling pre-speech padding buffer
        self._speech_frames = []
        self._silence_run = 0
        self._in_speech = False

    def push(self, frame_bytes):
        """Feed one 30ms frame. Returns a numpy int16 array if a segment just closed, else None."""
        is_speech = self.vad.is_speech(frame_bytes, SAMPLE_RATE)

        if not self._in_speech:
            self._ring.append(frame_bytes)
            if len(self._ring) > self.padding_frames:
                self._ring.pop(0)
            if is_speech:
                self._in_speech = True
                self._speech_frames = list(self._ring)
                self._silence_run = 0
            return None

        # currently in speech
        self._speech_frames.append(frame_bytes)
        if is_speech:
            self._silence_run = 0
        else:
            self._silence_run += 1

        if self._silence_run >= self.min_silence_frames:
            segment_frames = self._speech_frames
            self._speech_frames = []
            self._ring = []
            self._in_speech = False
            self._silence_run = 0

            if len(segment_frames) < self.min_speech_frames:
                log.debug("Discarding short blip (%d frames)", len(segment_frames))
                return None

            pcm = b"".join(segment_frames)
            return np.frombuffer(pcm, dtype=np.int16)

        return None


def pcm_to_wav_bytes(pcm_int16, sample_rate=SAMPLE_RATE):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())
    buf.seek(0)
    return buf


def daily_output_path(output_dir):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d")
    return output_dir / f"VoiceNotes_{stamp}.txt"


def append_transcript(output_dir, text):
    if not text.strip():
        return
    path = daily_output_path(output_dir)
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {text.strip()}\n")
    log.info("-> %s: %s", path.name, text.strip())


def main():
    parser = argparse.ArgumentParser(description="VAD-triggered voice notes daemon")
    parser.add_argument("--model", default="small",
                         help="faster-whisper model size (tiny/base/small/medium)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8",
                         help="int8 for CPU speed; float32 if you need max accuracy and have headroom")
    parser.add_argument("--vad-aggressiveness", type=int, default=2, choices=[0, 1, 2, 3],
                         help="webrtcvad aggressiveness: 0=least aggressive filtering, 3=most")
    parser.add_argument("--min-silence-ms", type=int, default=600,
                         help="trailing silence required to close a segment")
    parser.add_argument("--min-speech-ms", type=int, default=250,
                         help="minimum segment length to bother transcribing (filters noise blips)")
    parser.add_argument("--padding-ms", type=int, default=300,
                         help="pre-speech audio to prepend so segment starts aren't clipped")
    parser.add_argument("--output-dir", default="~/VoiceNotes")
    parser.add_argument("--language", default="en")
    parser.add_argument("--mic-device", default=None,
                         help="sounddevice input device index/name; default is system default mic")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading faster-whisper model=%s device=%s compute_type=%s ...",
              args.model, args.device, args.compute_type)
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    log.info("Model loaded.")

    segmenter = Segmenter(
        vad_aggressiveness=args.vad_aggressiveness,
        min_silence_ms=args.min_silence_ms,
        min_speech_ms=args.min_speech_ms,
        padding_ms=args.padding_ms,
    )

    audio_q = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        if status:
            log.warning("sounddevice status: %s", status)
        audio_q.put(bytes(indata))

    log.info("Opening microphone stream (device=%s)...", args.mic_device or "default")
    stream = sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_SAMPLES,
        dtype="int16",
        channels=1,
        device=args.mic_device,
        callback=audio_callback,
    )

    log.info("Listening. min_silence_ms=%d min_speech_ms=%d padding_ms=%d -> writing to %s",
              args.min_silence_ms, args.min_speech_ms, args.padding_ms, output_dir)

    with stream:
        try:
            while True:
                frame = audio_q.get()
                if len(frame) != FRAME_BYTES:
                    continue  # partial frame, skip
                segment = segmenter.push(frame)
                if segment is not None:
                    duration_s = len(segment) / SAMPLE_RATE
                    log.info("Segment closed (%.2fs), transcribing...", duration_s)
                    wav_buf = pcm_to_wav_bytes(segment)
                    segments, _info = model.transcribe(wav_buf, language=args.language, beam_size=5)
                    text = " ".join(seg.text for seg in segments)
                    append_transcript(output_dir, text)
        except KeyboardInterrupt:
            log.info("Stopping (Ctrl-C).")
            sys.exit(0)


if __name__ == "__main__":
    main()
