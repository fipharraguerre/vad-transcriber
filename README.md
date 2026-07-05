# vad-transcriber

Always-on microphone daemon that detects speech via VAD, transcribes each utterance on CPU, and appends it to a daily plain-text file.

```
mic -> silence detection (webrtcvad) -> record segment -> faster-whisper (CPU) -> append to VoiceNotes_YYYY-MM-DD.txt
```

## Dependencies

- Python 3.9+
- System package: `portaudio19-dev` (required by `sounddevice`)
- Python packages: `faster-whisper`, `webrtcvad`, `sounddevice`, `numpy`

```bash
sudo apt install portaudio19-dev
pip install faster-whisper webrtcvad sounddevice numpy --break-system-packages
```

## Running

```bash
python3 voicenotes_daemon.py --model small --vad-aggressiveness 3 --energy-threshold 400
```

Stop with Ctrl-C. Transcripts are written to `~/VoiceNotes/VoiceNotes_YYYY-MM-DD.txt` by default (`--output-dir` to change).

Key flags:

| Flag | Purpose |
|---|---|
| `--model` | faster-whisper model size (`tiny`/`base`/`small`/`medium`) |
| `--vad-aggressiveness` | 0-3, how strictly webrtcvad filters non-speech |
| `--energy-threshold` | RMS gate on top of VAD, for noisy environments |
| `--min-silence-ms` | trailing silence required to close a segment |
| `--min-speech-ms` | minimum segment length worth transcribing |
| `--padding-ms` | pre-speech audio kept so segment starts aren't clipped |
| `--language` | force a language code; default is auto-detect per segment |

## Design criteria

- **CPU-only by default.** No GPU dependency assumed; `faster-whisper` with `int8` compute keeps it usable on a laptop.
- **Segment-then-transcribe, not streaming.** VAD closes a complete utterance before it's sent to Whisper. Simpler and more accurate than partial/streaming decoding, at the cost of per-segment latency (~1-2s after speech ends).
- **Two independent noise-rejection layers.** webrtcvad's classifier and an optional RMS energy gate are separate knobs, since a noisy environment can defeat one without the other.
- **Minimal dependency footprint.** No torch/NeMo requirement; `webrtcvad` and `faster-whisper` (CTranslate2-based) keep startup and runtime overhead low.
- **Plain text output, append-only.** No database, no external service — one file per day, human-readable, easy to grep or feed into another tool later.
