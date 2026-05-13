# transcribe_voice

A lightweight CLI tool to transcribe audio files to text using [Groq Whisper API](https://console.groq.com).

Handles large files automatically — extracts audio with ffmpeg, splits into segments if needed, and merges everything into a single transcript.

## Features

- **Free to use** — Groq Whisper API has a generous free tier
- **OpenAI fallback** — automatically switches to OpenAI Whisper when Groq hits rate limits
- **Auto language detection** — no need to specify language; force it with `--lang` if needed
- **Large file support** — files over 23MB are auto-compressed and split into segments
- **Multi-format** — mp3, mp4, m4a, wav, webm, ogg, mpeg
- **Batch or single file** — scan a whole directory or transcribe one file

## Requirements

- Python 3.10+
- [ffmpeg](https://ffmpeg.org/download.html) (only needed for large files > 23MB)
- A free Groq API key from [console.groq.com](https://console.groq.com)

## Setup

```bash
git clone https://github.com/YCCC777/transcribe_voice.git
cd transcribe_voice

pip install -r requirements.txt

cp .env.example .env
# Edit .env — GROQ_API_KEY is required, OPENAI_API_KEY is optional (fallback)
```

## Usage

```bash
# Transcribe all audio files in current directory (Chinese)
python transcribe.py

# Specify a directory
python transcribe.py --dir ./my_recordings

# Single file
python transcribe.py --file lecture.mp4

# English transcription
python transcribe.py --dir ./audio --lang en

# Custom output directory
python transcribe.py --dir ./audio --out ./transcripts

# Japanese
python transcribe.py --file interview.m4a --lang ja
```

## How it works

```
Audio file
    ↓
Small (< 23MB) ──────────────────→ Groq Whisper API → .txt
Large (≥ 23MB) → ffmpeg compress
                    ↓
              Still too large → split into 10-min segments
                    ↓
              Each segment → Groq Whisper API
                    ↓
              Merge all segments → .txt
```

Transcribed files are moved to a `transcribed/` subfolder automatically.

## Language codes

Common codes: `zh` (Chinese), `en` (English), `ja` (Japanese), `ko` (Korean), `fr` (French), `de` (German), `es` (Spanish)

Full list: [Whisper supported languages](https://platform.openai.com/docs/guides/speech-to-text/supported-languages)

## License

GPL-3.0 — You may use and modify this freely, but derivative works must also be open source under the same license.
