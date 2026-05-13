"""
transcribe.py — Audio to transcript using Groq Whisper API
           with automatic OpenAI Whisper fallback

Usage:
    python transcribe.py                          # scan current dir, auto-detect language
    python transcribe.py --dir ./my_audio         # custom directory
    python transcribe.py --lang zh                # force Chinese
    python transcribe.py --file recording.mp3     # single file

Requirements:
    pip install -r requirements.txt
    ffmpeg installed and in PATH (for large files > 23MB)

Setup:
    Create a .env file:
        GROQ_API_KEY=your_groq_key        # required — free at console.groq.com
        OPENAI_API_KEY=your_openai_key    # optional — fallback when Groq fails (rate limit etc.)
"""

import os
import sys
import shutil
import subprocess
import tempfile
import argparse
from pathlib import Path
from groq import Groq
from openai import OpenAI
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

AUDIO_EXT = {".mp3", ".mp4", ".m4a", ".wav", ".webm", ".ogg", ".mpeg"}
MAX_SIZE_MB = 23        # API limit is 25MB, 2MB buffer
SEGMENT_SECONDS = 600   # 10 min per segment (~4.7MB at 64kbps, safe)
PROMPT = "This is a lecture or course recording. Please transcribe accurately."


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY not found.")
        print("Create a .env file with: GROQ_API_KEY=your_key_here")
        print("Get a free key at: https://console.groq.com")
        sys.exit(1)
    return Groq(api_key=api_key)


def get_openai_client() -> OpenAI | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def extract_audio(input_path: Path, output_path: Path) -> bool:
    """Extract and compress audio using ffmpeg (mono mp3, 64kbps, 16kHz)"""
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-vn",
        "-acodec", "mp3",
        "-ar", "16000",
        "-ac", "1",
        "-ab", "64k",
        str(output_path)
    ]
    result = subprocess.run(cmd, capture_output=True)
    return result.returncode == 0


def split_audio(input_path: Path, output_dir: Path) -> list:
    """Split audio into fixed-length segments using ffmpeg"""
    pattern = str(output_dir / "seg_%03d.mp3")
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-f", "segment",
        "-segment_time", str(SEGMENT_SECONDS),
        "-acodec", "mp3",
        "-ar", "16000",
        "-ac", "1",
        "-ab", "64k",
        pattern
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        return []
    return sorted(output_dir.glob("seg_*.mp3"))


def transcribe_single(
    groq_client: Groq,
    openai_client: OpenAI | None,
    audio_path: Path,
    lang: str,
) -> str | None:
    """Transcribe via Groq, fall back to OpenAI on any error."""
    lang_arg = {"language": lang} if lang and lang != "auto" else {}

    # Primary: Groq
    try:
        with open(audio_path, "rb") as f:
            result = groq_client.audio.transcriptions.create(
                file=(audio_path.name, f.read()),
                model="whisper-large-v3-turbo",
                prompt=PROMPT,
                response_format="text",
                **lang_arg,
            )
        return result
    except Exception as e:
        print(f"  Groq failed ({type(e).__name__}), trying OpenAI fallback...")

    # Fallback: OpenAI
    if openai_client is None:
        print("  No OPENAI_API_KEY set — cannot fallback")
        return None
    try:
        with open(audio_path, "rb") as f:
            result = openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=(audio_path.name, f.read()),
                prompt=PROMPT,
                **lang_arg,
            )
        print("  OpenAI fallback succeeded")
        return result.text
    except Exception as e:
        print(f"  OpenAI also failed: {e}")
        return None


def process_file(
    groq_client: Groq,
    openai_client: OpenAI | None,
    audio_path: Path,
    output_dir: Path,
    lang: str,
) -> bool:
    """Transcribe one audio file, save .txt to output_dir"""
    size_mb = audio_path.stat().st_size / 1024 / 1024
    print(f"Processing: {audio_path.name} ({size_mb:.0f} MB)")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        texts = []

        if size_mb <= MAX_SIZE_MB:
            text = transcribe_single(groq_client, openai_client, audio_path, lang)
            if text:
                texts.append(text)
        else:
            print("  Large file, extracting audio...")
            compressed = tmp_dir / "audio.mp3"

            if not extract_audio(audio_path, compressed):
                print("  Failed to extract audio, skipping")
                return False

            compressed_mb = compressed.stat().st_size / 1024 / 1024
            print(f"  Compressed to {compressed_mb:.1f} MB")

            if compressed_mb <= MAX_SIZE_MB:
                segments = [compressed]
            else:
                print(f"  Splitting into {SEGMENT_SECONDS // 60}-min segments...")
                segments = split_audio(compressed, tmp_dir)
                print(f"  {len(segments)} segments")

            for i, seg in enumerate(segments, 1):
                print(f"  Transcribing segment {i}/{len(segments)}...")
                text = transcribe_single(groq_client, openai_client, seg, lang)
                if text:
                    texts.append(text)
                else:
                    print(f"  Segment {i} failed, continuing")

        if texts:
            full_text = "\n\n".join(texts)
            txt_path = output_dir / (audio_path.stem + ".txt")
            txt_path.write_text(full_text, encoding="utf-8")
            print(f"  Saved: {txt_path.name}")
            return True
        else:
            print(f"  All segments failed: {audio_path.name}")
            return False


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio files — Groq Whisper with OpenAI fallback"
    )
    parser.add_argument("--dir", type=Path, default=Path("."),
                        help="Directory to scan for audio files (default: current dir)")
    parser.add_argument("--file", type=Path, default=None,
                        help="Transcribe a single file")
    parser.add_argument("--lang", default="auto",
                        help="Language code (default: auto-detect). Examples: zh, en, ja")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output directory for .txt files (default: same as input)")
    args = parser.parse_args()

    groq_client = get_groq_client()
    openai_client = get_openai_client()

    if openai_client:
        print("OpenAI fallback ready")

    if args.file:
        audio_path = args.file.resolve()
        if not audio_path.exists():
            print(f"File not found: {audio_path}")
            sys.exit(1)
        out_dir = args.out or audio_path.parent
        out_dir.mkdir(exist_ok=True)
        process_file(groq_client, openai_client, audio_path, out_dir, args.lang)
        return

    scan_dir = args.dir.resolve()
    audio_files = [f for f in scan_dir.iterdir()
                   if f.is_file() and f.suffix.lower() in AUDIO_EXT]

    if not audio_files:
        print(f"No audio files found in: {scan_dir}")
        return

    out_dir = args.out or scan_dir
    out_dir.mkdir(exist_ok=True)
    done_dir = scan_dir / "transcribed"
    done_dir.mkdir(exist_ok=True)

    print(f"Found {len(audio_files)} audio file(s)\n")
    success = 0

    for audio_path in audio_files:
        ok = process_file(groq_client, openai_client, audio_path, out_dir, args.lang)
        if ok:
            shutil.move(str(audio_path), str(done_dir / audio_path.name))
            success += 1

    print(f"\nDone: {success}/{len(audio_files)} files transcribed")
    print(f"Transcripts saved to: {out_dir}")


if __name__ == "__main__":
    main()
