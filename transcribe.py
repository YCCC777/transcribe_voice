"""
transcribe.py — Audio to transcript using Groq Whisper API

Usage:
    python transcribe.py                        # scan current directory
    python transcribe.py --dir ./my_audio       # custom directory
    python transcribe.py --dir ./audio --lang en  # English transcription
    python transcribe.py --file recording.mp3   # single file

Requirements:
    pip install groq python-dotenv
    ffmpeg installed and in PATH (for large files)

Setup:
    Create a .env file with:
        GROQ_API_KEY=your_key_here

    Get a free API key at: https://console.groq.com
"""

import os
import sys
import shutil
import subprocess
import tempfile
import argparse
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

AUDIO_EXT = {".mp3", ".mp4", ".m4a", ".wav", ".webm", ".ogg", ".mpeg"}
MAX_SIZE_MB = 23        # Groq limit is 25MB, 2MB buffer
SEGMENT_SECONDS = 600   # 10 min per segment (~4.7MB at 64kbps, safe)


def get_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY not found.")
        print("Create a .env file with: GROQ_API_KEY=your_key_here")
        print("Get a free key at: https://console.groq.com")
        sys.exit(1)
    return Groq(api_key=api_key)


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


def transcribe_single(client: Groq, audio_path: Path, lang: str) -> str | None:
    """Send a single audio file to Groq Whisper API"""
    try:
        with open(audio_path, "rb") as f:
            result = client.audio.transcriptions.create(
                file=(audio_path.name, f.read()),
                model="whisper-large-v3-turbo",
                language=lang,
                response_format="text"
            )
        return result
    except Exception as e:
        print(f"  API error: {e}")
        return None


def process_file(client: Groq, audio_path: Path, output_dir: Path, lang: str) -> bool:
    """Transcribe one audio file, save .txt to output_dir"""
    size_mb = audio_path.stat().st_size / 1024 / 1024
    print(f"Processing: {audio_path.name} ({size_mb:.0f} MB)")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        texts = []

        if size_mb <= MAX_SIZE_MB:
            text = transcribe_single(client, audio_path, lang)
            if text:
                texts.append(text)
        else:
            print(f"  Large file, extracting audio...")
            compressed = tmp_dir / "audio.mp3"

            if not extract_audio(audio_path, compressed):
                print(f"  Failed to extract audio, skipping")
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
                text = transcribe_single(client, seg, lang)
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
        description="Transcribe audio files using Groq Whisper API"
    )
    parser.add_argument("--dir", type=Path, default=Path("."),
                        help="Directory to scan for audio files (default: current dir)")
    parser.add_argument("--file", type=Path, default=None,
                        help="Transcribe a single file")
    parser.add_argument("--lang", default="zh",
                        help="Language code (default: zh). Examples: en, ja, ko")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output directory for .txt files (default: same as input)")
    args = parser.parse_args()

    client = get_client()

    if args.file:
        audio_path = args.file.resolve()
        if not audio_path.exists():
            print(f"File not found: {audio_path}")
            sys.exit(1)
        out_dir = args.out or audio_path.parent
        out_dir.mkdir(exist_ok=True)
        process_file(client, audio_path, out_dir, args.lang)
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
        ok = process_file(client, audio_path, out_dir, args.lang)
        if ok:
            shutil.move(str(audio_path), str(done_dir / audio_path.name))
            success += 1

    print(f"\nDone: {success}/{len(audio_files)} files transcribed")
    print(f"Transcripts saved to: {out_dir}")


if __name__ == "__main__":
    main()
