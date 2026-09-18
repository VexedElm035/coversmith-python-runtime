#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from yt_dlp import YoutubeDL
from mutagen import File as MutagenFile
from mutagen.mp4 import MP4

AUDIO_EXTENSIONS = {
    "mp3",
    "wav",
    "flac",
    "m4a",
    "aac",
    "ogg",
    "aiff",
    "aif",
    "wma",
    "alac",
    "webm",
    "mp4",
}

INVALID_FILENAME_CHARS = re.compile(r'[\\/:*?"<>|]+')
RUNTIME_VERSION = "0.1.0"
PROTOCOL_VERSION = 1


def emit(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}, ensure_ascii=True), flush=True)


def find_cached_audio(output_dir: Path, video_id: str) -> Path | None:
    for path in sorted(output_dir.glob(f"{video_id}.*")):
        if path.suffix.lower().lstrip(".") in AUDIO_EXTENSIONS:
            return path
    return None


def sanitize_filename_component(value: str, fallback: str) -> str:
    cleaned = INVALID_FILENAME_CHARS.sub("_", value).strip().strip(".")
    return cleaned or fallback


def build_target_filename(artist: str | None, title: str | None) -> str:
    safe_artist = sanitize_filename_component(artist or "Unknown Artist", "Unknown Artist")
    safe_title = sanitize_filename_component(title or "Unknown Title", "Unknown Title")
    return f"{safe_artist} - {safe_title}.m4a"


def unique_destination_path(target_path: Path) -> Path:
    if not target_path.exists():
        return target_path

    stem = target_path.stem
    suffix = target_path.suffix
    idx = 2
    while True:
        candidate = target_path.with_name(f"{stem} ({idx}){suffix}")
        if not candidate.exists():
            return candidate
        idx += 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download YouTube audio into a target folder")
    parser.add_argument("--runtime-info", action="store_true", help="Print runtime metadata and exit")
    parser.add_argument("--url", help="YouTube URL")
    parser.add_argument("--output-dir", help="Target output directory")
    parser.add_argument("--video-id", required=False, help="Parsed YouTube video id for cache lookup")
    return parser.parse_args()


def pick_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def metadata_from_info(info: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    title = pick_text(info.get("track")) or pick_text(info.get("title"))
    artist = (
        pick_text(info.get("artist"))
        or pick_text(info.get("uploader"))
        or pick_text(info.get("channel"))
        or pick_text(info.get("creator"))
    )
    album = pick_text(info.get("album")) or pick_text(info.get("playlist_title"))
    return title, artist, album


def apply_metadata(file_path: Path, title: str | None, artist: str | None, album: str | None) -> None:
    if not any([title, artist, album]):
        return

    ext = file_path.suffix.lower().lstrip(".")

    if ext in {"m4a", "mp4"}:
        audio = MP4(file_path)
        if title:
            audio["\xa9nam"] = [title]
        if artist:
            audio["\xa9ART"] = [artist]
        if album:
            audio["\xa9alb"] = [album]
        audio.save()
        return

    audio = MutagenFile(file_path, easy=True)
    if audio is None:
        return

    if audio.tags is None:
        try:
            audio.add_tags()
        except Exception:
            return

    if title:
        audio.tags["title"] = [title]
    if artist:
        audio.tags["artist"] = [artist]
    if album:
        audio.tags["album"] = [album]

    audio.save()


def main() -> int:
    args = parse_args()
    if args.runtime_info:
        emit("runtime-info", tool="yt-downloader", toolVersion=RUNTIME_VERSION,
             protocolVersion=PROTOCOL_VERSION, features=["youtube-audio", "embedded-ffmpeg", "metadata"])
        return 0
    if not args.url or not args.output_dir:
        raise SystemExit("--url and --output-dir are required")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio[acodec^=mp4a]/bestaudio",
        "noplaylist": True,
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with YoutubeDL(ydl_opts) as ydl:
            video_id_hint = pick_text(args.video_id)
            if video_id_hint:
                cached = find_cached_audio(output_dir, str(video_id_hint))
                if cached is not None:
                    info = ydl.extract_info(args.url, download=False)
                    title, artist, album = metadata_from_info(info or {})
                    preferred_target_path = output_dir / build_target_filename(artist, title)

                    apply_metadata(cached, title, artist, album)
                    final_path = preferred_target_path
                    if cached.resolve() != preferred_target_path.resolve():
                        destination = unique_destination_path(preferred_target_path)
                        cached.rename(destination)
                        final_path = destination
                    emit("completed", audioPath=str(final_path.resolve()), title=title, artist=artist, album=album)
                    return 0

            downloaded_info = ydl.extract_info(args.url, download=True)
            if not isinstance(downloaded_info, dict):
                print("Download completed but metadata payload is invalid", file=sys.stderr)
                return 1
            video_id = downloaded_info.get("id") or video_id_hint
            title, artist, album = metadata_from_info(downloaded_info)
            preferred_target_path = output_dir / build_target_filename(artist, title)
            downloaded_path = Path(ydl.prepare_filename(downloaded_info))

            if not downloaded_path.exists() and video_id:
                fallback = find_cached_audio(output_dir, str(video_id))
                if fallback is not None:
                    downloaded_path = fallback

            if not downloaded_path.exists():
                print("Download completed but output file could not be located", file=sys.stderr)
                return 1

            try:
                apply_metadata(downloaded_path, title, artist, album)
            except Exception as metadata_error:
                print(f"warning: could not write metadata: {metadata_error}", file=sys.stderr)

            final_path = preferred_target_path
            if downloaded_path.resolve() != preferred_target_path.resolve():
                destination = unique_destination_path(preferred_target_path)
                downloaded_path.rename(destination)
                final_path = destination

            emit("completed", audioPath=str(final_path.resolve()), title=title, artist=artist, album=album)
            return 0
    except Exception as exc:
        print(f"yt_downloader failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
