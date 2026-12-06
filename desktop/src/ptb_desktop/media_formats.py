"""Shared supported audio/video extensions for silent conversion and file discovery."""
from __future__ import annotations

from pathlib import Path

AUDIO_EXTENSIONS = (
    '.wav', '.mp3', '.flac', '.ogg', '.opus', '.aac', '.m4a', '.wma',
    '.aiff', '.aif', '.caf', '.au', '.amr', '.ac3', '.mka', '.weba',
    '.wv', '.ape', '.alac',
)

VIDEO_EXTENSIONS = (
    '.mp4', '.mov', '.mkv', '.avi', '.webm', '.wmv', '.m4v', '.flv',
    '.ts', '.mts', '.m2ts', '.3gp', '.mpg', '.mpeg', '.ogv',
)

ALL_MEDIA_EXTENSIONS = AUDIO_EXTENSIONS + VIDEO_EXTENSIONS


def is_wav_file(name: str) -> bool:
    return isinstance(name, str) and name.lower().endswith('.wav')


def is_media_file(name: str) -> bool:
    return isinstance(name, str) and name.lower().endswith(ALL_MEDIA_EXTENSIONS)


def is_video_file(name: str) -> bool:
    return isinstance(name, str) and name.lower().endswith(VIDEO_EXTENSIONS)


def media_stem(name: str) -> str:
    lower = name.lower()
    for ext in ALL_MEDIA_EXTENSIONS:
        if lower.endswith(ext):
            return name[:-len(ext)]
    return Path(name).stem
