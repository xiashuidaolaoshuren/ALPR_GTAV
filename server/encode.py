"""Video encoding helpers for the ALPR server."""

import subprocess


def ffmpeg_available() -> bool:
    """Return whether FFmpeg can be executed within a bounded time."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
