"""Optional local video decoding with explicit timestamps."""

import math
import re
import shutil
import subprocess
import sys
from pathlib import Path


def ffmpeg_binary():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    candidate = Path(sys.executable).parent / "ffmpeg"
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("Video input requires FFmpeg on PATH or beside the Python executable")


def extract_observed_frames(video, directory, sample_fps=1.0, query_time=None):
    """Sample decoded frames without advancing beyond the query timestamp.

    Frames are staged on disk so a long video does not occupy unbounded RAM.
    The caller owns the temporary directory and removes it after inference.
    """
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("sample_fps must be positive and finite")
    if query_time is not None and (not math.isfinite(query_time) or query_time < 0):
        raise ValueError("query_time must be finite and nonnegative")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("Video frame staging directory must be empty")
    # select preserves source frames and timestamps. The fps filter is avoided:
    # it may choose a neighbouring frame while assigning a new timestamp.
    selection = f"isnan(prev_selected_t)+gte(t-prev_selected_t,{1 / sample_fps:.12g}-0.000000001)"
    if query_time is not None:
        selection = f"lte(t,{query_time:.12g})*({selection})"
    command = [ffmpeg_binary(), "-hide_banner", "-nostdin", "-loglevel", "info", "-threads", "2"]
    if query_time is not None:
        # Decode only a bounded observation window; select enforces the exact
        # timestamp boundary even when the decoder reads an extra packet.
        command += ["-t", f"{query_time + 1:.12g}"]
    command += ["-i", str(Path(video).resolve()), "-map", "0:v:0", "-an",
                "-vf", f"setpts=PTS-STARTPTS,select='{selection}',showinfo",
                "-fps_mode", "passthrough", "-threads", "2", "-start_number", "0",
                str(directory / "frame_%06d.png")]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"FFmpeg failed: {result.stderr[-2000:]}")
    times = [float(value) for value in re.findall(r"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([\d.eE+\-]+)", result.stderr)]
    paths = [str(path.resolve()) for path in sorted(directory.glob("frame_*.png"))]
    if len(paths) != len(times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Decoded frame/timestamp alignment failed")
    if query_time is not None and any(t > query_time + 1e-9 for t in times):
        raise ValueError("Decoder produced a future frame")
    if not paths:
        raise ValueError("No observed frames were decoded")
    return {"frames": paths, "frame_times": times,
            "query_time": times[-1] if query_time is None else query_time}
