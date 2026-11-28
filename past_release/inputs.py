"""Causal frame selection, image preprocessing and prompt encoding."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


def select_indices(count, max_frames=32, recent=4, policy="recent_plus"):
    """Zero-based indices from an already observed prefix."""
    if count < 1 or max_frames < 2 or max_frames % 2:
        raise ValueError("Need at least one frame and an even frame cap >= 2")
    if recent < 1 or policy not in ("uniform", "recent_plus"):
        raise ValueError("Invalid frame policy")
    if count <= max_frames:
        return list(range(count))
    if policy == "uniform":
        return [round(i * (count - 1) / (max_frames - 1)) for i in range(max_frames)]
    k = min(recent, max_frames)
    tail = list(range(count - k, count))
    budget, history = max_frames - k, count - k
    if budget == 0:
        return tail
    head = ([round(i * (history - 1) / (budget - 1)) for i in range(budget)]
            if budget > 1 else [0])
    return sorted(set(head + tail))


def aligned_size(width, height):
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image size")
    ratio = width / height
    return (max(28, round(math.sqrt(448 * 448 * ratio) / 28) * 28),
            max(28, round(math.sqrt(448 * 448 / ratio) / 28) * 28))


def observed_frames(row, root):
    paths = row.get("frames")
    times = row.get("frame_times")
    if not isinstance(paths, list) or not paths:
        raise ValueError("frames must be a nonempty list")
    if times is None:
        raise ValueError("frame_times must explicitly describe every input frame")
    if len(paths) != len(times):
        raise ValueError("frames and frame_times have different lengths")
    times = [float(t) for t in times]
    if any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("Frame timestamps must be finite and nonnegative")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Frame timestamps must strictly increase")
    query_time = float(row.get("query_time", times[-1]))
    if not math.isfinite(query_time) or query_time < 0:
        raise ValueError("Invalid query_time")
    observed = [(Path(root) / path, t) for path, t in zip(paths, times)
                if t <= query_time + 1e-9]
    if not observed:
        raise ValueError("No frame has been observed at query_time")
    return observed, query_time


@dataclass
class Clip:
    frames: np.ndarray
    indices: list
    timestamps: list
    query_time: float
    n_real: int


def load_clip(row, root, max_frames=32, policy="recent_plus"):
    observed, query_time = observed_frames(row, root)
    indices = select_indices(len(observed), max_frames, policy=policy)
    first_path = observed[indices[0]][0]
    with Image.open(first_path) as first:
        size = aligned_size(*first.size)
    frames = []
    for index in indices:
        with Image.open(observed[index][0]) as frame:
            frames.append(np.asarray(frame.convert("RGB").resize(size, Image.Resampling.BICUBIC)))
    n_real = len(frames)
    if n_real % 2:
        # Padding repeats the last observed frame; it never reads the next frame.
        frames.append(frames[-1])
    return Clip(np.stack(frames), indices, [observed[i][1] for i in indices], query_time, n_real)


def encode(processor, prompt, clip, fps=2.0):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty prompt is required")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Processor fps must be positive and finite")
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[chat], videos=[clip.frames], fps=[fps], return_tensors="pt")
    if inputs["input_ids"][0, -3:].tolist() != [151644, 77091, 198]:
        raise ValueError("Prompt does not end at the first assistant response position")
    grid = inputs["video_grid_thw"][0].tolist()
    want_tokens = (len(clip.frames) // 2) * (clip.frames.shape[1] // 28) * (clip.frames.shape[2] // 28)
    if grid[0] != len(clip.frames) // 2 or grid[0] * grid[1] * grid[2] // 4 != want_tokens:
        raise ValueError("Unexpected visual token grid")
    if "second_per_grid_ts" in inputs and abs(float(inputs["second_per_grid_ts"][0]) - 2 / fps) > 1e-6:
        raise ValueError("Unexpected temporal grid spacing")
    return dict(inputs), want_tokens


def move_inputs(inputs, device):
    import torch
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
