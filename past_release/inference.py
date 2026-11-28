"""Free-generation QA and the fixed red/blue/wait interface."""

import math

import numpy as np
import torch

from .inputs import encode, load_clip, move_inputs, observed_frames
from .modeling import ACTION_IDS, READINESS_PROMPT


def readiness_score(action_logits):
    """Match the original timing scorer, including its float32 final rounding."""
    logits = np.asarray(action_logits, dtype=np.float64)
    if logits.shape != (3,) or not np.isfinite(logits).all():
        return None
    factual, wait = logits[:2], logits[2]
    maximum = factual.max()
    logsum = maximum + np.log(np.exp(factual - maximum).sum())
    with np.errstate(over="ignore"):
        return float(np.float32(1.0 / (1.0 + np.exp(-(logsum - wait)))))


@torch.inference_mode()
def answer_qa(model, processor, row, root, device, max_frames=32, max_new_tokens=8):
    clip = load_clip(row, root, max_frames)
    inputs, visual_tokens = encode(processor, row["prompt"], clip, float(row.get("fps", 2.0)))
    inputs = move_inputs(inputs, device)
    generated = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        temperature=None, top_p=None, top_k=None,
        pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
    )
    new_tokens = generated[0, inputs["input_ids"].shape[1]:]
    return {"response": processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
            "frame_indices": clip.indices, "frame_times": clip.timestamps,
            "query_time": clip.query_time, "n_frames_used": clip.n_real,
            "n_visual_tokens": visual_tokens}


@torch.inference_mode()
def answer_readiness(model, processor, row, root, device, threshold,
                     max_frames=32, stream=False):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Readiness threshold must lie in [0, 1]")
    if row.get("prompt", READINESS_PROMPT) != READINESS_PROMPT:
        raise ValueError("Readiness mode uses the fixed red/blue/wait prompt; use qa for other questions")
    observed, query_time = observed_frames(row, root)
    positions = range(1, len(observed) + 1) if stream else [len(observed)]
    trace = []
    for count in positions:
        prefix = dict(row, prompt=READINESS_PROMPT,
                      frames=[str(path.resolve()) for path, _ in observed[:count]],
                      frame_times=[time for _, time in observed[:count]],
                      query_time=observed[count - 1][1] if stream else query_time)
        # Independent forward passes are intentional: the vision tower attends
        # across the supplied video prefix, so prefix-to-prefix caching changes it.
        clip = load_clip(prefix, root, max_frames)
        inputs, visual_tokens = encode(processor, READINESS_PROMPT, clip, float(row.get("fps", 2.0)))
        output = model(**move_inputs(inputs, device), use_cache=False)
        logits = output.logits[0, -1, list(ACTION_IDS)].float().cpu().numpy()
        score = readiness_score(logits)
        triggered = score is not None and score >= threshold
        predicted = ("A", "B")[int(np.argmax(logits[:2]))] if triggered else "W"
        trace.append({"time": clip.query_time, "score": score, "code": predicted,
                      "action_logits": [float(x) if np.isfinite(x) else None for x in logits],
                      "n_frames_used": clip.n_real, "n_visual_tokens": visual_tokens,
                      "frame_times": clip.timestamps})
        if triggered:
            break
    last = trace[-1]
    return {"response": {"A": "red", "B": "blue", "W": "wait"}[last["code"]],
            "code": last["code"], "score": last["score"], "threshold": threshold,
            "first_answer_time": last["time"] if last["code"] != "W" else None,
            "stream": stream, "trace": trace}
