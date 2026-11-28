#!/usr/bin/env python3
"""Run the packaged 3B / 7B checkpoint on a local frame manifest or video."""

import argparse
import json
import tempfile
from pathlib import Path

from past_release.inputs import load_clip
from past_release.modeling import READINESS_PROMPT, bundle_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["3b", "7b"], default="3b")
    parser.add_argument("--base", type=Path, help="Override the local base-weight directory")
    parser.add_argument("--adapter", type=Path, help="Override with a separately trained adapter")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="JSON object, JSON list or JSONL frame manifest")
    source.add_argument("--video", type=Path, help="Local video decoded with FFmpeg")
    parser.add_argument("--prompt", help="QA prompt for --video, or override manifest prompts")
    parser.add_argument("--mode", choices=["qa", "readiness"], default="qa")
    parser.add_argument("--stream", action="store_true", help="Readiness: stop at the first answering prefix")
    parser.add_argument("--threshold", type=float, help="Required in readiness mode with a new adapter")
    parser.add_argument("--sample-fps", type=float, default=1.0, help="Raw-video sampling frequency")
    parser.add_argument("--query-time", type=float, help="Latest observable video time in seconds")
    parser.add_argument("--processor-fps", type=float, default=2.0, help="Temporal encoding fps; original runs used 2")
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-merge", action="store_true", help="QA: keep LoRA separate instead of merging")
    parser.add_argument("--output", type=Path, help="Write JSONL instead of stdout")
    parser.add_argument("--validate-only", action="store_true", help="Decode/check inputs without loading model weights")
    args = parser.parse_args()
    if args.max_frames < 2 or args.max_frames > 32 or args.max_frames % 2:
        parser.error("--max-frames must be even and between 2 and 32")
    if args.max_new_tokens < 1 or args.stream and args.mode != "readiness":
        parser.error("Positive max-new-tokens required; --stream is only for readiness")
    if args.mode == "readiness" and args.adapter and args.threshold is None:
        parser.error("Supply --threshold for a separately trained adapter; the bundled threshold is checkpoint-specific")
    with tempfile.TemporaryDirectory(prefix="past_video_") as scratch:
        if args.video:
            from past_release.video import extract_observed_frames
            row = extract_observed_frames(args.video, scratch, args.sample_fps, args.query_time)
            prompt = args.prompt or (READINESS_PROMPT if args.mode == "readiness" else None)
            if not prompt:
                parser.error("--prompt is required for video QA")
            rows = [dict(row, id=args.video.stem, prompt=prompt, fps=args.processor_fps)]
            data_root = Path(scratch)
        else:
            text = args.input.read_text()
            try:
                obj = json.loads(text)
                rows = obj if isinstance(obj, list) else [obj]
            except json.JSONDecodeError:
                rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            data_root = args.input.resolve().parent
            if not rows:
                parser.error("Input manifest is empty")
        for row in rows:
            if args.prompt is not None:
                row["prompt"] = args.prompt
            if args.mode == "readiness":
                row.setdefault("prompt", READINESS_PROMPT)
            if not row.get("prompt"):
                parser.error("Each input needs a prompt")
            if args.query_time is not None:
                row["query_time"] = args.query_time
        results = []
        if args.validate_only:
            for row in rows:
                clip = load_clip(row, data_root, args.max_frames)
                results.append({"id": row.get("id"), "valid": True, "n_frames_used": clip.n_real,
                                "frame_times": clip.timestamps, "shape": list(clip.frames.shape)})
        else:
            base, adapter, metadata = bundle_paths(args.model, args.base, args.adapter)
            import torch
            from past_release.inference import answer_qa, answer_readiness
            from past_release.modeling import load_inference_model, load_processor
            if args.device.startswith("cuda") and not torch.cuda.is_available():
                parser.error("CUDA is unavailable; select --device cpu explicitly or use --validate-only")
            processor = load_processor(base)
            merge = args.mode == "qa" and not args.no_merge
            model = load_inference_model(base, adapter, args.device, merge=merge)
            for row in rows:
                if args.mode == "qa":
                    result = answer_qa(model, processor, row, data_root, args.device,
                                       args.max_frames, args.max_new_tokens)
                else:
                    threshold = metadata["readiness_threshold"] if args.threshold is None else args.threshold
                    result = answer_readiness(model, processor, row, data_root, args.device,
                                             threshold, args.max_frames, args.stream)
                results.append({"id": row.get("id"), "model": args.model, "mode": args.mode,
                                "adapter_merged": merge, **result})
        content = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in results)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(content)
        else:
            print(content, end="")


if __name__ == "__main__":
    main()
