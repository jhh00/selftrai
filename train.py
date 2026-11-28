

import argparse
import json
import math
from pathlib import Path

from past_release.modeling import bundle_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["3b", "7b"], default="3b")
    parser.add_argument("--base", type=Path, help="Override local base weights; training always starts a fresh LoRA")
    parser.add_argument("--train-manifest", type=Path, required=True,
                        help="JSONL manifest for your synthetic training data; no dataset is bundled")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=552)
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--order-seed", type=int, default=0)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Validate all rows and target tokens without loading weights")
    args = parser.parse_args()
    if not args.train_manifest.is_file():
        parser.error(f"Training manifest does not exist: {args.train_manifest}")
    if args.steps < 1 or args.global_batch < 1 or args.save_every < 0:
        parser.error("steps/global-batch must be positive; save-every must be nonnegative")
    if args.max_frames < 2 or args.max_frames > 32 or args.max_frames % 2:
        parser.error("max-frames must be even and between 2 and 32")
    if (not all(math.isfinite(v) for v in [args.lr, args.weight_decay, args.grad_clip])
            or args.lr <= 0 or args.weight_decay < 0 or args.grad_clip <= 0
            or min(args.lora_rank, args.lora_alpha) < 1):
        parser.error("Invalid optimizer or LoRA configuration")
    base, _, metadata = bundle_paths(args.model, args.base)
    from past_release.data import SyntheticTrainingDataset
    from past_release.modeling import load_processor
    processor = load_processor(base)
    dataset = SyntheticTrainingDataset(args.train_manifest, processor, args.max_frames, args.order_seed)
    summary = dataset.summary()
    if args.validate_only:
        print(json.dumps({"valid": True, **summary}, ensure_ascii=False, indent=2))
        return
    if args.output is None:
        parser.error("--output is required for training")
    import torch
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from past_release.modeling import attach_new_lora, load_backbone
    from past_release.training import train_steps
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA; --validate-only also works on CPU")
    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=1)
    if args.global_batch % accelerator.num_processes:
        parser.error("global-batch must be divisible by the number of training processes")
    output = args.output.resolve()
    occupied = int(output.exists() and any(output.iterdir()))
    occupied = accelerator.reduce(torch.tensor(occupied, device=accelerator.device), reduction="sum").item()
    if occupied:
        raise FileExistsError(f"Refusing to overwrite a nonempty training output: {output}")
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    set_seed(args.seed)
    model, trainable_count = attach_new_lora(load_backbone(base), args.lora_rank, args.lora_alpha)
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if accelerator.is_main_process:
        configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        configuration.update(training_data="synthetic_only", **summary,
                             world_size=accelerator.num_processes,
                             gradient_accumulation_steps=args.global_batch // accelerator.num_processes,
                             trainable_parameters=trainable_count, initialization="fresh_lora_from_base",
                             base_repository=metadata["base_repository"])
        (output / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")
        (output / "training_order.jsonl").write_text("".join(
            json.dumps({"id": dataset.rows[int(i)]["id"], "source": dataset.rows[int(i)]["source"]}) + "\n"
            for i in dataset.order))
    history = train_steps(model, dataset, accelerator, args, output, metadata["base_repository"])
    if accelerator.is_main_process:
        (output / "complete.json").write_text(json.dumps({"complete": True, "steps": len(history),
            "last_loss": history[-1]["loss"], "training_data": "synthetic_only", **summary}, indent=2) + "\n")
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
