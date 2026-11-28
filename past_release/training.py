"""Fixed-budget LoRA training on explicitly supplied synthetic examples."""

import contextlib
import json
import math
from pathlib import Path

import torch

from .inputs import move_inputs
from .modeling import ACTION_IDS


def batch_indices(step, dataset_size, world_size, rank, global_batch):
    if dataset_size < 1 or global_batch < 1 or global_batch % world_size:
        raise ValueError("Dataset must be nonempty and global_batch divisible by world_size")
    accumulation = global_batch // world_size
    start = step * global_batch + rank * accumulation
    return [(start + offset) % dataset_size for offset in range(accumulation)]


def objective_loss(logits, item):
    first = logits[:, -1, :].float()
    if item["objective"] == "first_token":
        target = torch.tensor([item["target_token"]], device=first.device)
    elif item["objective"] == "action":
        first = first[:, list(ACTION_IDS)]
        target = torch.tensor([item["target_action"]], device=first.device)
    else:
        raise ValueError(f'Unknown objective: {item["objective"]}')
    return torch.nn.functional.cross_entropy(first, target)


def train_steps(model, dataset, accelerator, args, output, base_repository):
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=args.weight_decay)
    model, optimizer = accelerator.prepare(model, optimizer)
    model.train()
    history = []
    for step in range(args.steps):
        indices = batch_indices(step, len(dataset), accelerator.num_processes,
                                accelerator.process_index, args.global_batch)
        optimizer.zero_grad(set_to_none=True)
        local_loss = 0.0
        for micro, index in enumerate(indices):
            sync = accelerator.no_sync(model) if micro < len(indices) - 1 else contextlib.nullcontext()
            with sync:
                item = dataset[index]
                inputs = move_inputs(item["inputs"], accelerator.device)
                result = model(**inputs, use_cache=False)
                loss = objective_loss(result.logits, item)
                # DDP averages across ranks. Average local accumulation here,
                # rather than dividing by the global batch a second time.
                accelerator.backward(loss / len(indices))
                local_loss += float(loss.detach())
        norm = accelerator.clip_grad_norm_(parameters, args.grad_clip)
        mean_loss = accelerator.reduce(
            torch.tensor(local_loss / len(indices), device=accelerator.device), reduction="mean"
        ).item()
        if not math.isfinite(mean_loss) or not math.isfinite(float(norm)):
            raise FloatingPointError(f"Nonfinite loss or gradient at step {step + 1}")
        optimizer.step()
        record = {"step": step + 1, "loss": mean_loss, "grad_norm": float(norm),
                  "global_batch": args.global_batch}
        history.append(record)
        if accelerator.is_main_process:
            print(json.dumps(record), flush=True)
            with (output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        if args.save_every and (step + 1) % args.save_every == 0:
            save_adapter(model, accelerator, output / f"step_{step + 1:06d}", base_repository)
    save_adapter(model, accelerator, output / "adapter", base_repository)
    return history


def save_adapter(model, accelerator, destination, base_repository):
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        destination = Path(destination)
        accelerator.unwrap_model(model).save_pretrained(str(destination), safe_serialization=True)
        path = destination / "adapter_config.json"
        config = json.loads(path.read_text())
        config["base_model_name_or_path"] = base_repository
        path.write_text(json.dumps(config, indent=2) + "\n")
    accelerator.wait_for_everyone()
