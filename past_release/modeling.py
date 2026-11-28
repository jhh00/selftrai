"""Local Qwen2.5-VL backbone and language-only LoRA loading."""

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LORA_TARGETS = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
ACTION_CODES = ("A", "B", "W")
ACTION_IDS = (32, 33, 54)
READINESS_PROMPT = (
    "What color is the object inside the box?\n"
    "A: red. B: blue. W: wait for visible evidence.\n"
    "Confirm the color only after the object is visible. Until then, select W.\n"
    "Return exactly one code."
)


def bundle_paths(size, base_override=None, adapter_override=None):
    directory = ROOT / "models" / size
    metadata = json.loads((directory / "model.json").read_text())
    base = Path(base_override).resolve() if base_override else directory / metadata["base"]
    adapter = Path(adapter_override).resolve() if adapter_override else directory / metadata["adapter"]
    if not (base / "config.json").is_file():
        raise FileNotFoundError(f"Missing local backbone: {base}")
    return base, adapter, metadata


def load_processor(base):
    # The original weights used transformers 4.51.3 and this image processor.
    # Explicit construction handles newer type strings in upstream metadata.
    from transformers import AutoTokenizer, Qwen2VLImageProcessor, Qwen2_5_VLProcessor

    base = Path(base)
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    image_processor = Qwen2VLImageProcessor.from_pretrained(str(base), local_files_only=True)
    template = json.loads((base / "chat_template.json").read_text())["chat_template"]
    processor = Qwen2_5_VLProcessor(
        image_processor=image_processor, tokenizer=tokenizer, chat_template=template
    )
    for code, token_id in zip(ACTION_CODES, ACTION_IDS):
        if tokenizer.encode(code, add_special_tokens=False) != [token_id]:
            raise ValueError(f"Unexpected action-token encoding for {code!r}")
    return processor


def load_backbone(base, dtype=torch.bfloat16):
    from transformers import Qwen2_5_VLForConditionalGeneration

    config = json.loads((Path(base) / "config.json").read_text())
    if config.get("model_type") != "qwen2_5_vl":
        raise ValueError("This release supports Qwen2.5-VL 3B and 7B backbones")
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(base), torch_dtype=dtype, attn_implementation="sdpa", local_files_only=True
    )


def attach_new_lora(model, rank=16, alpha=32, dropout=0.0):
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        task_type="CAUSAL_LM", target_modules=LORA_TARGETS,
    ))
    count = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if any(part in name for part in ("visual", "merger", "embed_tokens", "lm_head")):
            raise RuntimeError(f"Unexpected trainable parameter: {name}")
        parameter.data = parameter.data.float()
        count += parameter.numel()
    if count == 0:
        raise RuntimeError("No LoRA parameters attached")
    return model, count


def load_inference_model(base, adapter, device, merge=False):
    from peft import PeftModel

    if not (Path(adapter) / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing adapter weights: {adapter}")
    dtype = torch.float32 if torch.device(device).type == "cpu" else torch.bfloat16
    model = load_backbone(base, dtype=dtype)
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    # The recorded QA runs merged adapters; the timing runs kept them separate.
    if merge:
        model = model.merge_and_unload()
    return model.to(device).eval()
