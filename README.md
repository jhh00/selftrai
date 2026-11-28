# PAST — Anonymous Review Code

**Prefix-Aligned Self-Training for Streaming Video Question Answering**

This repository contains the PAST training and inference source code and configuration files. The paper, model weights, and training dataset are not included.

## Setup

Python 3.10, Linux, CUDA 12.6, and an NVIDIA GPU supporting BF16. Video input requires FFmpeg 5+.

Run from this directory:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Base model

Download [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), including weights, tokenizer, processor files, and chat template:

```bash
python - <<'PYTHON'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen2.5-VL-3B-Instruct",
    local_dir="models/3b/base",
)
PYTHON
```

For an existing local model, add `--base /path/to/base` to the commands below.

## Inference

No adapter weights are included in this repository. Pass a compatible adapter directory with `--adapter /path/to/adapter` for inference. For a newly trained readiness adapter, also pass a calibration `--threshold` value.

Video question answering:

```bash
python infer.py --model 3b --mode qa \
  --adapter /path/to/adapter \
  --video /path/to/video.mp4 \
  --prompt 'Describe the visible action.' \
  --query-time 10 --max-new-tokens 64 \
  --output outputs/answer.jsonl
```

For the red/blue/wait task, the threshold stored in the 3B configuration corresponds to the paper checkpoint; calibrate a threshold for any other adapter.

```bash
python infer.py --model 3b --mode readiness --stream \
  --adapter /path/to/adapter --threshold 0.9 \
  --video /path/to/video.mp4 \
  --output outputs/readiness.jsonl
```

- `--query-time`: latest observable time in seconds; omit to use the full video.
- `--sample-fps`: video sampling rate, default `1.0`; at most 32 observed frames are used.
- Readiness uses the fixed prompt in `past_release/modeling.py` and actions `A=red`, `B=blue`, `W=wait`.

Frame input: replace `--video` with `--input /path/to/input.json`. Paths are relative to the manifest; timestamps must strictly increase.

```json
{"id":"example_001","frames":["frames/01.png","frames/02.png"],"frame_times":[0.5,1.0],"query_time":1.0,"fps":2.0,"prompt":"Describe the visible action."}
```

## Training
Provide synthetic images and a JSONL manifest, one example per line:

```json
{"id":"sample_001","source":"synthetic_qa","split":"train","objective":"first_token","frames":["frames/01.png","frames/02.png"],"frame_times":[0.5,1.0],"query_time":1.0,"fps":2.0,"prompt":"What color is visible? A. red; B. blue. Answer with a letter.","target":"A"}
```

- Each row must have `split="train"`, a unique ID, relative image paths within the manifest directory, and a single-token target.
- All training frames must be observed by `query_time`; timestamps must strictly increase.
- Controlled prefixes use `source="synthetic_prefix"`, `objective="action"`, `action_codes=["A","B","W"]`, the exact `READINESS_PROMPT`, and target `A`, `B`, or `W`.

```bash
# Single GPU; set PAST_NUM_GPUS=8 for eight GPUs.
PAST_NUM_GPUS=1 bash train.sh 3b \
  --train-manifest /path/to/train.jsonl
```

Defaults: 552 steps, global batch 32, learning rate `2e-5`, LoRA rank/alpha `16/32`, seed `17`. The GPU count must divide the global batch size.

Output: `outputs/synthetic_3b/adapter/`. Override with `--output /path/to/empty/output`; the destination must be empty. Training initializes a fresh LoRA.
