"""Explicit, train-only synthetic manifests; no automatic dataset discovery."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .inputs import encode, load_clip, observed_frames
from .modeling import ACTION_CODES, READINESS_PROMPT

ALLOWED_SOURCES = {"synthetic_qa": "first_token", "synthetic_prefix": "action"}


def read_training_rows(manifest):
    manifest = Path(manifest).resolve()
    root = manifest.parent
    rows, ids = [], set()
    for line_number, line in enumerate(manifest.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Each row must be an object")
            if row.get("split") != "train":
                raise ValueError("Only split=train is accepted")
            source = row.get("source")
            if source not in ALLOWED_SOURCES:
                raise ValueError(f"Source {source!r} is not an allowed synthetic source")
            if row.get("objective") != ALLOWED_SOURCES[source]:
                raise ValueError("Objective does not match the declared synthetic source")
            uid = row.get("id")
            if not isinstance(uid, str) or not uid or uid in ids:
                raise ValueError("Each row needs a unique, nonempty id")
            if not isinstance(row.get("target"), str) or not row["target"]:
                raise ValueError("Each training row needs a target token")
            if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError("Each training row needs a prompt")
            if not math.isfinite(float(row.get("fps", 0))) or float(row.get("fps", 0)) <= 0:
                raise ValueError("fps must be positive and finite")
            observed, _ = observed_frames(row, root)
            if len(observed) != len(row["frames"]):
                raise ValueError("Training manifests must contain observed prefixes only")
            for name in row["frames"]:
                if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError("Training frame paths must be relative paths within the data directory")
                path = (root / name).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f"Training frame is missing or outside the data directory: {name}")
            if row["objective"] == "action":
                if row.get("action_codes") != list(ACTION_CODES) or row["target"] not in ACTION_CODES:
                    raise ValueError("Controlled prefixes must use the A/B/W interface")
                if row["prompt"] != READINESS_PROMPT:
                    raise ValueError("Controlled prefixes must use the fixed readiness prompt")
            ids.add(uid)
            rows.append(row)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{manifest.name}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError("Training manifest is empty")
    return rows


class SyntheticTrainingDataset:
    def __init__(self, manifest, processor, max_frames=32, order_seed=0):
        self.manifest = Path(manifest).resolve()
        self.rows = read_training_rows(self.manifest)
        self.processor = processor
        self.max_frames = max_frames
        self.order = np.random.default_rng(order_seed).permutation(len(self.rows))
        self.targets = []
        for row in self.rows:
            tokens = processor.tokenizer.encode(row["target"], add_special_tokens=False)
            if len(tokens) != 1:
                raise ValueError(f'{row["id"]}: target must be exactly one token, got {tokens}')
            self.targets.append(tokens[0])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, position):
        index = int(self.order[position])
        row = self.rows[index]
        clip = load_clip(row, self.manifest.parent, self.max_frames)
        inputs, tokens = encode(self.processor, row["prompt"], clip, float(row["fps"]))
        return {"inputs": inputs, "target_token": self.targets[index],
                "target_action": ACTION_CODES.index(row["target"]) if row["objective"] == "action" else None,
                "objective": row["objective"], "id": row["id"], "source": row["source"],
                "n_visual_tokens": tokens}

    def summary(self):
        return {"rows": len(self), "sources": dict(Counter(r["source"] for r in self.rows)),
                "objectives": dict(Counter(r["objective"] for r in self.rows)),
                "manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest()}
