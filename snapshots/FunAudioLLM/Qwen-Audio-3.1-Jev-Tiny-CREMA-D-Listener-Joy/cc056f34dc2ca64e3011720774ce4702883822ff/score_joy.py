# SPDX-License-Identifier: MIT
"""Score the CREMA-D audio-only listener proposition using the original Tiny and its Noul adapter."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from qwen_audio_jev.hf.inference import load_inference_model
from qwen_audio_jev.hf.processing_jev import JevProcessor


BASE = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny"
REVISION = "63057b786f90c0faf5a98ffaa285e05c9bb76a5d"
BASE_MANIFEST_SHA256 = "06272070fb934bd781090aa51eb609f36605557d20a7a0ff9f4a4bd1129ee520"
HEAD_SHA256 = "6f536726d1a06b57f32b38535301b398ea79ca00d42c0e6cfb81b0c888bd0810"
QUESTION = "Would a listener hearing only audio_0 describe the delivery as happy?"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_base(base):
    manifest = base / "HF_EXPORT_COMPLETE.json"
    if sha256(manifest) != BASE_MANIFEST_SHA256:
        raise ValueError(f"Use the complete original {BASE} at revision {REVISION}")
    # Verify the inputs consumed by the SDK model, tokenizer, and audio processor.
    required = {"config.json", "model.safetensors.index.json", "part-00001.safetensors", "mel_filters.npz",
                "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"}
    hashes = {entry["file"]: entry["sha256"] for entry in json.loads(manifest.read_text())["files"]}
    for name in sorted(required):
        if sha256(base / name) != hashes[name]:
            raise ValueError(f"Base file differs from the pinned revision: {name}")


def apply_head(model, path):
    if sha256(path) != HEAD_SHA256:
        raise ValueError("The adapter SHA-256 does not match the published head.")
    weights = load_file(str(path))
    prefix = "jev_decision_head.noul."
    expected = {prefix + "weight": (1, 1024), prefix + "bias": (1,)}
    if set(weights) != set(expected) or any(
        tuple(weights[k].shape) != shape or weights[k].dtype != torch.bfloat16 for k, shape in expected.items()
    ):
        raise ValueError("Expected a BF16 Noul weight [1, 1024] and bias [1].")
    model.jev_decision_head.noul.load_state_dict(
        {k.removeprefix(prefix): v for k, v in weights.items()}, strict=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+", help="One or more local recordings, scored independently")
    parser.add_argument("--base", type=Path, help="Previously downloaded complete original Tiny checkpoint")
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu",
                        help="Use CPU float32 (default) or one NVIDIA GPU with bfloat16 support")
    args = parser.parse_args()
    base = args.base or Path(snapshot_download(BASE, revision=REVISION))
    check_base(base)
    processor = JevProcessor.from_pretrained(base, max_length=2048)
    model = load_inference_model(base, args.device).eval()
    apply_head(model, Path(__file__).with_name("noul-head.safetensors"))
    with torch.inference_mode():
        for path in args.audio:
            request = {"task": "noul", "question_id": "listener_vote", "question": QUESTION,
                       "criteria": [0, 1], "audio": [str(path)], "audio_roles": ["input"]}
            inputs = processor(request).to(args.device)
            probability = model(**inputs).noul_logits[0].float().sigmoid().item()
            print(json.dumps({"audio": str(path), "listener_vote": probability}))


if __name__ == "__main__":
    main()
