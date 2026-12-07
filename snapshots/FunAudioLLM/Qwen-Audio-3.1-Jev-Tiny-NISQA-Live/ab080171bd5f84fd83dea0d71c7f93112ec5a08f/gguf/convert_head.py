"""Rebuild the NISQA Live Score GGUF from its verified Tiny head and base."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from qwen_audio_jev.decision_head import read_descriptor, verified_tensors
from qwen_audio_jev.hf import JevForAudioDecision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--head", required=True, type=Path, help="Portable decision-head.json")
    parser.add_argument("--audio-cpp", required=True, type=Path, help="Pinned audio.cpp checkout")
    parser.add_argument("--converter", required=True, type=Path, help="Built audiocpp_gguf executable")
    parser.add_argument("--original-control", action="store_true",
                        help="Verify the same inputs and convert the unmodified Tiny weights")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.base.resolve()
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen_audio_jev" or config.get("variant") != "tiny":
        parser.error("This conversion requires the original Jev Tiny HF checkpoint.")
    target = args.output.absolute()
    if target.exists() or target.is_symlink():
        parser.error("Choose a new output GGUF file.")
    descriptor = read_descriptor(args.head)
    if descriptor["task"] != "score":
        parser.error("The NISQA Live study uses a Score head.")
    tensors = verified_tensors(source, descriptor)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        # audio.cpp embeds the model directory name in GGUF metadata.
        if args.original_control:
            stage = Path(directory) / "Qwen-Audio-3.1-Jev-Tiny"
            stage.mkdir()
            receipt = json.loads((source / "HF_EXPORT_COMPLETE.json").read_text(encoding="utf-8"))
            files = [entry["file"] for entry in receipt["files"]] + ["HF_EXPORT_COMPLETE.json", ".gitattributes"]
        else:
            stage = Path(directory) / "Qwen-Audio-3.1-Jev-Tiny-NISQA-Live"
            model = JevForAudioDecision.from_pretrained(source, dtype="auto", attn_implementation="sdpa", local_files_only=True)
            getattr(model.jev_decision_head, descriptor["task"]).load_state_dict(tensors, strict=True)
            model.eval().save_pretrained(stage, max_shard_size="2GB", safe_serialization=True)
            del model
            files = ["config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
                     "mel_filters.npz", "LICENSE", "LICENSE_CODE.txt", "LICENSE_MEGATRON.txt", "THIRD_PARTY_NOTICES.md"]
        for name in files:
            if Path(name).name != name:
                raise ValueError("Expected a flat Tiny base export")
            shutil.copyfile(source / name, stage / name)
        built = Path(directory) / "model.gguf"
        wrapper = args.audio_cpp.resolve() / "tools/gguf/qwen_audio_jev_convert.py"
        subprocess.run([sys.executable, str(wrapper), "--source", str(stage), "--type", "q8_0",
                        "--converter", str(args.converter.resolve()), "--output", str(built)], check=True)
        # Hard-link from the same filesystem to avoid replacing a concurrent output.
        target.hardlink_to(built)


if __name__ == "__main__":
    main()
