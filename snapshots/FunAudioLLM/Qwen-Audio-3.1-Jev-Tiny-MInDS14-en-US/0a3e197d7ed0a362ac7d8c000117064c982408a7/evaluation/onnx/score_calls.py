"""Compare native and ONNX Tiny predictions on the 1,329 held-out MInDS-14 calls."""
import argparse
from collections import Counter
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from examples.tiny_onnx import load_pipeline
from jev_onnx.pipeline import load_waveform
from jev_onnx.questions import build_question_pack


DATASET = "FunAudioLLM/Jev-Tiny-MInDS14-Intent-Evaluation"
REVISION = "ecf98d2c9bda730ba4865cd4653eb834eb6a41c7"


def test_calls(repo):
    columns = ["audio", "id", "locale", "reference", "original_choice", "tuned_choice"]
    for file in sorted((repo / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=16, columns=columns):
            yield from batch.to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Pinned community INT8 graphs")
    parser.add_argument("--head-dir", type=Path, required=True, help="MInDS-14 model with request.json and decision-head.json")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file for both 14-way distributions")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-calls", type=int, default=1329, help="Process the first N calls for a short smoke run")
    args = parser.parse_args()
    if not 1 <= args.max_calls <= 1329:
        parser.error("--max-calls must be between 1 and 1329")

    repo = Path(snapshot_download(DATASET, repo_type="dataset", revision=REVISION,
                                  allow_patterns="data/*.parquet"))
    request = json.loads((args.head_dir / "request.json").read_text())
    pack = build_question_pack(request["task"], request["question"], request["criteria"],
                               question_id=request["question_id"], model_dir=args.model_dir)
    base = load_pipeline(args.model_dir, args.threads)
    tuned = load_pipeline(args.model_dir, args.threads, args.head_dir / "decision-head.json")
    counts = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        wav = Path(directory) / "recording.wav"
        temp = Path(directory) / "results.jsonl"
        with temp.open("w", encoding="utf-8") as out:
            for row in islice(test_calls(repo), args.max_calls):
                wav.write_bytes(row["audio"]["bytes"])
                waveform = load_waveform(wav)
                record = {key: row[key] for key in ("id", "locale", "reference")}
                for name, pipeline, native in [
                    ("original", base, "original_choice"), ("adapted", tuned, "tuned_choice")
                ]:
                    probs = dict(zip(pack.labels, pipeline.predict(waveform, pack), strict=True))
                    winner = max(probs, key=probs.get)
                    record[name] = {"choice": winner, "probabilities": probs}
                    counts[name + "_correct"] += winner == row["reference"]
                    counts[name + "_matches_native"] += winner == row[native]
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["recordings"] += 1
        if counts["recordings"] != args.max_calls:
            raise ValueError(f"Expected {args.max_calls} recordings, found {counts['recordings']}")
        temp.replace(args.output)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
