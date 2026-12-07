"""Turn the three publisher file tables and matching audio into Jev manifests."""
import csv
import hashlib
import json
from pathlib import Path
import re

import soundfile as sf


def main():
    root = Path.cwd()
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    source = root / "data"
    source_hashes = json.loads((source / "source-sha256.json").read_text())
    all_rows = []
    wave_hashes = {}
    references = {}
    readers = {}
    for split, (dataset, size) in protocol["splits"].items():
        folder = source / dataset
        with (folder / f"{dataset}_file.csv").open(encoding="utf-8-sig", newline="") as stream:
            entries = list(csv.DictReader(stream))
        if len(entries) != size or len({x["filename_deg"] for x in entries}) != size:
            raise ValueError(f"Unexpected source file table for {dataset}")
        hashes = set()
        references[split] = {x["filename_ref"] for x in entries if x["filename_ref"]}
        readers[split] = set()
        with (root / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for row in entries:
                file = source / row["filepath_deg"]
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
                if digest != source_hashes[row["filepath_deg"]]:
                    raise ValueError(f"Source checksum mismatch: {file.name}")
                with sf.SoundFile(file) as audio:
                    samples = audio.read(dtype="int16", always_2d=True)
                    # Include sample rate and channels when comparing decoded waveforms.
                    fmt = f"{audio.samplerate}/{audio.channels}/".encode()
                    content_hash = hashlib.sha256(fmt + samples.astype("<i2").tobytes()).hexdigest()
                    frames = len(audio)
                hashes.add(content_hash)
                reference = float(row["mos"])
                if not 1 <= reference <= 5:
                    raise ValueError(f"Unknown MOS for {file.name}")
                match = re.search(r"reader_(\d+)_", file.name)
                if match:
                    readers[split].add(match[1])
                item = {"id": file.name, "task_id": "quality", "split": split,
                        "request": dict(protocol["question"], audio=[file.relative_to(root).as_posix()]),
                        "target": reference - 1}
                output.write(json.dumps(item, ensure_ascii=False) + "\n")
                all_rows.append(dict(split=split, id=file.name, locale=row["lang"], condition=row["con"],
                                     source_votes=int(float(row["votes"])), mos=reference, frames=frames,
                                     audio_sha256=digest, decoded_sha256=content_hash))
        wave_hashes[split] = hashes
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if wave_hashes[a].intersection(wave_hashes[b]):
            raise ValueError(f"Shared recording between {a} and {b}")
    if references["train"] & references["validation"] or readers["train"] & readers["validation"]:
        raise ValueError("A training source clip or reader also occurs in validation")
    with (root / "split-index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    proof = {"splits": protocol["splits"], "different_audio_hashes": {k: len(v) for k,v in wave_hashes.items()},
             "train_validation_readers": [len(readers[x]) for x in ("train", "validation")],
             "train_validation_reference_clips": [len(references[x]) for x in ("train", "validation")],
             "training_and_validation_reader_overlap": 0, "waveform_overlap_across_splits": 0}
    (root / "input-proof.json").write_text(json.dumps(proof, indent=2)+"\n")


if __name__ == "__main__":
    main()
