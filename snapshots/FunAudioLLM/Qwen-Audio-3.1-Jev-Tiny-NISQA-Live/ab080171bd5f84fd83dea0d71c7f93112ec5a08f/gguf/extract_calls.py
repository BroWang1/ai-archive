"""Extract the 232 original test WAVs from the public NISQA evaluation Parquet."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet_dir",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with Path(__file__).with_name("predictions.jsonl").open(encoding="utf-8") as file:
        expected={r["id"]:r["audio_sha256"] for r in map(json.loads,file)}
    if len(expected)!=232 or args.output.exists():
        parser.error("Expected the complete study predictions and a new output directory.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    seen=set()
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage=Path(tmp)/"wavs"
        stage.mkdir()
        for shard in sorted(args.parquet_dir.glob("*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=8,columns=["clip","audio"]):
                for row in batch.to_pylist():
                    name=row["clip"]
                    audio=row["audio"]["bytes"]
                    if Path(name).name!=name or name in seen or hashlib.sha256(audio).hexdigest()!=expected.get(name):
                        raise ValueError(f"Unexpected audio for {name}")
                    (stage/name).write_bytes(audio)
                    seen.add(name)
        if seen!=expected.keys():
            raise ValueError(f"Found {len(seen)} of the expected {len(expected)} recordings")
        stage.rename(args.output)
    print(f"Verified {len(seen)} recordings")


if __name__=="__main__":
    main()
