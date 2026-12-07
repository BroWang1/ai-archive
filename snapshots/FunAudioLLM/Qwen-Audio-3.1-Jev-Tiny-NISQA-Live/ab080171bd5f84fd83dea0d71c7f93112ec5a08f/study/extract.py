"""Extract the degraded waveforms and metadata for this experiment from the publisher ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


SPLITS = {"NISQA_TRAIN_LIVE", "NISQA_VAL_LIVE", "NISQA_TEST_LIVETALK"}
ARCHIVE_MD5 = "c4997a873e9397dd6d1fa787d70c3106"


def extract(archive, destination):
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("Expected the NISQA Speech Quality Corpus archive from Zenodo record 4728081")
    destination.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with zipfile.ZipFile(archive) as corpus:
        for member in corpus.infolist():
            path = Path(member.filename)
            if member.is_dir() or path.parts[:1] != ("NISQA_Corpus",) or len(path.parts)<3:
                continue
            relative = Path(*path.parts[1:])
            if relative.parts[0] not in SPLITS or "ref" in relative.parts or ".." in relative.parts:
                continue
            contents = corpus.read(member)
            digest = hashlib.sha256(contents).hexdigest()
            target = destination / relative
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"An existing file differs from the archive: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)
            hashes[relative.as_posix()] = digest
    if sum(key.endswith(".wav") for key in hashes) != 1452:
        raise ValueError("Expected 1,452 degraded WAV files")
    (destination / "source-sha256.json").write_text(json.dumps(hashes, indent=2)+"\n")
    print(f"Verified and extracted {len(hashes)} files.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("destination",type=Path)
    options=parser.parse_args()
    extract(options.archive,options.destination)
