"""Train the selected Score head and emit the prediction files for the controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path.cwd()


def save(name, data):
    (ROOT / name).write_text(json.dumps(data, indent=2) + "\n")


def run(name, args):
    print(name, flush=True)
    begin = time.monotonic()
    with (ROOT / (name + ".log")).open("w") as log:
        subprocess.run([str(arg) for arg in args], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (ROOT / "stages.jsonl").open("a") as file:
        file.write(json.dumps({"stage":name, "seconds":round(time.monotonic() - begin, 2)})+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("jev", "funasr", "base"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sdk, funasr, base = [x.resolve() for x in (args.jev, args.funasr, args.base)]
    recipe = funasr / "examples/qwen_audio_jev/finetune"
    os.environ.update(PYTHONPATH=os.pathsep.join([str(sdk / "src"), str(funasr)]),
                      TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    spec = json.loads((ROOT / "protocol.json").read_text())
    for name, meta in json.loads((ROOT / "base-blobs.json").read_text()).items():
        path = base / name
        if path.stat().st_size != meta["size"]:
            raise ValueError(f"Incomplete base checkpoint file {name}")
        with path.open("rb") as f:
            if "sha256" in meta:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
                assert digest == meta["sha256"], name
            else:
                data = f.read()
                assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == meta["git_sha1"], name
    run("prepare", [sys.executable, ROOT / "prepare.py"])
    import torch
    gpu = torch.cuda.get_device_name()
    save("environment.json", {"python":sys.version.split()[0], "torch":torch.__version__,
                              "cuda":torch.version.cuda, "gpu":gpu, "training_precision":"bf16"})
    train = [sys.executable, "-u", recipe / "train.py", "--jev-source", sdk, "--checkpoint", base,
             "--train", "train.jsonl", "--validation", "validation.jsonl", "--seq-length", spec["seq_length"]]
    run("input-check", train + ["--check-inputs"])
    run("train", train + ["--output", "run", "--trainable", "heads", "--learning-rate", spec["learning_rate"],
                          "--seed", spec["seed"], "--epochs", spec["epochs"]])
    best = torch.load(ROOT / "run/model.pt.best", weights_only=False, map_location="cpu")
    last = torch.load(ROOT / "run/model.pt", weights_only=False, map_location="cpu")
    losses = last["val_loss_step_or_epoch"]
    assert last["epoch"] == spec["epochs"] and losses["model.pt.ep"+str(best["epoch"])] == min(losses.values())
    save("selected.json", {"epoch":best["epoch"], "validation_loss_by_epoch":losses,
                           "learned_tensors":list(best["state_dict"])})
    run("export", [sys.executable, recipe / "export.py", "--run", "run", "--output", "head",
                   "--decision-head", "--weights", "model.pt.best"])
    for name, split, use_tuned in [("train-original","train",False), ("test-original","test",False),
                                   ("test-tuned","test",True)]:
        cmd = [sys.executable, "-u", sdk / "benchmark/run.py", "--data", split + ".jsonl", "--checkpoint", base,
               "--output", name+".jsonl", "--seq-length", spec["seq_length"], "--gpus", 1]
        if use_tuned:
            cmd.extend(["--decision-head", ROOT / "head/decision-head.json"])
        run("infer-"+name, cmd)
        receipt = json.loads((ROOT / (name+".run.json")).read_text())
        assert receipt["status"] == "COMPLETE" and receipt["records"] == spec["splits"][split][1]
    print("Training and scoring complete.", flush=True)


if __name__ == "__main__":
    main()
