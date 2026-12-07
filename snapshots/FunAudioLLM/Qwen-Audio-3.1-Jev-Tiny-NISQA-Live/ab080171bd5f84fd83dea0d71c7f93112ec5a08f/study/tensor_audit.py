"""Compare every decision tensor saved in a FunASR checkpoint to the base model."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    args=parser.parse_args()
    state=torch.load("run/model.pt.best",map_location="cpu",weights_only=False)["state_dict"]
    exported=load_file("head/score.safetensors")
    index=json.loads((args.base/"model.safetensors.index.json").read_text())["weight_map"]
    report={}
    for name,tensor in state.items():
        key=name.removeprefix("jev.")
        with safe_open(args.base/index[key],framework="pt",device="cpu") as weights:
            original=weights.get_tensor(key)
        changed=int((tensor.float()!=original.float()).sum().item())
        report[key]={"elements":tensor.numel(),"changed_elements":changed}
        if ".score." in key:
            target=next(k for k in exported if k.split(".")[-1]==key.split(".")[-1])
            assert torch.equal(exported[target].float(),tensor.float())
    changed_keys=[k for k,row in report.items() if row["changed_elements"]]
    assert set(changed_keys)=={"jev_decision_head.score.weight","jev_decision_head.score.bias"}
    assert len(report)==6
    Path("tensor-changes.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

if __name__=="__main__":
    main()
