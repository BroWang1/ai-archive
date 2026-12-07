"""Calculate the three controls and tuned Score results using standard Python."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def ranks(values):
    indices = sorted(range(len(values)), key=values.__getitem__)
    result = [0.] * len(values)
    i = 0
    while i < len(indices):
        end = i + 1
        while end < len(indices) and values[indices[i]] == values[indices[end]]:
            end += 1
        for k in indices[i:end]:
            result[k] = (i + end + 1) / 2.
        i = end
    return result


def spearman(a, b):
    x, y = ranks(a), ranks(b)
    ax, ay = mean(x), mean(y)
    sx, sy = sum((v-ax)**2 for v in x), sum((v-ay)**2 for v in y)
    if not sx or not sy:
        return None
    return sum((p-ax)*(q-ay) for p,q in zip(x,y,strict=True))/math.sqrt(sx*sy)


def predictions(path):
    values = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            result = row["response"]["answers"]["quality"]
            probs = result["probabilities"]
            if row["id"] in values or set(probs) != set(map(str,range(5))) or abs(sum(probs.values())-1)>1e-5:
                raise ValueError(f"Invalid Score distribution for {row['id']}")
            score = sum(probs[str(k)]*(k+1) for k in range(5))
            if abs(score-result["mapped_score"])>1e-5 or abs(score-1-result["score"])>1e-5:
                raise ValueError("Unexpected Score scale")
            values[row["id"]] = (result["mapped_score"], probs)
    return values


def main():
    root = Path.cwd()
    index = list(csv.DictReader((root/"split-index.csv").open(encoding="utf-8",newline="")))
    train = {r["id"]: float(r["mos"]) for r in index if r["split"]=="train"}
    test = [r for r in index if r["split"]=="test"]
    before, after, train_scores = [predictions(root/(f+".jsonl")) for f in ("test-original","test-tuned","train-original")]
    if set(train_scores) != train.keys() or before.keys()!=after.keys() or before.keys()!={r["id"] for r in test}:
        raise ValueError("Prediction IDs differ from the corpus splits")
    # Both controls are fitted entirely on the publisher's training split.
    x = [train_scores[i][0] for i in train]
    y = list(train.values())
    xbar, ybar = mean(x), mean(y)
    slope = sum((p-xbar)*(q-ybar) for p,q in zip(x,y,strict=True)) / sum((p-xbar)**2 for p in x)
    intercept = ybar - slope*xbar
    constant = median(y)
    result = {"train_median":constant,"affine_slope":slope,"affine_intercept":intercept}
    rows=[]
    for r in test:
        a = before[r["id"]][0]
        rows.append({"id":r["id"],"condition":int(float(r["condition"])),"mos":float(r["mos"]),
                     "original":a,"tuned":after[r["id"]][0],"constant":constant,
                     "affine":max(1.,min(5.,intercept+slope*a))})
    target = [r["mos"] for r in rows]
    result["test"] = {}
    for key in ("original","constant","affine","tuned"):
        errors = [r[key]-r["mos"] for r in rows]
        by_condition = defaultdict(list)
        for r in rows:
            by_condition[r["condition"]].append(r)
        assert len(by_condition)==58 and all(len(p)==4 for p in by_condition.values())
        result["test"][key] = {"n":len(errors),"mae":mean(abs(e) for e in errors),
                              "rmse":math.sqrt(mean(e**2 for e in errors)),"mean_signed_error":mean(errors),
                              "file_spearman":spearman([r[key] for r in rows],target),
                              "condition_spearman":spearman([mean(r[key] for r in g) for g in by_condition.values()],
                                                            [mean(r["mos"] for r in g) for g in by_condition.values()])}
    change=[abs(r["tuned"]-r["mos"])-abs(r["original"]-r["mos"]) for r in rows]
    result["absolute_error_change"]={"closer":sum(v<0 for v in change),"further":sum(v>0 for v in change),
                                     "equal":sum(v==0 for v in change)}
    with (root/"by-file.csv").open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (root/"paired.jsonl").open("w",encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r|{"original_probabilities":before[r["id"]][1],
                                    "tuned_probabilities":after[r["id"]][1]})+"\n")
    (root/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
