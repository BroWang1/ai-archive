"""Summarize all NISQA ratings from the two native and three audio.cpp runs."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def ranks(values):
    ordered=sorted(range(len(values)),key=values.__getitem__)
    result=[0.0]*len(values)
    i=0
    while i < len(ordered):
        j=i+1
        while j<len(ordered) and values[ordered[j]]==values[ordered[i]]:
            j+=1
        for index in ordered[i:j]:
            result[index]=(i+j+1)/2
        i=j
    return result


def correlation(a,b):
    x,y=ranks(a),ranks(b)
    xm,ym=mean(x),mean(y)
    norm=math.sqrt(sum((v-xm)**2 for v in x)*sum((v-ym)**2 for v in y))
    return sum((v-xm)*(w-ym) for v,w in zip(x,y,strict=True))/norm


def summarize(rows):
    truth=[r["listener_mos"] for r in rows]
    methods=["native_original", "native_tuned", "community_q8", "matched_q8", "tuned_q8"]
    if "linux_tuned_q8" in rows[0]:
        methods.append("linux_tuned_q8")
    output={}
    conditions=defaultdict(list)
    for row in rows:
        conditions[row["condition"]].append(row)
    assert len(conditions)==58 and {len(x) for x in conditions.values()}=={4}
    for name in methods:
        errors=[r[name]-r["listener_mos"] for r in rows]
        record_rank=correlation([r[name] for r in rows],truth)
        cond_rank=correlation([mean(r[name] for r in group) for group in conditions.values()],
                              [mean(r["listener_mos"] for r in group) for group in conditions.values()])
        output[name]={"mae":mean(map(abs,errors)),"rmse":math.sqrt(mean(e**2 for e in errors)),
                      "mean_signed_error":mean(errors),"recording_spearman":record_rank,"condition_spearman":cond_rank}
    errors=[abs(r["tuned_q8"]-r["listener_mos"])-abs(r["matched_q8"]-r["listener_mos"]) for r in rows]
    runtime=[abs(r["tuned_q8"]-r["native_tuned"]) for r in rows]
    most=max(range(len(runtime)),key=runtime.__getitem__)
    summary = {"rows":len(rows),"conditions":len(conditions),"methods":output,
            "closer":sum(x<0 for x in errors),"further":sum(x>0 for x in errors),"equal":sum(x==0 for x in errors),
            "native_to_q8_tuned":{"mean_absolute_difference":mean(runtime),"max_absolute_difference":runtime[most],
                                  "max_file":rows[most]["id"]}}
    if "linux_tuned_q8" in methods:
        deviations = [abs(row["tuned_q8"] - row["linux_tuned_q8"]) for row in rows]
        greatest = max(range(len(rows)), key=deviations.__getitem__)
        summary["macos_linux_tuned"] = {
            "mean_absolute_difference": mean(deviations),
            "max_absolute_difference": deviations[greatest],
            "max_file": rows[greatest]["id"],
        }
    return summary


def main():
    root=Path(__file__).resolve().parent
    with (root/"by-file.csv").open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=232 or len({r["id"] for r in rows})!=232:
        raise ValueError("Expected all 232 held-out NISQA LiveTalk recordings.")
    rows=[dict(id=r["id"],condition=int(r["condition"]),**{k:float(v) for k,v in r.items() if k not in ("id","condition")}) for r in rows]
    metrics=summarize(rows)
    print(json.dumps(metrics,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
