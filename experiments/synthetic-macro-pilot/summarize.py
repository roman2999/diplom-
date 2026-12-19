import argparse
from pathlib import Path
import json
import csv
import numpy as np
from sklearn.metrics import average_precision_score

def main():
    p=argparse.ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("--output",type=Path,default=Path("summary.json"))
    a=p.parse_args()
    records=[json.loads(f.read_text()) for f in sorted(a.results.glob("*_M?.json"))]
    records=[{k:v for k,v in r.items() if k not in ("history","quarter_metrics")} for r in records]
    if not records:
        raise ValueError("No completed runs")
    scenarios=sorted(set(r["strength"] for r in records))
    summary={}
    for s in scenarios:
        rows=[r for r in records if r["strength"]==s]
        models=sorted(set(r["model"] for r in rows))
        grouped={m:[r for r in rows if r["model"]==m] for m in models}
        aggregate={m:{k:float(np.mean([r[k] for r in rs])) for k in ("ap","auc","brier","logloss","di_spearman","di_rmse_firms","test_prevalence")} for m,rs in grouped.items()}
        ag={m:len(rs) for m,rs in grouped.items()}
        a4={r["seed"]:r for r in grouped.get("M4",[])}
        a5={r["seed"]:r for r in grouped.get("M5",[])}
        paired=[{"seed":seed,"ap_M4":a4[seed]["ap"],"ap_M5":a5[seed]["ap"],"delta_ap":a5[seed]["ap"]-a4[seed]["ap"],"test_defaults":a4[seed]["test_events"],"test_rows":a4[seed]["test_rows"],"test_cascade":a4[seed]["test_cascade"]} for seed in sorted(a4.keys()&a5.keys())]
        for row in paired:
            sid=row["seed"]
            assert a4[sid]["test_rows"]==a5[sid]["test_rows"] and a4[sid]["test_events"]==a5[sid]["test_events"]
            pref=str(float(s)).replace(".","p")+"_"+str(sid)
            with np.load(a.results/(pref+"_M4_pred.npz")) as p4, np.load(a.results/(pref+"_M5_pred.npz")) as p5:
                assert np.array_equal(p4["y"],p5["y"]) and np.array_equal(p4["quarter"],p5["quarter"])
                assert abs(average_precision_score(p4["y"],p4["score"])-row["ap_M4"])<1e-10
                assert abs(average_precision_score(p5["y"],p5["score"])-row["ap_M5"])<1e-10
        summary[str(s)]={"n_runs":ag,"mean_metrics":aggregate,"paired":paired,"mean_delta_ap":float(np.mean([p["delta_ap"] for p in paired])) if paired else None}
    a.output.write_text(json.dumps({"scenarios":summary,"runs":records},indent=2)+"\n")
    with a.output.with_suffix(".csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0]); w.writeheader(); w.writerows(records)
    for s,r in summary.items():
        print(s,"mean",r["mean_metrics"],"pairs",r["paired"])
if __name__=="__main__":
    main()
