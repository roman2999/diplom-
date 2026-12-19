import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, default=Path("calibration.json"))
    args = p.parse_args()
    cols = ["year", "quarter", "inn", "ogrn", "okved_section", "line_1600", "line_1400", "line_1500", "line_1200", "line_1250", "line_2400", "line_2110"]
    raw = pd.concat([pd.read_excel(f, usecols=cols, dtype={"inn":str,"ogrn":str}) for f in sorted(args.source.glob("Russian_firms_part_*.xlsx"))], ignore_index=True)
    annual = raw[(raw.year == 2018) & (raw.quarter == 0)].drop_duplicates(["inn","ogrn"], keep=False)
    b = annual.dropna(subset=cols[5:]).copy()
    b = b[(b.line_1600 > 0) & (b.line_1500 > 0) & (b.line_1200 >= 0) & (b.line_1250 >= 0) & (b.line_1400 >= 0) & (b.line_2110 >= 0)]
    a = b.line_1600.to_numpy()
    features = np.column_stack([np.log(a), (b.line_1400+b.line_1500)/a, np.log1p(b.line_1200/b.line_1500), b.line_1250/a, b.line_2400/a, np.log1p(b.line_2110/a)])
    names = ["log_assets_thousand_rub", "liabilities_assets", "log1p_current_ratio", "cash_assets", "net_profit_assets", "log1p_revenue_assets"]
    qs = np.linspace(.01,.99,99)
    quantiles = np.quantile(features, qs, axis=0)
    scores = norm.ppf(np.column_stack([rankdata(v)/(len(v)+1) for v in features.T]))
    corr = np.corrcoef(scores.T)
    sectors = b.okved_section.fillna("other").value_counts()
    sectors = {str(k):int(v) for k,v in sectors.items() if v >= 20}
    sectors["other"] = len(b)-sum(sectors.values())
    out = {"source":"Marakueva & Popova, Quarterly financial statements Data for Russian firms, DOI 10.17632/tbxkx595pv.1, CC BY 4.0", "sample":"2018 annual, unique complete firms, nonnegative assets components and positive short-term liabilities", "n":len(b), "names":names, "probabilities":qs.tolist(), "quantiles":quantiles.tolist(), "gaussian_rank_correlation":corr.tolist(), "sector_counts":sectors, "mgu_context":{"bond_rows":1836,"default_flagged_rows":192,"note":"Issue-level flag, not quarterly firm hazard; not used to generate labels."}, "pilot_context":{"candidate_quarter_events":9,"firm_quarters":2211,"note":"Only an order-of-magnitude reference, not a validated default rate."}}
    args.output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")
    print("complete annual firms",len(b), "medians", np.median(features,axis=0), "sectors", sectors)
if __name__ == "__main__":
    main()
