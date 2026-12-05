"""Run MS3.ipynb's code and save the numbers the slides need to slides/slide_data.json (run from the repository root)."""
import json, nbformat as nbf, matplotlib
matplotlib.use("Agg")
nb = nbf.read("MS3.ipynb", as_version=4)
g = {"display": lambda *a, **k: None}
exec("\n".join(c.source for c in nb.cells if c.cell_type == "code"), g)
import numpy as np, pandas as pd
G = lambda k: g[k]
out = {}
pp = G("per_participant")
out["dev_pct"] = pp[["group", "pct_deviant", "trials"]].reset_index().to_dict("records")
out["cond_pct"] = (G("condition_counts") / len(G("dev")) * 100).round(1).to_dict()
fs = G("feature_stats"); out["sd"] = fs[["type", "sd"]].reset_index(names="f").to_dict("records")
sh = G("shares"); out["shares"] = sh[["type", "participant", "condition"]].reset_index(names="f").to_dict("records")
th = G("theta"); out["theta"] = [{"p": p, "s": float(th.loc[p, 0]), "d": float(th.loc[p, 1])} for p in th.index]
es = G("effect_summary"); out["effects"] = es[["exemplar", "function"]].reset_index(names="f").to_dict("records")
pa = G("participant_auc"); pg = G("participant_group_dev")
out["auc"] = [{"p": p, "auc": float(a), "group": pg[p]} for p, a in pa.items()]
out["scores"] = G("baseline_scores").astype(str).to_dict("index")
out["groups_table"] = G("feature_group_table").to_dict("index")
out["penalty"] = G("penalty_curve").to_dict("records")
out["cm"] = G("matrix").round(1).tolist()
out["by_type"] = G("by_type_table").to_dict("index")
out["corr"] = G("correlations").round(3).values.tolist()
out["types_order"] = G("types_order")
out["drops"] = G("drops").groupby("group").mean().round(1).to_dict("index")
out["auc_diff"] = {"mean": float(G("auc_difference").mean()), "better": int((G("auc_difference") > 0).sum()),
                   "p": float(__import__("scipy").stats.wilcoxon(G("auc_difference")).pvalue)}
out["pooled_diff"] = {"low": float(G("low")), "high": float(G("high"))}
json.dump(out, open("slides/slide_data.json", "w"), default=float)
print(json.dumps({k: out[k] for k in ["cond_pct", "scores", "groups_table", "cm", "by_type", "drops", "auc_diff", "pooled_diff"]}, indent=1, default=float))
