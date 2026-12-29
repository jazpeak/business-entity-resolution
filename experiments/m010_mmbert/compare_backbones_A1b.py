"""Fast controlled A1b comparison: M010 mDeBERTa backbone vs mmBERT backbone."""
import hashlib
import json
import os
import sys
import time

import numpy as np
import polars as pl
import torch
import xgboost as xgb

ROOT = "/path/to/Entity"
sys.path.insert(0, f"{ROOT}/experiments/common")
from erdata import load  # noqa: E402

FEAT_PATH = f"{ROOT}/experiments/m012_tiebreak/artifacts/feat_A1.parquet"
MM_PATH = f"{ROOT}/experiments/m010_mmbert/artifacts/ce_A1.parquet"
META_PATH = f"{ROOT}/experiments/m010_submit/artifacts/fusion_final_meta.json"
BASE_PATH = f"{ROOT}/experiments/m001_pipeline/artifacts/scored_pairs.parquet"
OUT = f"{ROOT}/experiments/m010_mmbert/artifacts/fast_A1b_backbone_comparison.csv"
DEV = "cuda"
T0 = time.time()
log = lambda s: print(f"[{time.time() - T0:6.1f}s] {s}", flush=True)

s1, aux, edges, split = load()
def part_of(e, sp):
    if sp != "holdout":
        return sp
    if int(hashlib.sha1(e.encode()).hexdigest()[8:16], 16) % 2:
        return "holdoutB"
    return ["A0", "A1a", "A1b"][int(hashlib.sha1(e.encode()).hexdigest()[16:24], 16) % 3]

pop = split.select(pl.col("source1_entity_id").alias("s1"), "card", "country", "split")
pop = pop.with_columns(part=pl.Series([part_of(e, p) for e, p in zip(pop["s1"].to_list(), pop["split"].to_list())]))
target = pop.filter(pl.col("part") == "A1b")
base = pl.read_parquet(BASE_PATH, columns=["s1", "a", "p"])
old = pl.read_parquet(FEAT_PATH)
mm = pl.read_parquet(MM_PATH).rename({"ce_logit": "mm_logit"})
assert old.select("s1", "a").unique().height == old.height
assert mm.select("s1", "a").unique().height == mm.height
assert mm.height == old.filter(pl.col("ce_rank") <= 5).height, (mm.height, old.filter(pl.col("ce_rank") <= 5).height)

features = json.load(open(META_PATH))["features"]
missing = [f for f in features if f not in old.columns]
assert not missing, missing
new = old.join(mm, on=["s1", "a"], how="left")
assert new["mm_logit"].is_not_null().sum() == mm.height
new = new.with_columns(
    ce_logit=pl.coalesce("mm_logit", "ce_logit"),
).with_columns(
    ce_prob=1 / (1 + (-pl.col("ce_logit")).exp()),
).with_columns(
    p_x_ce=pl.col("p") * pl.col("ce_prob"),
    p_minus_ce=pl.col("p") - pl.col("ce_prob"),
).drop("mm_logit")
log(f"features ready: {old.height:,} rows; mmBERT replaced {mm.height:,} top-5 rows")

def params():
    return dict(objective="binary:logistic", eval_metric="logloss", device=DEV, tree_method="hist", eta=0.05,
                max_depth=8, min_child_weight=50, subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0, seed=29)

def winners(fused):
    scores = base.join(fused, on=["s1", "a"], how="left").with_columns(pl.col("pf").fill_null(pl.col("p")))
    ranked = scores.with_columns(r=pl.col("pf").rank("ordinal", descending=True).over("a"))
    return (ranked.filter(pl.col("r") == 1)
            .join(ranked.filter(pl.col("r") == 2).select("a", p2="pf"), on="a", how="left")
            .with_columns(pl.col("p2").fill_null(0.0)))

def gpu_table(w):
    idx = target.select("s1").with_row_index("i")
    z = (w.join(idx, on="s1")
         .join(edges.with_columns(ok=pl.lit(True)), on=["s1", "a"], how="left")
         .with_columns(pl.col("ok").fill_null(False)))
    tensor = lambda c, dt=torch.float32: torch.tensor(z[c].to_numpy(), dtype=dt, device=DEV)
    return dict(
        i=tensor("i", torch.long), pf=tensor("pf"), p2=tensor("p2"), ok=tensor("ok", torch.bool),
        card=torch.tensor(target["card"].to_numpy(), dtype=torch.float32, device=DEV), n=target.height,
    )

def f05_grid(g, grid):
    tau = torch.tensor([x[0] for x in grid], device=DEV)[:, None]
    delta = torch.tensor([x[1] for x in grid], device=DEV)[:, None]
    accepted = (g["pf"][None, :] >= tau) & ((g["pf"] - g["p2"])[None, :] >= delta)
    k = torch.zeros(len(grid), g["n"], device=DEV).index_add_(1, g["i"], accepted.float())
    tp = torch.zeros_like(k).index_add_(1, g["i"], (accepted & g["ok"][None, :]).float())
    card = g["card"][None, :]
    f = torch.where((card == 0) & (k == 0), 1.0,
                    torch.where(tp == 0, 0.0, 1.25 * tp / (1.25 * tp + 0.25 * (card - tp) + (k - tp))))
    return f.mean(1).cpu().numpy()

grid = [(round(t, 2), round(d, 2)) for t in np.arange(0.3, 0.86, 0.05) for d in np.arange(0, 0.46, 0.05)]
rows = []
for name, data in [("mDeBERTa", old), ("mmBERT", new)]:
    train = data.filter(pl.col("part") == "A1a")
    valid = data.filter(pl.col("part") == "A1b")
    model = xgb.train(
        params(),
        xgb.DMatrix(train.select(features).to_numpy().astype(np.float32), label=train["label"].to_numpy(), feature_names=features),
        600,
    )
    fused = valid.select("s1", "a").with_columns(
        pf=pl.Series(model.inplace_predict(valid.select(features).to_numpy().astype(np.float32)))
    )
    scores = f05_grid(gpu_table(winners(fused)), grid)
    j = int(np.argmax(scores))
    rows.append({"backbone": name, "tau": grid[j][0], "delta": grid[j][1], "A1b_f05": float(scores[j])})
    log(f"{name}: A1b {scores[j]:.6f}, tau={grid[j][0]}, delta={grid[j][1]}")

result = pl.DataFrame(rows).with_columns(
    improvement=pl.col("A1b_f05") - pl.first("A1b_f05")
)
result.write_csv(OUT)
print(result)
log(f"wrote {OUT}")
