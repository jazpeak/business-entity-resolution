"""Controlled M010 backbone comparison using the full A1a -> A1b -> holdoutB protocol."""
import hashlib
import json
import sys
import time

import numpy as np
import polars as pl
import torch
import xgboost as xgb

ROOT = "/path/to/Entity"
sys.path.insert(0, f"{ROOT}/experiments/common")
from erdata import load  # noqa: E402

FROOT = f"{ROOT}/experiments/m012_tiebreak/artifacts"
MMROOT = f"{ROOT}/experiments/m010_mmbert/artifacts"
BASE_PATH = f"{ROOT}/experiments/m001_pipeline/artifacts/scored_pairs.parquet"
META_PATH = f"{ROOT}/experiments/m010_submit/artifacts/fusion_final_meta.json"
OUT = f"{MMROOT}/standardized_backbone_comparison.csv"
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
target_a = pop.filter(pl.col("part") == "A1b")
target_b = pop.filter(pl.col("part") == "holdoutB")
base = pl.read_parquet(BASE_PATH, columns=["s1", "a", "p"])
features = json.load(open(META_PATH))["features"]

old_a = pl.read_parquet(f"{FROOT}/feat_A1.parquet")
old_b = pl.read_parquet(f"{FROOT}/feat_holdoutB.parquet")
old_c = pl.read_parquet(f"{FROOT}/feat_comp.parquet")
mm_a = pl.read_parquet(f"{MMROOT}/ce_A1.parquet").rename({"ce_logit": "mm_logit"})
mm_b = pl.read_parquet(f"{MMROOT}/ce_holdoutB.parquet").rename({"ce_logit": "mm_logit"})
mm_c = pl.read_parquet(f"{MMROOT}/ce_dev_competitors_B_scores.parquet").rename({"ce_logit": "mm_logit"})
mm_new = pl.read_parquet(f"{MMROOT}/ce_new_scores.parquet").rename({"ce_logit": "mm_logit"})
mm_meta = pl.read_parquet(f"{ROOT}/experiments/m008_whats_left/artifacts/top10_meta.parquet", columns=["s1", "a", "ce_part"])
mm_new = mm_new.join(mm_meta, on=["s1", "a"], how="left")
mm_a = pl.concat([
    mm_a,
    mm_new.filter(pl.col("ce_part").is_in(["A1a", "A1b"])).select("s1", "a", "mm_logit"),
])
mm_b = pl.concat([mm_b, mm_new.filter(pl.col("ce_part") == "holdoutB").select("s1", "a", "mm_logit")])
mm_c = pl.concat([mm_c, mm_new.filter(pl.col("ce_part") == "dev").select("s1", "a", "mm_logit")])

def replace_logits(old, mm, name):
    assert old.select("s1", "a").unique().height == old.height
    assert mm.select("s1", "a").unique().height == mm.height
    out = old.join(mm, on=["s1", "a"], how="left")
    covered = out["mm_logit"].is_not_null().sum()
    assert covered == mm.height, (name, covered, mm.height)
    out = out.with_columns(ce_logit=pl.coalesce("mm_logit", "ce_logit"))
    out = out.with_columns(ce_prob=1 / (1 + (-pl.col("ce_logit")).exp()))
    out = out.with_columns(
        p_x_ce=pl.col("p") * pl.col("ce_prob"),
        p_minus_ce=pl.col("p") - pl.col("ce_prob"),
    ).drop("mm_logit")
    log(f"{name}: replaced {covered:,}/{old.height:,} logits")
    return out

new_a = replace_logits(old_a, mm_a, "A1")
new_b = replace_logits(old_b, mm_b, "holdoutB")
new_c = replace_logits(old_c, mm_c, "competitors")

def params():
    return dict(objective="binary:logistic", eval_metric="logloss", device=DEV, tree_method="hist", eta=0.05,
                max_depth=8, min_child_weight=50, subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0, seed=29)

def predict(model, data):
    return data.select("s1", "a").with_columns(
        pf=pl.Series(model.inplace_predict(data.select(features).to_numpy().astype(np.float32)))
    )

def winners(fused):
    scores = base.join(fused, on=["s1", "a"], how="left").with_columns(pl.col("pf").fill_null(pl.col("p")))
    ranked = scores.with_columns(r=pl.col("pf").rank("ordinal", descending=True).over("a"))
    return (ranked.filter(pl.col("r") == 1)
            .join(ranked.filter(pl.col("r") == 2).select("a", p2="pf"), on="a", how="left")
            .with_columns(pl.col("p2").fill_null(0.0)))

def gpu_table(w, target):
    idx = target.select("s1").with_row_index("i")
    z = (w.join(idx, on="s1")
         .join(edges.with_columns(ok=pl.lit(True)), on=["s1", "a"], how="left")
         .with_columns(pl.col("ok").fill_null(False)))
    tensor = lambda c, dt=torch.float32: torch.tensor(z[c].to_numpy(), dtype=dt, device=DEV)
    return dict(
        i=tensor("i", torch.long), pf=tensor("pf"), p2=tensor("p2"), ok=tensor("ok", torch.bool),
        card=torch.tensor(target["card"].to_numpy(), dtype=torch.float32, device=DEV),
        us=torch.tensor((target["country"] == "US").to_numpy(), dtype=torch.bool, device=DEV),
        n=target.height,
    )

def summarize(g, tau, delta):
    accepted = (g["pf"] >= tau) & ((g["pf"] - g["p2"]) >= delta)
    k = torch.zeros(g["n"], device=DEV).index_add_(0, g["i"], accepted.float())
    tp = torch.zeros_like(k).index_add_(0, g["i"], (accepted & g["ok"]).float())
    card = g["card"]
    f = torch.where((card == 0) & (k == 0), 1.0,
                    torch.where(tp == 0, 0.0, 1.25 * tp / (1.25 * tp + 0.25 * (card - tp) + (k - tp))))
    return {
        "f05": f.mean().item(),
        "f05_US": f[g["us"]].mean().item(),
        "f05_India": f[~g["us"]].mean().item(),
        "precision": (tp.sum() / k.sum().clamp(min=1)).item(),
        "recall": (tp.sum() / card.sum()).item(),
    }

grid = [(round(t, 2), round(d, 2)) for t in np.arange(0.3, 0.86, 0.05) for d in np.arange(0, 0.46, 0.05)]
rows = []
for name, a, b, c in [
    ("mDeBERTa", old_a, old_b, old_c),
    ("mmBERT", new_a, new_b, new_c),
]:
    train = a.filter(pl.col("part") == "A1a")
    valid = a.filter(pl.col("part") == "A1b")
    model = xgb.train(
        params(),
        xgb.DMatrix(train.select(features).to_numpy().astype(np.float32), label=train["label"].to_numpy(), feature_names=features),
        600,
    )
    ga = gpu_table(winners(predict(model, valid)), target_a)
    scored = [(summarize(ga, tau, delta)["f05"], tau, delta) for tau, delta in grid]
    a1_f05, tau, delta = max(scored)
    fused_b = pl.concat([predict(model, b), predict(model, c)]).unique(["s1", "a"])
    rb = summarize(gpu_table(winners(fused_b), target_b), tau, delta)
    rows.append({"backbone": name, "tau": tau, "delta": delta, "A1b_f05": a1_f05, **{f"holdoutB_{k}": v for k, v in rb.items()}})
    log(f"{name}: A1b {a1_f05:.6f}; holdoutB {rb['f05']:.6f}; US {rb['f05_US']:.6f}; India {rb['f05_India']:.6f}")

result = pl.DataFrame(rows)
base_row = result.filter(pl.col("backbone") == "mDeBERTa").row(0, named=True)
result = result.with_columns(
    A1b_improvement=pl.col("A1b_f05") - base_row["A1b_f05"],
    holdoutB_improvement=pl.col("holdoutB_f05") - base_row["holdoutB_f05"],
)
result.write_csv(OUT)
print(result)
log(f"wrote {OUT}")
