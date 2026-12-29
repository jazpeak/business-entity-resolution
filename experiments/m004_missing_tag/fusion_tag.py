"""M004: fusion on the MISSING-TAG cross-encoder + M001 scores + missing-value flags + name-rarity (term-frequency) + look-alike features.

Leak-free protocol identical to M002 (nothing in M002's frozen folder is modified):
  A1a      : train the fusion LightGBM
  A1b      : tune the decoder (one-owner + margin; optionally separate tau/delta for empty-address aux)
  holdoutB : evaluated ONCE with everything frozen, compared with M002 (0.98568)
"""
import hashlib, os, sys, time
import torch
import xgboost as xgb
import numpy as np
import polars as pl

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load, COUNTRIES  # noqa: E402
from b001_lib import v_norm  # noqa: E402

M1 = "/path/to/Entity/experiments/m001_pipeline/artifacts"
M2 = "/path/to/Entity/experiments/m002_mdeberta/artifacts"
OUT = "artifacts"; os.makedirs(OUT, exist_ok=True)
T0 = time.time(); log = lambda m: print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(220)

F_OLD = ["p", "ce_logit", "ce_prob", "ce_rank", "p_x_ce", "p_minus_ce"]
F_PAIR = ["score", "gap_aux", "aux_margin", "is_aux_top1", "is_rev", "s1_n", "tr_tset", "nm_ratio", "nm_tset", "ad_tset",
          "num_state", "num1_sim", "num_jaccard", "empty_addr_i"]
F_NEW = ["s1_name_freq", "aux_name_freq", "s1_rarest_tok_df", "aux_rarest_tok_df", "near_name_cands", "name_margin", "n_cand_s1_of_aux"]
F = F_OLD + F_PAIR + F_NEW
XGB = dict(objective="binary:logistic", eval_metric="logloss", device="cuda", tree_method="hist", eta=0.05, max_depth=8,
           min_child_weight=50, subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0, seed=29)
ROUNDS = 600
DEV = "cuda"

s1, aux, edges, split = load()
# ---------------------------------------------------------------- parts (same hashing as M002)
def part_of(e, sp):
    if sp != "holdout": return sp
    if int(hashlib.sha1(e.encode()).hexdigest()[8:16], 16) % 2: return "holdoutB"
    return ["A0", "A1a", "A1b"][int(hashlib.sha1(e.encode()).hexdigest()[16:24], 16) % 3]
pop = split.select(pl.col("source1_entity_id").alias("s1"), "card", "country", "split")
pop = pop.with_columns(part=pl.Series([part_of(e, s) for e, s in zip(pop["s1"].to_list(), pop["split"].to_list())])).sort("s1")

# ---------------------------------------------------------------- name rarity (term frequency over S1 names, per country)
log("name rarity")
S1n = s1.select(pl.col("entity_id").alias("s1"), "country", n1="business_name").with_columns(nn=pl.col("n1").map_elements(v_norm, return_dtype=pl.Utf8))
Auxn = aux.select(pl.col("entity_id").alias("a"), "country", n2="business_name").with_columns(nn=pl.col("n2").map_elements(v_norm, return_dtype=pl.Utf8))
name_freq = S1n.group_by("country", "nn").agg(freq=pl.len())
tok_df = (S1n.select("country", tok=pl.col("nn").str.split(" ")).explode("tok").filter(pl.col("tok") != "")
             .group_by("country", "tok").agg(df=pl.len()))
def rarest(df, key):
    t = df.select(key, "country", tok=pl.col("nn").str.split(" ")).explode("tok").filter(pl.col("tok") != "") \
          .join(tok_df, on=["country", "tok"], how="left").with_columns(pl.col("df").fill_null(0))
    return t.group_by(key).agg(rarest=pl.col("df").min())
s1_feat = (S1n.join(name_freq, on=["country", "nn"]).select("s1", s1_name_freq="freq")
              .join(rarest(S1n, "s1").rename({"rarest": "s1_rarest_tok_df"}), on="s1", how="left"))
aux_feat = (Auxn.join(name_freq, on=["country", "nn"], how="left").select("a", aux_name_freq=pl.col("freq").fill_null(0))
                .join(rarest(Auxn, "a").rename({"rarest": "aux_rarest_tok_df"}), on="a", how="left"))

# ---------------------------------------------------------------- pair features from M001 (all candidate pairs of all train S1)
log("M001 pair features")
P = pl.concat([pl.read_parquet(f"{M1}/pairs__{c}.parquet", columns=["s1", "a"] + F_PAIR) for c in COUNTRIES])
look = P.group_by("a").agg(near_name_cands=(pl.col("tr_tset") >= 90).sum(), n_cand_s1_of_aux=pl.len(),
                           best_tr=pl.col("tr_tset").max(), second_tr=pl.col("tr_tset").sort(descending=True).get(1, null_on_oob=True))
P = (P.join(look, on="a")
      .with_columns(name_margin=pl.when(pl.col("tr_tset") >= pl.col("best_tr")).then(pl.col("tr_tset") - pl.col("second_tr").fill_null(0))
                                  .otherwise(pl.col("tr_tset") - pl.col("best_tr")))
      .drop("best_tr", "second_tr")
      .join(s1_feat, on="s1", how="left").join(aux_feat, on="a", how="left"))

base = pl.read_parquet(f"{M1}/scored_pairs.parquet").select("s1", "a", "p", "label")
meta = pl.read_parquet(f"{M2}/ce_candidates.parquet", columns=["s1", "a", "ce_rank"])
def build(ce_path):
    d = pl.read_parquet(ce_path).join(meta, on=["s1", "a"]).join(base, on=["s1", "a"])
    d = d.with_columns(ce_prob=1 / (1 + (-pl.col("ce_logit")).exp()))
    d = d.with_columns(p_x_ce=pl.col("p") * pl.col("ce_prob"), p_minus_ce=pl.col("p") - pl.col("ce_prob"))
    return d.join(P, on=["s1", "a"], how="left")
A1 = build("artifacts/ce_A1.parquet").join(pop.select("s1", "part"), on="s1")
HB = build("artifacts/ce_holdoutB.parquet"); COMP = build("artifacts/ce_dev_competitors_B_scores.parquet")
log(f"A1 pairs {A1.height:,} | holdoutB CE pairs {HB.height:,} | dev competitor pairs {COMP.height:,}")

# ---------------------------------------------------------------- train fusion v2 on A1a (+ ablation: old features only)
tr = A1.filter(pl.col("part") == "A1a")
class Model:
    def __init__(self, bst, feats): self.bst, self.feats = bst, feats
    def predict(self, X): return self.bst.inplace_predict(X)
models = {}
for name, feats in [("M002 features (same learner)", F_OLD), ("M003 fusion v2", F)]:
    t = time.time()
    bst = xgb.train(XGB, xgb.DMatrix(tr.select(feats).to_numpy().astype(np.float32), label=tr["label"].to_numpy(), feature_names=feats), ROUNDS)
    models[name] = (Model(bst, feats), feats); log(f"trained '{name}' on GPU in {time.time()-t:.0f}s")
models["M003 fusion v2"][0].bst.save_model(f"{OUT}/fusion2_A1a.json")
g = models["M003 fusion v2"][0].bst.get_score(importance_type="gain"); tot = sum(g.values())
print(pl.DataFrame({"feature": list(g), "gain_pct": [v / tot * 100 for v in g.values()]}).sort("gain_pct", descending=True).head(15))

# ---------------------------------------------------------------- decoding helpers
emptyset = aux.filter(pl.col("empty_addr")).select(pl.col("entity_id").alias("a"))
def scores_for(fused):
    return base.select("s1", "a", "p").join(fused, on=["s1", "a"], how="left").with_columns(pl.col("pf").fill_null(pl.col("p")))
def winners(S):
    X = S.with_columns(r=pl.col("pf").rank("ordinal", descending=True).over("a"))
    return (X.filter(pl.col("r") == 1).join(X.filter(pl.col("r") == 2).select("a", p2="pf"), on="a", how="left")
             .with_columns(pl.col("p2").fill_null(0.0), empty=pl.col("a").is_in(emptyset["a"].implode())))
def decode(W, tau, delta, tau_e=None, delta_e=None):
    tau_e = tau if tau_e is None else tau_e; delta_e = delta if delta_e is None else delta_e
    t = pl.when(pl.col("empty")).then(tau_e).otherwise(tau); d = pl.when(pl.col("empty")).then(delta_e).otherwise(delta)
    return W.filter((pl.col("pf") >= t) & (pl.col("pf") - pl.col("p2") >= d)).select("s1", "a")
def metric(acc, target):
    acc = acc.join(target.select("s1"), on="s1", how="semi")
    tp = acc.join(edges, on=["s1", "a"], how="semi").group_by("s1").agg(t=pl.len()); k = acc.group_by("s1").agg(k=pl.len())
    x = target.join(tp, on="s1", how="left").join(k, on="s1", how="left").with_columns(pl.col("t").fill_null(0), pl.col("k").fill_null(0))
    x = x.with_columns(f=pl.when((pl.col("card") == 0) & (pl.col("k") == 0)).then(1.).when(pl.col("t") == 0).then(0.).otherwise(
        1.25 * pl.col("t") / (1.25 * pl.col("t") + .25 * (pl.col("card") - pl.col("t")) + (pl.col("k") - pl.col("t")))))
    te = edges.join(target.select("s1"), on="s1", how="semi").join(emptyset, on="a", how="semi")
    return {"f05": x["f"].mean(), "precision": x["t"].sum() / max(1, x["k"].sum()), "recall": x["t"].sum() / x["card"].sum(),
            "singleton_acc": x.filter(pl.col("card") == 0)["f"].mean(),
            **{f"f05_{c}": x.filter(pl.col("country") == c)["f"].mean() for c in COUNTRIES},
            "empty_addr_found_pct": te.join(acc, on=["s1", "a"], how="semi").height / max(1, te.height) * 100}

# ---------------------------------------------------------------- GPU grid evaluation
def gpu_tables(W, target):
    """Winner rows of the target S1 as GPU tensors + per-S1 truth, for vectorised decoding."""
    idx = target.select("s1").with_row_index("i")
    w = (W.join(idx, on="s1").join(edges.with_columns(ok=pl.lit(True)), on=["s1", "a"], how="left").with_columns(pl.col("ok").fill_null(False)))
    t = lambda c, dt=torch.float32: torch.tensor(w[c].to_numpy(), dtype=dt, device=DEV)
    te = edges.join(target.select("s1"), on="s1", how="semi").join(emptyset, on="a", how="semi").height
    return dict(i=t("i", torch.long), pf=t("pf"), p2=t("p2"), empty=t("empty", torch.bool), ok=t("ok", torch.bool),
                card=torch.tensor(target["card"].to_numpy(), dtype=torch.float32, device=DEV),
                us=torch.tensor((target["country"] == "US").to_numpy(), device=DEV), n=target.height, n_empty_true=te)
def gpu_eval(G, taus, deltas, taus_e, deltas_e):
    """All settings at once: accept = pf >= tau(empty) and pf - p2 >= delta(empty). Returns list of metric dicts."""
    tau = torch.tensor(taus, device=DEV)[:, None]; dl = torch.tensor(deltas, device=DEV)[:, None]
    te = torch.tensor(taus_e, device=DEV)[:, None]; de = torch.tensor(deltas_e, device=DEV)[:, None]
    T = torch.where(G["empty"][None, :], te, tau); D = torch.where(G["empty"][None, :], de, dl)
    acc = (G["pf"][None, :] >= T) & ((G["pf"] - G["p2"])[None, :] >= D)                 # (settings, rows)
    k = torch.zeros(acc.shape[0], G["n"], device=DEV).index_add_(1, G["i"], acc.float())
    tp = torch.zeros_like(k).index_add_(1, G["i"], (acc & G["ok"][None, :]).float())
    c = G["card"][None, :]
    f = torch.where((c == 0) & (k == 0), 1.0, torch.where(tp == 0, 0.0, 1.25 * tp / (1.25 * tp + .25 * (c - tp) + (k - tp))))
    out = []
    for s in range(acc.shape[0]):
        out.append({"f05": f[s].mean().item(), "precision": (tp[s].sum() / k[s].sum().clamp(min=1)).item(), "recall": (tp[s].sum() / c.sum()).item(),
                    "singleton_acc": f[s][c[0] == 0].mean().item(), "f05_US": f[s][G["us"]].mean().item(), "f05_India": f[s][~G["us"]].mean().item(),
                    "empty_addr_found_pct": ((acc[s] & G["ok"] & G["empty"]).sum() / max(1, G["n_empty_true"]) * 100).item()})
    return out

# ---------------------------------------------------------------- tune on A1b (CE-scored pairs of A1a+A1b fused; others keep M001 p)
target_A1b = pop.filter(pl.col("part") == "A1b")
chosen = {}
grid = [(round(t, 2), round(d, 2)) for t in np.arange(.3, .81, .05) for d in np.arange(0, .41, .05)]
for name, (mdl, feats) in models.items():
    fused = A1.select("s1", "a").with_columns(pf=pl.Series(mdl.predict(A1.select(feats).to_numpy().astype(np.float32))))
    G = gpu_tables(winners(scores_for(fused)), target_A1b)
    t = time.time()
    T = pl.DataFrame([{"tau": a, "delta": b, **m} for (a, b), m in zip(grid, gpu_eval(G, [g[0] for g in grid], [g[1] for g in grid], [g[0] for g in grid], [g[1] for g in grid]))]).sort("f05", descending=True)
    b = T.row(0, named=True)
    ge = [(round(t2, 2), round(d2, 2)) for t2 in np.arange(.2, .81, .05) for d2 in np.arange(0, .41, .05)]
    Te = pl.DataFrame([{"tau_e": a, "delta_e": d, **m} for (a, d), m in zip(ge, gpu_eval(G, [b["tau"]] * len(ge), [b["delta"]] * len(ge), [g[0] for g in ge], [g[1] for g in ge]))]).sort("f05", descending=True)
    be = Te.row(0, named=True)
    chosen[name] = (b["tau"], b["delta"], be["tau_e"], be["delta_e"])
    log(f"{name}: GPU grid {len(grid)+len(ge)} settings in {time.time()-t:.1f}s | A1b shared tau={b['tau']} delta={b['delta']} F0.5={b['f05']:.5f}; "
        f"empty-address tau_e={be['tau_e']} delta_e={be['delta_e']} F0.5={be['f05']:.5f}")
    T.write_csv(f"{OUT}/tune_A1b__{name.split()[0]}.csv"); Te.write_csv(f"{OUT}/tune_A1b_empty__{name.split()[0]}.csv")

# ---------------------------------------------------------------- holdoutB once, all frozen
target_B = pop.filter(pl.col("part") == "holdoutB")
res = []
for name, (mdl, feats) in models.items():
    fused = pl.concat([d.select("s1", "a").with_columns(pf=pl.Series(mdl.predict(d.select(feats).to_numpy().astype(np.float32)))) for d in [HB, COMP]]).unique(["s1", "a"])
    G = gpu_tables(winners(scores_for(fused)), target_B); tau, delta, te, de = chosen[name]
    m_shared, m_empty = gpu_eval(G, [tau, tau], [delta, delta], [tau, te], [delta, de])
    res.append({"system": f"{name} | shared tau/delta", "tau": tau, "delta": delta, "tau_e": tau, "delta_e": delta, **m_shared})
    res.append({"system": f"{name} | + empty-address tau/delta", "tau": tau, "delta": delta, "tau_e": te, "delta_e": de, **m_empty})
R = pl.DataFrame(res).with_columns(pl.col(pl.Float64).round(5))
R.write_csv(f"{OUT}/final_holdoutB.csv")
print(R.select("system", "tau", "delta", "tau_e", "delta_e", "f05", "f05_US", "f05_India", "precision", "recall", "singleton_acc", "empty_addr_found_pct"))
log("done (reference: frozen M002 holdoutB F0.5 = 0.98568)")
