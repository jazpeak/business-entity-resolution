"""M014 part 2: head-to-head pilot, current backbone (mDeBERTa-v3-base) vs bge-reranker-v2-m3, same data and settings.

train  : the same 120k A0 pairs (M004 [MISSING]-tag format), 1 epoch, lr 2e-5, batch 32, max length 160, fp32 weights + bf16 autocast
eval   : every A1b shortlist pair (M008 shortlist, ~425k), plus bge-reranker zero-shot (no training)
metrics per slice (country, aux-name script, empty address, house-number state, same-name twin):
  ROC-AUC / average precision / log loss of the pair score, and OWNER TOP-1 = among aux whose true owner is in the A1b shortlist,
  share where the owner has the highest score among that aux's A1b candidates (what one-owner decoding needs)
usage: python pilot.py train <name> | score <name> | report
"""
import math, os, random, sys, time, unicodedata
from collections import Counter
import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()

MODELS = {"mdeberta": ("/path/to/Entity/experiments/m002_mdeberta/model_base", False),
          "bge": ("/path/to/Entity/experiments/m014_bge/model_base", True)}
M4 = "/path/to/Entity/experiments/m004_missing_tag/artifacts"; M8 = "/path/to/Entity/experiments/m008_whats_left/artifacts"
MAXLEN, N_TRAIN = 160, 120_000
os.makedirs("artifacts", exist_ok=True)

def clean(s):   # text normalisation found by the tokenizer study (applied identically for every model)
    return s.replace("‌", "").replace("‍", "").replace("º", "o")

class Pairs(Dataset):
    def __init__(self, df): self.d = df.to_dict(as_series=False)
    def __len__(self): return len(self.d["s1"])
    def __getitem__(self, i):
        return (clean(f"name: {self.d['name1'][i]} | address: {self.d['addr1'][i]}"), clean(f"name: {self.d['name2'][i]} | address: {self.d['addr2'][i]}"),
                self.d["label"][i], self.d["s1"][i], self.d["a"][i])

def data(which):
    cols = ["s1", "a", "label", "name1", "addr1", "name2", "addr2"]
    if which == "train":
        return pl.read_parquet(f"{M4}/ce_candidates_tag.parquet").filter(pl.col("ce_part") == "A0").select(cols).sample(N_TRAIN, seed=7)
    old = pl.read_parquet(f"{M4}/ce_candidates_tag.parquet").filter(pl.col("ce_part") == "A1b").select(cols)
    new = pl.read_parquet(f"{M8}/ce_new_tag.parquet").filter(pl.col("ce_part") == "A1b").select(cols)
    return pl.concat([old, new], how="vertical_relaxed").unique(["s1", "a"])

def run(mode, name):
    torch.manual_seed(17); random.seed(17); np.random.seed(17)
    base_name = "bge" if name.startswith("bge") else "mdeberta"
    path, fast = MODELS[base_name]
    src = path if (mode == "train" or name == "bge_zeroshot") else f"artifacts/model_{name}"
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True, use_fast=fast)
    model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=1, local_files_only=True, dtype=torch.float32).cuda()
    df = data("train" if mode == "train" else "eval")
    def collate(rows):
        x, y, lab, s1, a = zip(*rows)
        return tok(list(x), list(y), padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt"), torch.tensor(lab, dtype=torch.float32), s1, a
    loader = DataLoader(Pairs(df), batch_size=32 if mode == "train" else 256, shuffle=mode == "train", num_workers=8, collate_fn=collate)
    t0 = time.time()
    if mode == "train":
        model.train(); steps = len(loader)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01); sch = get_linear_schedule_with_warmup(opt, steps // 20, steps)
        for step, (enc, y, _, _) in enumerate(loader):
            enc = {k: v.cuda() for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**enc).logits.squeeze(-1), y.cuda())
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            if step % 250 == 0: print(step, steps, float(loss), f"{time.time()-t0:.0f}s", flush=True)
        model.save_pretrained(f"artifacts/model_{name}"); tok.save_pretrained(f"artifacts/model_{name}")
        print(f"trained {name}: {len(df):,} pairs in {time.time()-t0:.0f}s", flush=True)
    else:
        model.eval(); out = []
        with torch.inference_mode():
            for enc, _, s1, a in loader:
                enc = {k: v.cuda() for k, v in enc.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(**enc).logits.squeeze(-1).float().cpu().numpy()
                out.append(pl.DataFrame({"s1": s1, "a": a, "logit": lg}))
        pl.concat(out).write_parquet(f"artifacts/scores_{name}.parquet"); print(f"scored {name}: {len(df):,} pairs in {time.time()-t0:.0f}s ({len(df)/(time.time()-t0):.0f}/s)", flush=True)

def report():
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
    sys.path.insert(0, "/path/to/Entity/experiments/common")
    from erdata import load  # noqa: E402
    from b001_lib import v_norm  # noqa: E402
    from hn2 import compare  # noqa: E402
    s1, aux, edges, _ = load()
    ev = data("eval").select("s1", "a", "label", "addr1", "addr2")
    def script(s):
        c = Counter(unicodedata.name(ch, "?").split(" ")[0] for ch in s if ch.isalpha())
        return "Latin" if not c or c.most_common(1)[0][0] == "LATIN" else c.most_common(1)[0][0].title()
    A = aux.select(a="entity_id", n2="business_name", empty="empty_addr")
    S1n = s1.select(s1="entity_id", country="country", nn=pl.col("business_name").map_elements(v_norm, return_dtype=pl.Utf8))
    twin = S1n.join(S1n.group_by("country", "nn").agg(same=pl.len()), on=["country", "nn"]).select("s1", twin=pl.col("same") > 1)
    ev = ev.join(A, on="a").join(S1n.select("s1", "country"), on="s1").join(twin, on="s1")
    ev = ev.with_columns(script=pl.col("n2").map_elements(script, return_dtype=pl.Utf8),
                         hn=pl.Series(["missing" if (d := compare(x, y))["hn2_state"] > 0 else "equal" if d["hn2_eq"] == 1 or d["hn2_in_other"] == 1 else "differs"
                                       for x, y in zip(ev["addr1"].to_list(), ev["addr2"].to_list())]))
    ev = ev.with_columns(slice_script=pl.when(pl.col("script") == "Latin").then(pl.col("country") + " Latin").otherwise(pl.col("country") + " " + pl.col("script")))
    names = [n for n in ["mdeberta", "bge", "bge_zeroshot"] if os.path.exists(f"artifacts/scores_{n}.parquet")]
    for n in names: ev = ev.join(pl.read_parquet(f"artifacts/scores_{n}.parquet").rename({"logit": n}), on=["s1", "a"], how="left")
    owners = edges.join(ev.select("a").unique(), on="a", how="semi").join(ev.select("s1", "a"), on=["s1", "a"], how="semi").select("a", owner="s1")
    def metrics(d):
        r = {"pairs": d.height, "pos": int(d["label"].sum())}
        o = d.join(owners, on="a", how="semi")
        for n in names:
            y, s = d["label"].to_numpy(), d[n].to_numpy()
            p = 1 / (1 + np.exp(-s))
            ok = len(set(y)) == 2
            r[f"{n}_auc"] = round(roc_auc_score(y, s), 5) if ok else None
            r[f"{n}_ap"] = round(average_precision_score(y, s), 5) if ok else None
            r[f"{n}_logloss"] = round(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]), 4)
            top = o.with_columns(rk=pl.col(n).rank("ordinal", descending=True).over("a")).filter(pl.col("rk") == 1)
            r[f"{n}_owner_top1"] = round(top.join(owners, on="a").select((pl.col("s1") == pl.col("owner")).mean()).item(), 5) if top.height else None
        return r
    rows = [{"slice": "ALL", **metrics(ev)}]
    for col in ["country", "slice_script", "empty", "hn", "twin"]:
        for v in sorted(ev[col].unique().to_list(), key=str):
            d = ev.filter(pl.col(col) == v)
            if d.height >= 300 and d["label"].sum() >= 30: rows.append({"slice": f"{col}={v}", **metrics(d)})
    R = pl.DataFrame(rows); R.write_csv("pilot_report.csv")
    pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(-1); pl.Config.set_tbl_width_chars(250)
    for m in ["owner_top1", "auc", "ap", "logloss"]:
        print(f"\n=== {m} ==="); print(R.select(["slice", "pairs", "pos"] + [f"{n}_{m}" for n in names]))

if __name__ == "__main__":
    if sys.argv[1] == "report": report()
    else: run(sys.argv[1], sys.argv[2])
