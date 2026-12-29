"""Candidate pool + features for the blocking re-ranker (B004).

Pool for an S1 = forward top-20 (name_norm, addr_raw, name_skel_native; per source) U reverse top-3 (all aux -> all S1, from B003).
Features are cheap and country-agnostic (no country one-hot): retrieval ranks/scores, reverse flags/margins, direct string similarities.
"""
import os, re, sys
import numpy as np
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load  # noqa: E402
from b001_lib import v_norm, v_translit, v_skel  # noqa: E402

B002 = "/path/to/Entity/experiments/b002_combined/artifacts_n20000"
B003 = "/path/to/Entity/experiments/b003_reverse_all/artifacts"
FWD = ["name_norm", "addr_raw", "name_skel_native"]
REV = ["name_norm", "addr_raw", "name_skel_native"]
KF, KR = 20, 3
_NUM = re.compile(r"\d+")


def forward_frames(split_name, countries):
    """Forward results for the sample of `split_name` ('holdout' -> B002 artifacts, 'dev' -> B003 fwd_sample artifacts)."""
    out = []
    for ch in FWD:
        for c in countries:
            for src in ["S2", "S3"]:
                p = (f"{B002}/fwd__{ch}__{c}__{src}.parquet" if split_name == "holdout"
                     else f"{B003}/fwd_dev__{ch}__{c}__{src}.parquet")
                if os.path.exists(p):
                    out.append(pl.read_parquet(p).select("s1", "a", "rank", "score").with_columns(ch=pl.lit(ch)))
    return pl.concat(out)


def reverse_frames(countries):
    out = []
    for ch in REV:
        for c in countries:
            p = f"{B003}/rev__{ch}__{c}.parquet"
            if os.path.exists(p):
                r = pl.read_parquet(p).filter(pl.col("rank") <= KR)
                # margin of this aux's reverse top-1 over its top-2 (ambiguity of the aux itself)
                top = r.filter(pl.col("rank") <= 2).pivot(on="rank", index="a", values="score", aggregate_function="first")
                top = top.rename({"1": "r1", "2": "r2"}) if "2" in top.columns else top.rename({"1": "r1"}).with_columns(r2=pl.lit(0.0))
                r = r.join(top.select("a", margin=(pl.col("r1") - pl.col("r2").fill_null(0.0))), on="a", how="left")
                out.append(r.select("s1", "a", "rank", "score", "margin").with_columns(ch=pl.lit(ch)))
    return pl.concat(out)


def build_pool(sample, fwd, rev, s1, aux, edges):
    ids = sample.select(pl.col("entity_id").alias("s1"))
    fwd = fwd.join(ids, on="s1", how="semi").filter(pl.col("rank") <= KF)
    rev = rev.join(ids, on="s1", how="semi")
    f_w = fwd.group_by("s1", "a", "ch").agg(pl.col("rank").min(), pl.col("score").max()).pivot(
        on="ch", index=["s1", "a"], values=["rank", "score"], aggregate_function="first")
    r_w = rev.group_by("s1", "a", "ch").agg(pl.col("rank").min(), pl.col("score").max(), pl.col("margin").max()).pivot(
        on="ch", index=["s1", "a"], values=["rank", "score", "margin"], aggregate_function="first")
    r_w = r_w.rename({c: "rev_" + c for c in r_w.columns if c not in ("s1", "a")})
    P = f_w.join(r_w, on=["s1", "a"], how="full", coalesce=True)
    for ch in FWD:
        for col, fill in [(f"rank_{ch}", 99), (f"score_{ch}", 0.0)]:
            P = P.with_columns(pl.col(col).fill_null(fill)) if col in P.columns else P.with_columns(pl.lit(fill).alias(col))
    for ch in REV:
        for col, fill in [(f"rev_rank_{ch}", 9), (f"rev_score_{ch}", 0.0), (f"rev_margin_{ch}", 0.0)]:
            P = P.with_columns(pl.col(col).fill_null(fill)) if col in P.columns else P.with_columns(pl.lit(fill).alias(col))
    P = P.with_columns(
        n_fwd=sum((pl.col(f"rank_{ch}") < 99).cast(pl.Int8) for ch in FWD),
        n_rev=sum((pl.col(f"rev_rank_{ch}") < 9).cast(pl.Int8) for ch in REV),
        rev_top1=pl.max_horizontal([(pl.col(f"rev_rank_{ch}") == 1) for ch in REV]).cast(pl.Int8),
        best_fwd_rank=pl.min_horizontal([pl.col(f"rank_{ch}") for ch in FWD]),
    )
    # S1-level context: gap to the best score this S1 got in each forward channel
    for ch in ["name_norm", "addr_raw"]:
        P = P.with_columns((pl.col(f"score_{ch}") - pl.col(f"score_{ch}").max().over("s1")).alias(f"gap_{ch}"))
    P = P.with_columns(pool_size=pl.len().over("s1"))
    # attach texts + metadata
    P = (P.join(s1.select(pl.col("entity_id").alias("s1"), "country", n1="business_name", a1="business_address"), on="s1")
          .join(aux.select(pl.col("entity_id").alias("a"), "src", "native", "empty_addr", n2="business_name", a2="business_address"), on="a"))
    P = P.join(edges.with_columns(label=pl.lit(1, pl.Int8)), on=["s1", "a"], how="left").with_columns(pl.col("label").fill_null(0))
    return P


def _nums(s):
    return set(_NUM.findall(s))


def add_text_features(P):
    n1, n2, a1, a2 = (P[c].to_list() for c in ["n1", "n2", "a1", "a2"])
    nn1, nn2 = [v_norm(x) for x in n1], [v_norm(x) for x in n2]
    tn1, tn2 = [v_translit(x) for x in n1], [v_translit(x) for x in n2]
    sk1, sk2 = [v_skel(x) for x in n1], [v_skel(x) for x in n2]
    la1, la2 = [x.lower() for x in a1], [x.lower() for x in a2]
    kw = dict(workers=-1, dtype=np.float32)
    feats = {
        "nm_ratio": cpdist(nn1, nn2, scorer=fuzz.ratio, **kw),
        "nm_tset": cpdist(nn1, nn2, scorer=fuzz.token_set_ratio, **kw),
        "nm_partial": cpdist(nn1, nn2, scorer=fuzz.partial_ratio, **kw),
        "tr_tset": cpdist(tn1, tn2, scorer=fuzz.token_set_ratio, **kw),
        "sk_ratio": cpdist(sk1, sk2, scorer=fuzz.ratio, **kw),
        "ad_tset": cpdist(la1, la2, scorer=fuzz.token_set_ratio, **kw),
        "ad_partial": cpdist(la1, la2, scorer=fuzz.partial_ratio, **kw),
    }
    first = lambda s: (_NUM.search(s).group() if _NUM.search(s) else "")
    f1, f2 = [first(x) for x in a1], [first(x) for x in a2]
    num_eq = np.array([(x == y and x != "") for x, y in zip(f1, f2)], np.int8)
    num_miss = np.array([(x == "" or y == "") for x, y in zip(f1, f2)], np.int8)
    jac = []
    for x, y in zip(a1, a2):
        A, B = _nums(x), _nums(y)
        jac.append(len(A & B) / len(A | B) if A | B else -1.0)
    return P.with_columns(**{k: pl.Series(v) for k, v in feats.items()},
                          num_first_eq=pl.Series(num_eq), num_missing=pl.Series(num_miss), num_jaccard=pl.Series(np.array(jac, np.float32)),
                          len_ratio=(pl.col("n1").str.len_chars().cast(pl.Float32) / pl.col("n2").str.len_chars().clip(1)),
                          is_s3=(pl.col("src") == "S3").cast(pl.Int8), native_i=pl.col("native").cast(pl.Int8),
                          empty_addr_i=pl.col("empty_addr").cast(pl.Int8))


FEATURES = ([f"rank_{c}" for c in FWD] + [f"score_{c}" for c in FWD] + [f"rev_rank_{c}" for c in REV] + [f"rev_score_{c}" for c in REV]
            + [f"rev_margin_{c}" for c in REV] + ["n_fwd", "n_rev", "rev_top1", "best_fwd_rank", "gap_name_norm", "gap_addr_raw", "pool_size",
               "nm_ratio", "nm_tset", "nm_partial", "tr_tset", "sk_ratio", "ad_tset", "ad_partial", "num_first_eq", "num_missing",
               "num_jaccard", "len_ratio", "is_s3", "native_i", "empty_addr_i"])
