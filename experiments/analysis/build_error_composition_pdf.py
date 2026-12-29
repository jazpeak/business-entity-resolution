"""Error composition of M006 (best model, holdoutB) -> PDF report for teammates.

Inputs: experiments/m006_combined/artifacts/{fn,fp,per_s1}_holdoutB_m006.parquet (produced by analyze_m006.py).
Every missed match (FN) and wrong match (FP) is categorised by pipeline stage and by record condition
(empty address, name similarity, address similarity, house number), and each group's F0.5 cost is measured
by recomputing holdoutB macro F0.5 with only that group fixed.
"""
import re, sys
import numpy as np
import polars as pl
from anyascii import anyascii
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, "/path/to/Entity/experiments/common")
from erdata import load  # noqa: E402
from b001_lib import v_norm, v_translit  # noqa: E402

M6 = "/path/to/Entity/experiments/m006_combined/artifacts"
OUT = "/path/to/Entity/reports/M006_error_composition_2026-09-27.pdf"
FN = pl.read_parquet(f"{M6}/fn_holdoutB_m006.parquet")
FP = pl.read_parquet(f"{M6}/fp_holdoutB_m006.parquet")
PER = pl.read_parquet(f"{M6}/per_s1_holdoutB_m006.parquet")
s1, aux, edges, split = load()
N_S1, BASE = PER.height, PER["f"].mean()
TRUE_EDGES = int(PER["card"].sum()); PRED = int(PER["k"].sum())

# ------------------------------------------------------------------ record conditions for every error row
_DIG = re.compile(r"\d+")
def first_num(s): m = _DIG.search(s or ""); return (m.group().lstrip("0") or "0") if m else ""  # 0017 == 17 (padding noise)
def conditions(df):
    n1, n2 = [v_translit(x) for x in df["n1"].to_list()], [v_translit(x) for x in df["n2"].to_list()]
    a1, a2 = [x.lower() for x in df["a1"].to_list()], [x.lower() for x in df["a2"].to_list()]
    ns = cpdist(n1, n2, scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
    ad = cpdist(a1, a2, scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
    h1, h2 = [first_num(x) for x in a1], [first_num(x) for x in a2]
    hn = ["missing" if not x or not y else ("equal" if x == y else "conflict") for x, y in zip(h1, h2)]
    return df.with_columns(name_sim=pl.Series(ns), addr_sim=pl.Series(ad), hn=pl.Series(hn))
FN, FP = conditions(FN), conditions(FP)

# same-name twins: number of S1 in the country sharing the owner's normalized name
S1n = s1.select(pl.col("entity_id").alias("s1"), "country", "business_name").with_columns(nn=pl.col("business_name").map_elements(v_norm, return_dtype=pl.Utf8))
fan = S1n.group_by("country", "nn").agg(same=pl.len())
FN = FN.join(S1n.join(fan, on=["country", "nn"]).select("s1", "same"), on="s1", how="left")

def fn_cat(r):
    if r["empty_addr"]:
        return "E1 empty address, name shared by 2+ S1 (unresolvable)" if r["same"] > 1 else "E2 empty address, unique name"
    if r["name_sim"] < 50: return "A1 alias / unrelated name (name sim < 50)"
    if r["hn"] == "conflict": return "A2 house number differs (after removing zero padding)"
    if r["hn"] == "missing": return "A3 house number missing on one side"
    if r["name_sim"] < 80 or r["addr_sim"] < 60: return "A4 name or address heavily changed"
    return "A5 near-identical name and address (model / competition error)"
FN = FN.with_columns(cat=pl.Series([fn_cat(r) for r in FN.select("empty_addr", "same", "name_sim", "hn", "addr_sim").iter_rows(named=True)]))

def fp_cat(r):
    if r["empty_addr"]:
        return "P1 empty-address record, similar name" if r["name_sim"] >= 70 else "P2 empty-address record, weak name"
    if r["name_sim"] >= 85 and r["hn"] == "conflict": return "P3 same name, same street, different house number"
    if r["name_sim"] >= 85 and r["addr_sim"] < 60: return "P4 same name, different address"
    if r["name_sim"] >= 85: return "P5 same name, similar address (look-alike twin)"
    if r["addr_sim"] >= 80: return "P6 same address, different name (co-located business / alias)"
    return "P7 other"
FP = FP.with_columns(cat=pl.Series([fp_cat(r) for r in FP.select("empty_addr", "name_sim", "hn", "addr_sim").iter_rows(named=True)]))

# ------------------------------------------------------------------ gain if a group were fixed (exact recompute of macro F0.5)
def f05(df):
    return df.with_columns(f=pl.when((pl.col("card") == 0) & (pl.col("k") == 0)).then(1.0).when(pl.col("t") == 0).then(0.0)
        .otherwise(1.25 * pl.col("t") / (1.25 * pl.col("t") + 0.25 * (pl.col("card") - pl.col("t")) + (pl.col("k") - pl.col("t")))))["f"].mean()
def gain_fn(sub):
    d = sub.group_by("s1").agg(d=pl.len())
    return f05(PER.join(d, on="s1", how="left").with_columns(pl.col("d").fill_null(0)).with_columns(t=pl.col("t") + pl.col("d"), k=pl.col("k") + pl.col("d"))) - BASE
def gain_fp(sub):
    d = sub.group_by("s1").agg(d=pl.len())
    return f05(PER.join(d, on="s1", how="left").with_columns(pl.col("d").fill_null(0)).with_columns(k=pl.col("k") - pl.col("d"))) - BASE
def comp(df, col, gain):
    rows = []
    for v in sorted(df[col].unique().to_list()):
        sub = df.filter(pl.col(col) == v)
        rows.append([str(v), f"{sub.height:,}", f"{sub.height / df.height * 100:.1f}%", f"+{gain(sub):.4f}"])
    return rows

# ------------------------------------------------------------------ PDF
ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
P = ParagraphStyle("p", parent=ss["Normal"], fontSize=9, leading=12, spaceAfter=4)
SMALL = ParagraphStyle("s", parent=ss["Normal"], fontSize=7.2, leading=9)
def tbl(header, rows, widths, font=8):
    data = [[Paragraph(f"<b>{h}</b>", ParagraphStyle("th", fontSize=font, leading=font + 2)) for h in header]]
    data += [[Paragraph(str(c), ParagraphStyle("td", fontSize=font, leading=font + 2)) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EDF3")), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B8C2CC")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FB")])]))
    return t
disp = lambda s: anyascii(s or "")[:60]
def examples(df, cat, n=5, seed=1):
    sub = df.filter(pl.col("cat") == cat)
    sub = sub.sample(min(n, sub.height), seed=seed)
    return [[disp(r["n1"]), disp(r["a1"]), disp(r["n2"]), disp(r["a2"]) or "(empty)", f"{r['pf']:.2f}" if r["pf"] is not None else "-"]
            for r in sub.iter_rows(named=True)]

story = []
story.append(Paragraph("M006 validation errors: what the misses and false matches are made of", H1))
story.append(Paragraph(f"Model: M006 = mDeBERTa cross-encoder with [MISSING] tag + fusion with engineered features, one-owner decoding (tau 0.7, delta 0.2). "
                       f"Validation: frozen holdoutB ({N_S1:,} train S1 never used for training or tuning), full-density indexes, all 2.2M train S1 competing in decoding. "
                       f"Names/addresses in examples are transliterated to Latin script for display. Date: 2026-09-27.", P))
story.append(tbl(["Metric", "Value"], [
    ["holdoutB macro F0.5", f"{BASE:.5f} (M002 0.98568, M001 0.97152)"],
    ["True (S1, aux) matches / predicted matches", f"{TRUE_EDGES:,} / {PRED:,}"],
    ["Missed matches (FN)", f"{FN.height:,} = {FN.height / TRUE_EDGES:.2%} of true matches; fixing all: +{gain_fn(FN):.4f}"],
    ["Wrong matches (FP)", f"{FP.height:,} = {FP.height / PRED:.2%} of predictions; fixing all: +{gain_fp(FP):.4f}"],
    ["Largest single cause", f"empty-address records: {FN.filter(pl.col('empty_addr')).height:,} FN, fixing them: +{gain_fn(FN.filter(pl.col('empty_addr'))):.4f}"],
], [6, 12]))
story.append(Paragraph("<b>How to read 'gain if fixed':</b> holdoutB macro F0.5 recomputed with only that group corrected (missed matches found, or wrong matches removed). "
                       "Groups overlap across tables but not within one table.", P))

story.append(Paragraph("1. Missed matches by cause (record condition)", H2))
story.append(tbl(["Cause", "Missed", "Share of misses", "Gain if fixed"], comp(FN, "cat", gain_fn), [10.5, 2.3, 2.8, 2.6]))
story.append(Paragraph("E1 is not recoverable: the record has only a name and 2+ S1 in the country have exactly that name; a dev-set test showed the owner's other "
                       "records are no more similar than the twin's (51-55% win rate, coin flip = 50%). Abstaining is the F0.5-optimal behaviour there. "
                       "E2 and A1-A5 are the recoverable part.", P))

story.append(Paragraph("2. Missed matches by pipeline stage", H2))
story.append(tbl(["Stage where the true match was lost", "Missed", "Share", "Gain if fixed"], comp(FN, "stage", gain_fn), [10.5, 2.3, 2.8, 2.6]))
st_cat = FN.group_by("stage", "cat").len().sort("stage", "len", descending=[False, True])
story.append(Spacer(1, 4))
story.append(tbl(["Stage", "Cause", "Missed"], [[a, b, f"{c:,}"] for a, b, c in st_cat.iter_rows()], [6.5, 9.5, 2.2], font=7.5))

story.append(PageBreak())
story.append(Paragraph("3. Missed matches by record slice", H2))
def slice_rows(col, label_map=None):
    tot_true = None
    return comp(FN.with_columns(pl.col(col).cast(pl.Utf8)), col, gain_fn)
for col, title in [("country", "Country"), ("src", "Source"), ("native", "Indic-script aux name"), ("empty_addr", "Aux address empty")]:
    story.append(Paragraph(title, ParagraphStyle("h3", parent=P, fontName="Helvetica-Bold")))
    story.append(tbl([title, "Missed", "Share of misses", "Gain if fixed"], slice_rows(col), [10.5, 2.3, 2.8, 2.6]))
story.append(Paragraph("House-number state (misses where the aux record has an address)", ParagraphStyle("h3", parent=P, fontName="Helvetica-Bold")))
story.append(tbl(["House-number state", "Missed", "Share of these misses", "Gain if fixed"], comp(FN.filter(~pl.col("empty_addr")), "hn", gain_fn), [10.5, 2.3, 2.8, 2.6]))
fn_card = FN.with_columns(cb=pl.col("card").clip(1, 6).cast(pl.Utf8).replace("6", "6+")).group_by("cb").agg(n=pl.len()).sort("cb")
per_card = PER.with_columns(cb=pl.col("card").clip(0, 6).cast(pl.Utf8).replace("6", "6+")).group_by("cb").agg(s1=pl.len(), f=pl.col("f").mean()).sort("cb")
story.append(Paragraph("By S1 true-match cardinality", ParagraphStyle("h3", parent=P, fontName="Helvetica-Bold")))
story.append(tbl(["True matches per S1", "S1", "Macro F0.5", "Missed matches"], [[a, f"{b:,}", f"{c:.4f}", f"{dict(fn_card.iter_rows()).get(a, 0):,}"] for a, b, c in per_card.iter_rows()], [4.5, 3, 3, 3]))

story.append(PageBreak())
story.append(Paragraph("4. Wrong matches (false positives)", H2))
story.append(tbl(["Wrong-match type", "Count", "Share of FP", "Gain if removed"], comp(FP, "cat", gain_fp), [10.5, 2.3, 2.8, 2.6]))
story.append(Spacer(1, 4))
story.append(tbl(["Owner of the wrongly matched record", "Count", "Share of FP", "Gain if removed"], comp(FP, "stage", gain_fp), [10.5, 2.3, 2.8, 2.6]))
story.append(Spacer(1, 4))
story.append(tbl(["House-number state (FP with an aux address)", "Count", "Share", "Gain if removed"], comp(FP.filter(~pl.col("empty_addr")), "hn", gain_fp), [10.5, 2.3, 2.8, 2.6]))
sing = FP.filter(pl.col("card") == 0)
story.append(Paragraph(f"Wrong matches given to true singletons (each costs that S1 its full 1.0): {sing.height:,}. "
                       f"Median fused score of wrong matches: {FP['pf'].median():.2f}; median name similarity {FP['name_sim'].median():.0f}, address similarity {FP['addr_sim'].median():.0f}. "
                       "P3-P5 are the generator's deliberate look-alikes: records copied from a real S1 with one field changed that belong to no S1 (FP1) or to a same-name twin (FP2).", P))

story.append(PageBreak())
story.append(Paragraph("5. Examples (S1 record | aux record | fused score)", H2))
ex_head = ["S1 name", "S1 address", "Aux name", "Aux address", "Score"]
W = [4.2, 7.0, 4.2, 7.0, 1.2]
for cat in sorted(FN["cat"].unique().to_list()):
    story.append(Paragraph(f"Missed - {cat}", ParagraphStyle("h3", parent=P, fontName="Helvetica-Bold")))
    story.append(tbl(ex_head, examples(FN, cat), W, font=7))
for cat in sorted(FP["cat"].unique().to_list()):
    story.append(Paragraph(f"Wrong match - {cat}", ParagraphStyle("h3", parent=P, fontName="Helvetica-Bold")))
    story.append(tbl(ex_head, examples(FP, cat), W, font=7))

story.append(PageBreak())
story.append(Paragraph("6. What this suggests", H2))
top_fn = sorted([(c, gain_fn(FN.filter(pl.col("cat") == c))) for c in FN["cat"].unique().to_list() if not c.startswith("E1")], key=lambda x: -x[1])
lines = [f"{c}: +{g:.4f}" for c, g in top_fn]
story.append(Paragraph("Recoverable missed-match groups (E1 excluded), largest first: " + "; ".join(lines) + ".", P))
for t in [
    "Empty-address records with a unique name (E2) are the largest recoverable group; they need a stronger name signal (wider cross-encoder shortlist, "
    "name-only matching), since fusion features barely move them.",
    "A1 alias misses are mostly invented brand names (e.g. 'Ectonex', 'Pyranextavoio') at the S1's exact address: only the address can link them, "
    "so an address-only retrieval channel plus an address-agreement feature is the lever there.",
    "Matches lost because they never reach the cross-encoder (outside top-5) or the blocker (alias names at the same address) call for a wider shortlist "
    "and an exact-address retrieval channel.",
    "Wrong matches are dominated by look-alike records that belong to no S1 and differ in one field (house number or address); house-number and "
    "competition features already cut them by 31% versus M002 (3,924 to 2,700).",
    "Entities with 6+ true matches lose the most matches (they are the most varied clusters); singletons are handled well (0.992).",
]:
    story.append(Paragraph("- " + t, P))
story.append(Paragraph("Artifacts (server /path/to/Entity/experiments/): m006_combined/analyze_m006.py, m006_combined/artifacts/fn_holdoutB_m006.parquet, "
                       "fp_holdoutB_m006.parquet; this report: reports/build_error_composition_pdf.py.", SMALL))

doc = SimpleDocTemplate(OUT, pagesize=landscape(A4), leftMargin=1.4 * cm, rightMargin=1.4 * cm, topMargin=1.2 * cm, bottomMargin=1.2 * cm,
                        title="M006 validation error composition", author="Entity team")
doc.build(story)
print("wrote", OUT)
print(FN.group_by("cat").len().sort("len", descending=True)); print(FP.group_by("cat").len().sort("len", descending=True))
