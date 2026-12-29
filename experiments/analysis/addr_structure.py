import polars as pl
D="/path/to/Entity/student_resource/dataset"
rd=lambda p: pl.read_csv(p,separator="\t",quote_char=None,infer_schema=False).fill_null("")
for split in ["train","test"]:
    for s in ["source1","source2","source3"]:
        df=rd(f"{D}/{split}/{split}_{s}.tsv")
        out=df.group_by("country").agg(
            n=pl.len(),
            us_zip5=(pl.col("business_address").str.contains(r"\b\d{5}(-\d{4})?\b").mean()*100).round(1),
            pin6=(pl.col("business_address").str.contains(r"\b\d{3}\s?\d{3}\b").mean()*100).round(1),
            any_digit=(pl.col("business_address").str.contains(r"\d").mean()*100).round(1),
            n_parts=pl.col("business_address").str.split(", ").list.len().mean().round(2),
        ).sort("country")
        print(split,s); print(out)
print(rd(f"{D}/test/test_source1.tsv").filter(pl.col("country")=="France").sample(8,seed=3)["business_address"].to_list())
print(rd(f"{D}/train/train_source1.tsv").filter(pl.col("country")=="India").sample(8,seed=3)["business_address"].to_list())
