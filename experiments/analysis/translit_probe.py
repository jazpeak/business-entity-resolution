import polars as pl, re, random
from anyascii import anyascii
D="/path/to/Entity/student_resource/dataset"
rd=lambda p: pl.read_csv(p,separator="\t",quote_char=None,infer_schema=False)
s1=rd(f"{D}/train/train_source1.tsv"); aux=pl.concat([rd(f"{D}/train/train_source2.tsv"),rd(f"{D}/train/train_source3.tsv")]).fill_null("")
gt=rd(f"{D}/train/train_ground_truth.tsv").fill_null("")
NL=r"[^\p{Latin}\p{Common}\p{Inherited}\s]"
# address: where does the native script appear?
ia=aux.filter((pl.col("country")=="India")&pl.col("business_address").str.contains(NL))
parts=ia["business_address"].str.split(", ")
nl_parts=parts.list.eval(pl.element().str.contains(NL).cast(pl.Int32)).list.sum()
last_only=(parts.list.last().str.contains(NL)) & (nl_parts==1)
print(f"India aux addresses with native script: {ia.height:,}; native script ONLY in last comma-part (state): {last_only.mean()*100:.1f}%")
print("sample non-last:", ia.filter(~last_only).sample(4,seed=1)["business_address"].to_list())
for df,n in [(s1,"S1"),(aux,"S2+S3")]:
    print(f"literal '<NULL>' in address {n}: {df['business_address'].fill_null('').str.contains('<NULL>',literal=True).mean()*100:.2f}%")
# phonetic skeleton test on non-Latin positive names
E=(gt.with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids").filter(pl.col("matched_entity_ids")!="")
   .join(s1.select(pl.col("entity_id").alias("source1_entity_id"),pl.col("business_name").alias("n1")),on="source1_entity_id")
   .join(aux.select(pl.col("entity_id").alias("matched_entity_ids"),pl.col("business_name").alias("n2")),on="matched_entity_ids"))
E=E.filter(pl.col("n2").str.contains(NL)).sample(20000,seed=0)
def skel(s):
    s=anyascii(s).lower()
    s=re.sub(r"[^a-z0-9 ]"," ",s)
    s=s.replace("ph","f").replace("w","v").replace("z","j").replace("q","k").replace("c","k").replace("x","ks")
    s=re.sub(r"m(?=[bcdfghjklmnpqrstvwxyz])","n",s)  # anusvara -> n
    s=re.sub(r"(.)\1+",r"\1",s)                      # collapse doubles
    s=re.sub(r"\B[aeiouy]","",s)                      # drop non-initial vowels
    return " ".join(s.split())
def grams(s,n=3):
    s=" "+" ".join(s.lower().split())+" "; return {s[i:i+n] for i in range(max(1,len(s)-n+1))}
def jac(a,b):
    A,B=grams(a),grams(b); return len(A&B)/len(A|B) if A|B else 0
n1=E["n1"].to_list(); n2=E["n2"].to_list(); sh=n2[:]; random.Random(1).shuffle(sh)
import statistics as st
for lab,f in [("anyascii",lambda a,b: jac(a,anyascii(b))),("skeleton both sides",lambda a,b: jac(skel(a),skel(b)))]:
    pos=[f(a,b) for a,b in zip(n1,n2)]; neg=[f(a,b) for a,b in zip(n1,sh)]
    # rank-based separability: AUC
    import numpy as np; p=np.array(pos); q=np.array(neg)
    auc=(p[:,None]>q[None,:2000]).mean()
    print(f"{lab:22} pos median {st.median(pos):.3f} | neg median {st.median(neg):.3f} | AUC {auc:.3f}")
for a,b in list(zip(n1,n2))[:5]: print("  ",skel(a),"|",skel(b))
