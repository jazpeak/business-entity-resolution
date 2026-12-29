"""Train or score the bge-reranker-v2-m3 cross-encoder (M014). Same interface as m004_missing_tag/train_score_fp32.py.

Differences from the mDeBERTa trainer: base model = bge-reranker-v2-m3 (Apache-2.0), fast tokenizer, max length 160, and the text
clean-up found by tokenizer_study.py (zero-width joiners removed, 'º' -> 'o'), applied in training and scoring alike.
Train: python train_score_bge.py train --parts train --data <parquet> --model <out dir>
Score: python train_score_bge.py score --parts A1a,A1b,holdoutB,dev --data <parquet> --model <dir> --out <parquet>
"""
import argparse, math, os, random
import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()

BASE = "/path/to/Entity/experiments/m014_bge/model_base"
MAXLEN = 160

def clean(s):
    return s.replace("‌", "").replace("‍", "").replace("º", "o")

class Pairs(Dataset):
    def __init__(self, df): self.d = df.to_dict(as_series=False)
    def __len__(self): return len(self.d["s1"])
    def __getitem__(self, i):
        return (clean(f"name: {self.d['name1'][i]} | address: {self.d['addr1'][i]}"), clean(f"name: {self.d['name2'][i]} | address: {self.d['addr2'][i]}"),
                self.d["label"][i], self.d["s1"][i], self.d["a"][i])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["train", "score"])
    ap.add_argument("--parts", required=True); ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out"); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--workers", type=int, default=8); args = ap.parse_args()
    torch.manual_seed(17); random.seed(17); np.random.seed(17)
    df = pl.scan_parquet(args.data).filter(pl.col("ce_part").is_in(args.parts.split(","))).select("s1", "a", "label", "name1", "addr1", "name2", "addr2").collect()
    src = BASE if args.mode == "train" else args.model
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=1, local_files_only=True, dtype=torch.float32).cuda()
    def collate(rows):
        x, y, lab, s1, a = zip(*rows)
        return tok(list(x), list(y), padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt"), torch.tensor(lab, dtype=torch.float32), s1, a
    loader = DataLoader(Pairs(df), batch_size=args.batch, shuffle=args.mode == "train", num_workers=args.workers, pin_memory=True,
                        collate_fn=collate, persistent_workers=args.workers > 0)
    if args.mode == "train":
        model.train(); steps = len(loader)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01); sch = get_linear_schedule_with_warmup(opt, max(1, steps // 20), steps)
        for step, (enc, y, _, _) in enumerate(loader):
            enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**enc).logits.squeeze(-1), y.cuda(non_blocking=True))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            if step % 250 == 0: print(step, steps, float(loss), flush=True)
        os.makedirs(args.model, exist_ok=True); model.save_pretrained(args.model); tok.save_pretrained(args.model)
    else:
        model.eval(); rows = []
        with torch.inference_mode():
            for step, (enc, _, s1, a) in enumerate(loader):
                enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(**enc).logits.squeeze(-1).float().cpu().numpy()
                rows.append(pl.DataFrame({"s1": s1, "a": a, "ce_logit": lg}))
                if step % 500 == 0: print(step, len(loader), flush=True)
        pl.concat(rows).write_parquet(args.out)

if __name__ == "__main__": main()
