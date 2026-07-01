#!/usr/bin/env python3
"""
embed_esm2.py — generate mean-pooled ESM-2 embeddings aligned to dataset CSV row order.
H100 ONLY (needs GPU + model weights). Output: (N, D) .npy in EXACT CSV row order
(so it aligns with honest_eval.py, which indexes by row).

NOTE: P-SIGNAL-002X/003X may already have produced these embeddings. If a cached
(N,480)/(N,640) .npy exists AND is in this same row order, reuse it and skip this script.
If unsure, regenerate here to guarantee alignment.

Models:
  esm2_35m  -> facebook/esm2_t12_35M_UR50D   (D=480)
  esm2_150m -> facebook/esm2_t30_150M_UR50D  (D=640)
  esm2_650m -> facebook/esm2_t33_650M_UR50D  (D=1280)  [optional stretch]

Usage:
  python embed_esm2.py --data DATA.csv --model esm2_35m  --out esm2_t12_35m.npy
  python embed_esm2.py --data DATA.csv --model esm2_150m --out esm2_t30_150m.npy
"""
import argparse, csv, sys
import numpy as np

MODEL_MAP = {
    "esm2_35m":  ("facebook/esm2_t12_35M_UR50D", 480),
    "esm2_150m": ("facebook/esm2_t30_150M_UR50D", 640),
    "esm2_650m": ("facebook/esm2_t33_650M_UR50D", 1280),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, choices=list(MODEL_MAP))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=64)  # peptides are <=30 aa; 64 is safe
    ap.add_argument("--readout", choices=["mean", "max", "cls"], default="mean",
                    help="per-residue->sequence pooling. mean (default, original behaviour); "
                         "max (last-layer per-residue max over real tokens — informative for "
                         "short peptides); cls (BOS token last-hidden-state, ESM's seq token).")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModel

    model_id, expected_dim = MODEL_MAP[args.model]
    rows = list(csv.DictReader(open(args.data)))
    seqs = [r["sequence"] for r in rows]   # CSV row order == alignment contract
    print(f"[info] {len(seqs)} sequences | model={model_id}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("[warn] no CUDA; this is meant for H100.", file=sys.stderr)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    embs = np.zeros((len(seqs), expected_dim), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(seqs), args.batch_size):
            batch = seqs[i:i+args.batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                      max_length=args.max_len)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).last_hidden_state          # (B, L, D)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            if args.readout == "mean":
                # mean-pool over real (non-pad) tokens; BOS/EOS included (original behaviour)
                summed = (out * mask).sum(1)
                counts = mask.sum(1).clamp(min=1)
                pooled = summed / counts
            elif args.readout == "max":
                # max over real tokens; pad positions set to -inf so they never win
                neg = torch.finfo(out.dtype).min
                masked = out.masked_fill(mask == 0, neg)
                pooled = masked.max(dim=1).values
            elif args.readout == "cls":
                # ESM's sequence token is the BOS at position 0 of last_hidden_state
                pooled = out[:, 0, :]
            else:
                raise ValueError(args.readout)
            embs[i:i+len(batch)] = pooled.cpu().numpy()
            if (i // args.batch_size) % 20 == 0:
                print(f"  {i+len(batch)}/{len(seqs)}")
    if embs.shape[1] != expected_dim:
        print(f"[warn] dim {embs.shape[1]} != expected {expected_dim}", file=sys.stderr)
    np.save(args.out, embs)
    print(f"[done] wrote {args.out}  shape={embs.shape}")

if __name__ == "__main__":
    main()
