import argparse
import re
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer


# -----------------------------
# Text normalization (EN+AR)
# -----------------------------
AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"

def normalize_ar(s: str) -> str:
    s = AR_DIACRITICS.sub("", s)
    s = s.replace(TATWEEL, "")
    # normalize alef forms, yaa, taa marbuta
    s = (s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
           .replace("ى", "ي").replace("ة", "ه"))
    return s

def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.strip().lower()
    s = normalize_ar(s)
    # keep letters/numbers/spaces (both Arabic & Latin)
    s = re.sub(r"[^\w\s\u0600-\u06FF]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# -----------------------------
# Embedding helpers
# -----------------------------
def embed_texts(model, texts, batch_size=128):
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return emb.astype(np.float32)

def topk_cosine(query_emb, matrix_emb, k=10):
    # both normalized => cosine = dot product
    scores = matrix_emb @ query_emb
    if k >= len(scores):
        idx = np.argsort(-scores)
    else:
        idx = np.argpartition(-scores, k)[:k]
        idx = idx[np.argsort(-scores[idx])]
    return idx, scores[idx]


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unspsc_chain", required=True, help="UNGM_UNSPSC_with_parent_chain.xlsx")
    ap.add_argument("--items", required=True, help="Stakeholder items Excel")
    ap.add_argument("--item_col", required=True, help="Column name for item text (e.g., 'Item Name')")
    ap.add_argument("--out", required=True, help="Output Excel path")

    ap.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2",
                    help="SentenceTransformer model name")
    ap.add_argument("--top_segments", type=int, default=2, help="How many L0 branches to keep")
    ap.add_argument("--topk", type=int, default=5, help="How many suggestions per item")
    ap.add_argument("--w_sem", type=float, default=0.80, help="Weight for semantic score")
    ap.add_argument("--w_lex", type=float, default=0.20, help="Weight for lexical score")
    ap.add_argument("--min_accept", type=float, default=0.60, help="Below this => flag for review")
    args = ap.parse_args()

    # ---- Load UNSPSC chain file (your generated output)
    u = pd.read_excel(args.unspsc_chain, dtype=object)
    u.columns = [c.strip() for c in u.columns]

    # These should exist from your chain script; adjust if needed:
    needed = ["Code", "Title English", "Title Arabic", "Breadcrumb EN", "Breadcrumb AR", "L0 Key", "Level"]
    missing = [c for c in needed if c not in u.columns]
    if missing:
        raise SystemExit(f"Missing columns in UNSPSC chain file: {missing}\nFound: {list(u.columns)}")

    # Keep only rows that are "mappable codes"
    # (If your file includes non-code hierarchy rows, this keeps real codes)
    u["Code"] = u["Code"].fillna("").astype(str).str.strip()
    codes = u[u["Code"] != ""].copy()

    # Build search text (the KEY trick)
    codes["text_en"] = (codes["Title English"].fillna("").astype(str) + " | " +
                        codes["Breadcrumb EN"].fillna("").astype(str))
    codes["text_ar"] = (codes["Title Arabic"].fillna("").astype(str) + " | " +
                        codes["Breadcrumb AR"].fillna("").astype(str))
    codes["text_all"] = (codes["text_en"] + " || " + codes["text_ar"]).map(normalize_text)

    # Segments table (L0 branch)
    seg = (codes[["L0 Key"]]
           .dropna()
           .astype(str)
           .drop_duplicates()
           .copy())
    # Pull any L0 EN/AR columns if you have them; else fallback to first breadcrumb token
    if "L0 EN" in u.columns and "L0 AR" in u.columns:
        l0_map = (u[["L0 Key", "L0 EN", "L0 AR"]]
                  .dropna(subset=["L0 Key"])
                  .drop_duplicates("L0 Key"))
        seg = seg.merge(l0_map, on="L0 Key", how="left")
        seg["seg_text"] = (seg["L0 EN"].fillna("").astype(str) + " | " + seg["L0 AR"].fillna("").astype(str)).map(normalize_text)
    else:
        seg["seg_text"] = seg["L0 Key"].map(normalize_text)

    # ---- Load items
    items = pd.read_excel(args.items, dtype=object)
    items.columns = [c.strip() for c in items.columns]
    if args.item_col not in items.columns:
        raise SystemExit(f"Item column '{args.item_col}' not found. Found: {list(items.columns)}")

    items["_item_raw"] = items[args.item_col].fillna("").astype(str)
    items["_item_norm"] = items["_item_raw"].map(normalize_text)

    # ---- Load model + build embeddings
    model = SentenceTransformer(args.model)

    seg_emb = embed_texts(model, seg["seg_text"].fillna("").tolist())
    code_emb = embed_texts(model, codes["text_all"].fillna("").tolist())

    # For fast filtering later:
    codes = codes.reset_index(drop=True)
    seg = seg.reset_index(drop=True)

    # Precompute: segment -> list of code row indexes
    seg_to_code_idx = {}
    for i, l0 in enumerate(seg["L0 Key"].fillna("").astype(str).tolist()):
        seg_to_code_idx[l0] = []

    for ci, l0 in enumerate(codes["L0 Key"].fillna("").astype(str).tolist()):
        if l0 in seg_to_code_idx:
            seg_to_code_idx[l0].append(ci)

    # ---- Map each item
    out_rows = []
    for r in items.to_dict("records"):
        item_raw = r.get("_item_raw", "")
        item_norm = r.get("_item_norm", "")

        if not item_norm:
            out_rows.append({"Item": item_raw, "Status": "EMPTY_ITEM"})
            continue

        q = embed_texts(model, [item_norm])[0]

        # Stage A: pick top segments
        seg_idx, seg_scores = topk_cosine(q, seg_emb, k=max(args.top_segments, 1))
        chosen_l0 = seg.loc[seg_idx, "L0 Key"].astype(str).tolist()

        # Collect candidate codes from chosen segments
        candidate_idx = []
        for l0 in chosen_l0:
            candidate_idx.extend(seg_to_code_idx.get(l0, []))

        candidate_idx = sorted(set(candidate_idx))
        if not candidate_idx:
            # fallback: search across all codes
            candidate_idx = list(range(len(codes)))

        cand_emb = code_emb[candidate_idx]

        # Stage B: semantic top-k in the branch
        k = min(args.topk, len(candidate_idx))
        best_local_idx, sem_scores = topk_cosine(q, cand_emb, k=k)

        for rank_pos, (local_i, sem) in enumerate(zip(best_local_idx, sem_scores), start=1):
            global_i = candidate_idx[local_i]
            row = codes.iloc[global_i]

            # Lexical score (helps when item contains exact words)
            lex = fuzz.token_set_ratio(item_norm, normalize_text(row["Title English"])) / 100.0
            # Combine
            final = args.w_sem * float(sem) + args.w_lex * float(lex)

            out_rows.append({
                "Item": item_raw,
                "Item_norm": item_norm,
                "Rank": rank_pos,
                "FinalScore": round(final, 4),
                "SemanticScore": round(float(sem), 4),
                "LexScore": round(float(lex), 4),
                "Code": row["Code"],
                "Title English": row["Title English"],
                "Title Arabic": row["Title Arabic"],
                "Breadcrumb EN": row["Breadcrumb EN"],
                "Breadcrumb AR": row["Breadcrumb AR"],
                "L0 Key": row["L0 Key"],
                "Level": row["Level"],
                "ChosenSegments": ", ".join(chosen_l0),
                "Decision": "ACCEPT" if final >= args.min_accept and rank_pos == 1 else "REVIEW"
            })

    out_df = pd.DataFrame(out_rows)
    out_df.to_excel(args.out, index=False)
    print(f"✅ Wrote mapping output: {args.out}")


if __name__ == "__main__":
    main()
