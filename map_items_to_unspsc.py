# -*- coding: utf-8 -*-
# Semantic mapping of GOSI items to UNSPSC codes using a stronger model (multilingual-e5-large)

import os
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import torch

# ------------ CONFIG ------------

ITEMS_PATH  = r"C:\Users\mo_al\Downloads\DataCleaning&Standardizing\الأصناف_Item report.xlsx"
UNSPSC_PATH = r"C:\Users\mo_al\Downloads\DataCleaning&Standardizing\UNGM_UNSPSC_02-Nov-2025..xlsx"
OUTPUT_PATH = r"C:\Users\mo_al\Downloads\DataCleaning&Standardizing\gosi_items_with_unspsc_semantic_e5.xlsx"

TOP_K = 3                   # how many UNSPSC suggestions to keep
HIGH_CONF_THRESHOLD = 0.45  # similarity threshold considered "high confidence"

# Stronger multilingual model
MODEL_NAME = "intfloat/multilingual-e5-large"

# --------------------------------


def auto_load_items(path: str) -> pd.DataFrame:
    """
    Try several header rows to find one that looks like a real items header.
    """
    print("📥 Loading items file with auto-header detection...")
    candidate_headers = [0, 3, 4, 5, 6, 7]  # try a few likely rows

    last_df = None
    for h in candidate_headers:
        df = pd.read_excel(path, header=h, engine="openpyxl")
        last_df = df
        col_strs = [str(c) for c in df.columns]

        # Heuristic: look for something that looks like "item"/"الصنف" etc.
        if any("Item" in c for c in col_strs) or any("الصنف" in c for c in col_strs):
            print(f"✅ Using header row {h} (0-based). Columns:")
            print(col_strs)
            return df

    # Fallback: last attempt even if columns are still 'Unnamed'
    print("⚠️ Could not detect a nice header row; using last attempt.")
    print([str(c) for c in last_df.columns])
    return last_df


def load_data():
    print("📥 Loading Excel files...")

    items_raw = auto_load_items(ITEMS_PATH)
    unspsc_raw = pd.read_excel(UNSPSC_PATH, engine="openpyxl")

    print(f"\nItems shape:  {items_raw.shape}")
    print(f"UNSPSC shape: {unspsc_raw.shape}")

    print("\nItem columns:", list(items_raw.columns))
    print("UNSPSC columns:", list(unspsc_raw.columns))

    return items_raw, unspsc_raw


def prepare_items(items: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare item texts for embedding.
    We assume:
      - column 1 (index 1) is Item Description (Arabic)
      - last column is Category / Category Code
    based on your screenshots.
    """
    df = items.copy()

    if df.shape[1] < 2:
        raise ValueError("Items dataframe has too few columns to auto-detect description.")

    desc_col = df.columns[1]         # second column
    cat_col = df.columns[-1]         # last column (category)

    print(f"\n🧾 Assuming description column = '{desc_col}'")
    print(f"🧾 Assuming category column    = '{cat_col}' (used as extra context)")

    df[desc_col] = df[desc_col].fillna("").astype(str)
    df[cat_col] = df[cat_col].fillna("").astype(str)

    # Store original fields for preview
    df["__ItemDescription"] = df[desc_col]
    df["__ItemCategory"] = df[cat_col]

    # Combine description + category for richer context
    base_text = df[desc_col] + " " + df[cat_col]

    # E5 uses "query: " prefix for queries (items)
    df["full_item_text"] = "query: " + base_text

    return df


def prepare_unspsc(unspsc: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure UNSPSC dataframe has Code, English and Arabic titles,
    and build a combined label for semantic matching.
    """
    df = unspsc.copy()

    code_col = "Code"
    title_en_col = "Title English"
    title_ar_col = "Title Arabic"

    for col in [code_col, title_en_col, title_ar_col]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in UNSPSC file. "
                             f"Available columns: {list(df.columns)}")

    df[code_col] = df[code_col].astype(str)
    df[title_en_col] = df[title_en_col].fillna("").astype(str)
    df[title_ar_col] = df[title_ar_col].fillna("").astype(str)

    # Build a semantic label (doc/passages for E5)
    # E5 docs should be prefixed with "passage: "
    df["label_text"] = (
        "passage: " +
        df[code_col] + " - " +
        df[title_en_col] + " - " +
        df[title_ar_col]
    )

    # Optional: only 8-digit codes (commodity level). Comment out if you want all levels.
    df = df[df[code_col].str.len() == 8].reset_index(drop=True)

    print(f"\nUsing {len(df)} UNSPSC rows (commodity-level codes).")

    return df


def compute_embeddings(items_df: pd.DataFrame, unspsc_df: pd.DataFrame):
    print(f"\n🧠 Loading stronger multilingual embedding model '{MODEL_NAME}' ...")

    model = SentenceTransformer(MODEL_NAME)

    # Encode UNSPSC labels (documents/passages)
    print("🔢 Encoding UNSPSC labels...")
    unspsc_embeddings = model.encode(
        unspsc_df["label_text"].tolist(),
        batch_size=32,                # mE5-large is big; smaller batch to save RAM
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # Encode item descriptions (queries)
    print("🔢 Encoding item descriptions...")
    item_embeddings = model.encode(
        items_df["full_item_text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    return model, item_embeddings, unspsc_embeddings


def find_top_matches(items_df, unspsc_df, item_embeddings, unspsc_embeddings):
    print("\n📐 Computing cosine similarities and extracting top matches...")
    sim_matrix = util.cos_sim(item_embeddings, unspsc_embeddings)
    top_scores, top_indices = torch.topk(sim_matrix, k=TOP_K, dim=1)

    top_scores = top_scores.cpu().numpy()
    top_indices = top_indices.cpu().numpy()

    # Best match
    best_idx = top_indices[:, 0]
    best_sim = top_scores[:, 0]

    items_df = items_df.copy()

    code_col = "Code"
    title_en_col = "Title English"
    title_ar_col = "Title Arabic"

    items_df["Pred_UNSPSC_Code"]      = unspsc_df.iloc[best_idx][code_col].values
    items_df["Pred_UNSPSC_Title_EN"]  = unspsc_df.iloc[best_idx][title_en_col].values
    items_df["Pred_UNSPSC_Title_AR"]  = unspsc_df.iloc[best_idx][title_ar_col].values
    items_df["UNSPSC_Similarity"]     = best_sim

    # Alternative suggestions (Alt1, Alt2, ...)
    for k in range(1, TOP_K):
        idx_k = top_indices[:, k]
        sim_k = top_scores[:, k]
        items_df[f"Alt{k}_Code"]       = unspsc_df.iloc[idx_k][code_col].values
        items_df[f"Alt{k}_Title_EN"]   = unspsc_df.iloc[idx_k][title_en_col].values
        items_df[f"Alt{k}_Title_AR"]   = unspsc_df.iloc[idx_k][title_ar_col].values
        items_df[f"Alt{k}_Similarity"] = sim_k

    # High-confidence flag
    items_df["High_Confidence"] = items_df["UNSPSC_Similarity"] >= HIGH_CONF_THRESHOLD

    return items_df


def main():
    items_raw, unspsc_raw = load_data()

    items_df  = prepare_items(items_raw)
    unspsc_df = prepare_unspsc(unspsc_raw)

    print(f"\nUsing {len(items_df)} items and {len(unspsc_df)} UNSPSC labels for matching.")

    _, item_emb, unspsc_emb = compute_embeddings(items_df, unspsc_df)
    mapped = find_top_matches(items_df, unspsc_df, item_emb, unspsc_emb)

    # Save result
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    mapped.to_excel(OUTPUT_PATH, index=False)
    print(f"\n✅ Done. Results saved to:\n{OUTPUT_PATH}")

    # Quick preview
    preview_cols = ["__ItemDescription", "__ItemCategory",
                    "Pred_UNSPSC_Code", "Pred_UNSPSC_Title_AR",
                    "UNSPSC_Similarity", "High_Confidence"]
    preview_cols = [c for c in preview_cols if c in mapped.columns]
    print("\nSample of mapped rows:")
    print(mapped[preview_cols].head(10))


if __name__ == "__main__":
    main()
