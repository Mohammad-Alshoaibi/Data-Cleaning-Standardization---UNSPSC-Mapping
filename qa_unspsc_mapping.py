# -*- coding: utf-8 -*-
"""
Check overlap between Pred/Alt UNSPSC titles and flag strong clusters.

Input:
  gosi_items_with_unspsc_semantic_e5.xlsx

Output:
  items_with_title_overlap.xlsx
"""

import pandas as pd
import numpy as np
import re
import unicodedata

# ========= CONFIG =========

INPUT_PATH  = r"C:\Users\mo_al\Downloads\DataCleaning&Standardizing\gosi_items_with_unspsc_semantic_e5.xlsx"
OUTPUT_PATH = r"C:\Users\mo_al\Downloads\DataCleaning&Standardizing\items_with_title_overlap.xlsx"

ITEM_DESC_COL = "__ItemDescription"
PRED_TITLE_COL = "Pred_UNSPSC_Title_AR"
ALT1_TITLE_COL = "Alt1_Title_AR"
ALT2_TITLE_COL = "Alt2_Title_AR"

# How strong the overlap must be to consider titles "similar"
PAIR_OVERLAP_THRESHOLD = 0.20   # 20% Jaccard
CLUSTER_OVERLAP_THRESHOLD = 0.20
ITEM_CLUSTER_OVERLAP_THRESHOLD = 0.15


# ========= Arabic normalization & tokenization =========

ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u06D6-\u06ED]")

def normalize_arabic(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize("NFKC", text)
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ئ", "ي").replace("ؤ", "و")
    text = text.replace("ـ", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def token_set(text: str) -> set:
    text = normalize_arabic(text).lower()
    if not text:
        return set()
    tokens = [t for t in text.split() if len(t) > 1]
    return set(tokens)

def jaccard_overlap(a: str, b: str) -> float:
    sa = token_set(a)
    sb = token_set(b)
    if not sa or not sb:
        return np.nan
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union > 0 else np.nan


# ========= MAIN =========

def main():
    print("📥 Loading mapped file with UNSPSC titles...")
    df = pd.read_excel(INPUT_PATH)

    # Check required columns exist
    for col in [ITEM_DESC_COL, PRED_TITLE_COL]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in file. Available: {list(df.columns)}")

    # Alt columns might not exist (depending on your TOP_K)
    has_alt1 = ALT1_TITLE_COL in df.columns
    has_alt2 = ALT2_TITLE_COL in df.columns

    # Ensure string type and no NaN
    for col in [ITEM_DESC_COL, PRED_TITLE_COL, ALT1_TITLE_COL, ALT2_TITLE_COL]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    print("🔎 Computing pairwise overlaps between titles...")
    overlaps_pred_alt1 = []
    overlaps_pred_alt2 = []
    overlaps_alt1_alt2 = []
    cluster_overlaps   = []
    item_cluster_overlaps = []

    for _, row in df.iterrows():
        pred_title = row.get(PRED_TITLE_COL, "")
        alt1_title = row.get(ALT1_TITLE_COL, "") if has_alt1 else ""
        alt2_title = row.get(ALT2_TITLE_COL, "") if has_alt2 else ""
        item_desc  = row.get(ITEM_DESC_COL, "")

        # Pairwise overlaps
        o_p_a1 = jaccard_overlap(pred_title, alt1_title) if has_alt1 else np.nan
        o_p_a2 = jaccard_overlap(pred_title, alt2_title) if has_alt2 else np.nan
        o_a1_a2 = jaccard_overlap(alt1_title, alt2_title) if (has_alt1 and has_alt2) else np.nan

        overlaps_pred_alt1.append(o_p_a1)
        overlaps_pred_alt2.append(o_p_a2)
        overlaps_alt1_alt2.append(o_a1_a2)

        # Cluster union of tokens (Pred + Alt1 + Alt2)
        tokens_cluster = token_set(pred_title)
        if has_alt1:
            tokens_cluster |= token_set(alt1_title)
        if has_alt2:
            tokens_cluster |= token_set(alt2_title)

        if tokens_cluster:
            # Overlap between cluster and each title (how coherent the cluster is)
            cluster_text = " ".join(tokens_cluster)
            cluster_vs_pred = jaccard_overlap(cluster_text, pred_title)
            if has_alt1:
                cluster_vs_alt1 = jaccard_overlap(cluster_text, alt1_title)
            else:
                cluster_vs_alt1 = np.nan
            if has_alt2:
                cluster_vs_alt2 = jaccard_overlap(cluster_text, alt2_title)
            else:
                cluster_vs_alt2 = np.nan
            cluster_overlap = np.nanmax([cluster_vs_pred, cluster_vs_alt1, cluster_vs_alt2])
        else:
            cluster_overlap = np.nan

        cluster_overlaps.append(cluster_overlap)

        # Overlap between item description and cluster
        if tokens_cluster and item_desc:
            cluster_text = " ".join(tokens_cluster)
            oc = jaccard_overlap(item_desc, cluster_text)
        else:
            oc = np.nan
        item_cluster_overlaps.append(oc)

    df["Overlap_Pred_Alt1"] = overlaps_pred_alt1
    df["Overlap_Pred_Alt2"] = overlaps_pred_alt2
    df["Overlap_Alt1_Alt2"] = overlaps_alt1_alt2
    df["Title_Cluster_Overlap"] = cluster_overlaps
    df["Cluster_vs_Item_Overlap"] = item_cluster_overlaps

    # Strong cluster = at least two titles overlap reasonably OR cluster itself is coherent
    df["Title_Cluster_Strong"] = (
        ((df["Overlap_Pred_Alt1"] >= PAIR_OVERLAP_THRESHOLD) |
         (df["Overlap_Pred_Alt2"] >= PAIR_OVERLAP_THRESHOLD) |
         (df["Overlap_Alt1_Alt2"] >= PAIR_OVERLAP_THRESHOLD)) |
        (df["Title_Cluster_Overlap"] >= CLUSTER_OVERLAP_THRESHOLD)
    )

    # Strong alignment with item description?
    df["Cluster_Aligns_With_Item"] = df["Cluster_vs_Item_Overlap"] >= ITEM_CLUSTER_OVERLAP_THRESHOLD

    print("\nSummary:")
    print("Rows with Title_Cluster_Strong:", df["Title_Cluster_Strong"].sum())
    print("Rows with Cluster_Aligns_With_Item:", df["Cluster_Aligns_With_Item"].sum())

    print(f"\n💾 Saving results with overlap metrics to:\n{OUTPUT_PATH}")
    df.to_excel(OUTPUT_PATH, index=False)
    print("✅ Done.")


if __name__ == "__main__":
    main()
