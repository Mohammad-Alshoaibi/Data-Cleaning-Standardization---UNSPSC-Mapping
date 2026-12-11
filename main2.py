

import os
import re
import unicodedata
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util

# ---------------- CONFIG ----------------

BASE_DIR = r"C:\Users\mo_al\Downloads\DataCleaning&Standardizing"

ITEMS_PATH   = os.path.join(BASE_DIR, "الأصناف_Item report.xlsx")
UNSPSC_PATH  = os.path.join(BASE_DIR, "UNGM_UNSPSC_02-Nov-2025.xlsx")
OUTPUT_PATH  = os.path.join(BASE_DIR, "gosi_items_with_unspsc_semantic_fullcontext.xlsx")

MODEL_NAME = "intfloat/multilingual-e5-large"  # strong multilingual embedding model
TOP_K = 3                                      # how many UNSPSC candidates per item
HIGH_CONF_THRESHOLD = 0.60                    # high-confidence threshold for similarity


# ---------------- Arabic normalization ----------------

ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u06D6-\u06ED]")

def normalize_arabic(text: str) -> str:
    """Normalize Arabic text: remove diacritics, unify characters, clean spaces."""
    if not isinstance(text, str):
        text = str(text)

    text = unicodedata.normalize("NFKC", text)
    text = ARABIC_DIACRITICS.sub("", text)

    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ئ", "ي").replace("ؤ", "و")
    text = text.replace("ـ", "")

    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------- Domain enrichment (optional but helpful) ----------------

def enrich_item_text(base_text: str) -> str:
    """
    Add domain-specific synonyms to item text so the model has more hints.
    This is applied AFTER we build a full "field: value" text.
    """
    norm = normalize_arabic(base_text)
    extra: List[str] = []

    # IT hardware / computers
    if any(word in norm for word in ["حاسب", "حاسوب", "كمبيوتر", "لابتوب", "لاب توب"]):
        extra.append("اجهزة حاسب حاسوب كمبيوتر جهاز كمبيوتر جهاز حاسب الي")

    # Printers / copiers / MFD
    if any(word in norm for word in ["طابعة", "برنتر", "تصوير", "الة تصوير", "ماكينة تصوير"]):
        extra.append("طابعات الات تصوير طابعة ليزر طابعة نافثة حبر جهاز تصوير مستندات")

    # Furniture
    if any(word in norm for word in ["كرسي", "كراسي", "مكتب", "طاولة", "دولاب", "خزانة"]):
        extra.append("اثاث مكتبي كراسي مكاتب طاولات مكاتب دواليب مكاتب")

    # Stationery
    if any(word in norm for word in ["قلم", "اقلام", "ورق", "ورقة", "ملف", "ملفات", "دفتر", "دفاتر"]):
        extra.append("قرطاسية مستلزمات مكتبية اوراق اقلام ملفات")

    # Cleaning
    if any(word in norm for word in ["منظف", "منظفات", "مناديل", "كلور", "مطهر"]):
        extra.append("مواد نظافة ادوات تنظيف منظفات صحية")

    # Safety / PPE
    if any(word in norm for word in ["خوذة", "قبعة", "ستر", "سترة", "سلامة", "كمامة", "قفازات"]):
        extra.append("معدات سلامة معدات حماية شخصية ملابس سلامة معدات امن صناعي")

    if extra:
        return base_text + " " + " ".join(extra)
    return base_text


# Extra Arabic synonyms for selected UNSPSC codes (extend over time)
EXTRA_UNSPSC_KEYWORDS_AR: Dict[str, str] = {
    "43211503": "حاسب محمول كمبيوتر محمول لابتوب جهاز لابتوب حواسيب محمولة",
    "43211507": "حاسب مكتبي كمبيوتر مكتبي ديسكتوب حواسيب مكتبية",
    "43212105": "طابعة ليزر طابعات ليزر برنتر ليزر",
    "43212106": "طابعة نافثة حبر طابعات حبر برنتر حبر",
    "56101504": "كرسي مكتب كرسي دوار كراسي مكاتب كرسي موظف",
    "56101703": "مكتب عمل مكاتب موظفين طاولة مكتب",
    "44121701": "ورق تصوير ورق طباعة اوراق a4 ورق a4",
    "47131600": "منظفات مواد نظافة منظف ارضيات مطهر منظفات صحية",
    "46181504": "خوذة سلامة خوذ حماية خوذة راس",
    "46181516": "سترة عاكسة ستر سلامة بدلة سلامة",
    "40142300": "مواسير انابيب سباكة وصلات انابيب",
}


# ---------------- Category → UNSPSC prefix rules (same idea as before) ----------------

INTERNAL_CATEGORY_SEGMENTS = {
    "قرطاسية": ["44", "4410", "4412"],
    "مواد مكتبية": ["44", "4410", "4412"],
    "مستلزمات مكتبية": ["44", "4410", "4412"],
    "stationery": ["44", "4410", "4412"],
    "office supplies": ["44", "4410", "4412"],

    "طباعة": ["44", "8210"],
    "خدمات طباعة": ["44", "8210"],
    "مطبوعات": ["44", "8210"],

    "اثاث": ["56", "5610"],
    "اثاث مكتبي": ["56", "5610"],

    "اجهزة حاسب": ["43", "4321"],
    "اجهزة حاسب الي": ["43", "4321"],
    "كمبيوتر": ["43", "4321"],
    "معدات تقنية المعلومات": ["43", "4321", "4322"],

    "مواد كهربائية": ["26", "2612", "2613"],
    "سباكة": ["30", "4014", "4017"],
    "مواسير": ["30", "4017"],

    "معدات طبية": ["42", "4219", "4220"],
    "مستهلكات طبية": ["42", "4214"],

    "تموين": ["50", "5019"],
    "مواد غذائية": ["50", "5019"],

    "خدمات استشارية": ["80", "8010", "8016"],
    "استشارات": ["80", "8010", "8016"],

    "تدريب": ["86", "8613"],
    "خدمات تدريب": ["86", "8613"],

    "صيانة": ["72", "7210", "7212"],
    "خدمات نظافة": ["76", "7611"],
    "خدمات امنية": ["92", "9212"],
}

def expected_prefixes_from_category(cat_text: str) -> List[str]:
    if not isinstance(cat_text, str):
        cat_text = str(cat_text)
    norm = normalize_arabic(cat_text).lower()
    prefixes = set()
    for key, prefs in INTERNAL_CATEGORY_SEGMENTS.items():
        if key in norm:
            prefixes.update(prefs)
    return sorted(prefixes)


def is_service_unspsc(title_en: str, title_ar: str) -> bool:
    t_en = (title_en or "").lower()
    t_ar = normalize_arabic(title_ar or "")
    if any(w in t_en for w in ["service", "services", "maintenance", "repair", "consulting", "rental", "hire"]):
        return True
    if "خدم" in t_ar or "صيانة" in t_ar or "تأجير" in t_ar or "استشار" in t_ar:
        return True
    return False


# ---------------- Loading helpers ----------------

def auto_load_items(path: str) -> pd.DataFrame:
    print("📥 Loading items file with auto-header detection...")
    candidate_headers = [0, 3, 4, 5, 6, 7]
    last_df = None
    for h in candidate_headers:
        df = pd.read_excel(path, header=h, engine="openpyxl")
        last_df = df
        cols = [str(c) for c in df.columns]
        if any("Item Description" in c for c in cols) or any("بيان الصنف" in c for c in cols):
            print(f"✅ Using header row {h} (0-based). Columns:")
            print(cols)
            return df
    print("⚠️ Could not detect a nice header row; using last attempt.")
    print([str(c) for c in last_df.columns])
    return last_df


def load_items_and_unspsc():
    print("📂 Loading Excel files...")
    items_raw  = auto_load_items(ITEMS_PATH)
    unspsc_raw = pd.read_excel(UNSPSC_PATH, engine="openpyxl")

    print(f"\nItems shape:  {items_raw.shape}")
    print(f"UNSPSC shape: {unspsc_raw.shape}")

    print("\nItem columns:", list(items_raw.columns))
    print("UNSPSC columns:", list(unspsc_raw.columns))
    return items_raw, unspsc_raw


# ---------------- Prepare items (ALL columns) ----------------

def build_item_fulltext(row: pd.Series, cat_col: str) -> str:
    """
    Convert a full item row into a single descriptive string:
    "field1: value1 ; field2: value2 ; ...", normalized, plus domain enrichment.
    """
    parts = []
    for col in row.index:
        val = str(row[col]).strip()
        if not val or val.lower() == "nan":
            continue
        col_label = normalize_arabic(str(col))  # normalize col label too
        val_norm  = normalize_arabic(val)
        parts.append(f"{col_label}: {val_norm}")

    base = " ; ".join(parts)
    enriched = enrich_item_text(base)
    return f"query: {enriched}"


def prepare_items(items: pd.DataFrame) -> pd.DataFrame:
    df = items.copy()

    # Best guess category column (we want it for Expected_Prefixes).
    def find_category_col():
        for c in df.columns:
            cl = str(c).lower()
            if "category" in cl or "التصنيف" in cl:
                return c
        # fallback: last column
        return df.columns[-1]

    category_col = find_category_col()
    print(f"\n📌 Using '{category_col}' as Category column for prefix rules.")

    df[category_col] = df[category_col].fillna("").astype(str)

    df["__ItemCategory"]    = df[category_col]
    df["Expected_Prefixes"] = df["__ItemCategory"].apply(expected_prefixes_from_category)

    # Keep a copy of description if we can detect it
    desc_col = None
    for c in df.columns:
        if "item description" in str(c).lower() or "بيان الصنف" in str(c):
            desc_col = c
            break
    if desc_col:
        df["__ItemDescription"] = df[desc_col]

    # Build full_item_text from ALL columns
    print("\n🧱 Building full text representation for each item from ALL columns...")
    df["full_item_text"] = df.apply(lambda r: build_item_fulltext(r, category_col), axis=1)
    return df


# ---------------- Prepare UNSPSC (ALL columns, Key + Parent Key) ----------------

def infer_unspsc_level_from_code(code: str) -> str:
    c = str(code)
    if len(c) == 2:
        return "segment"
    elif len(c) == 4:
        return "family"
    elif len(c) == 6:
        return "class"
    elif len(c) == 8:
        return "commodity"
    return "unknown"


def build_unspsc_fulltext(row: pd.Series,
                          code_col: str,
                          title_en_col: str,
                          title_ar_col: str,
                          key_col: str = None,
                          parent_col: str = None) -> str:
    """
    Convert a full UNSPSC row into a single descriptive string,
    including Key, Parent key, titles, level, and extra synonyms.
    """
    code      = str(row[code_col])
    title_en  = str(row[title_en_col])
    title_ar  = str(row[title_ar_col])
    title_ar_norm = normalize_arabic(title_ar)

    parts = []

    # Always include core fields first
    parts.append(f"Code: {code}")
    if key_col:
        parts.append(f"Key: {row[key_col]}")
    if parent_col:
        parts.append(f"Parent Key: {row[parent_col]}")

    parts.append(f"Title English: {title_en}")
    parts.append(f"Title Arabic: {title_ar_norm}")

    level = infer_unspsc_level_from_code(code)
    parts.append(f"Level: {level}")

    # Goods vs services tag
    if is_service_unspsc(title_en, title_ar):
        type_tag = "type_service خدمة"
    else:
        type_tag = "type_goods سلعة"
    parts.append(f"Type: {type_tag}")

    # Now add all other columns as "field: value" too
    for col in row.index:
        if col in [code_col, title_en_col, title_ar_col, key_col, parent_col]:
            continue
        val = str(row[col]).strip()
        if not val or val.lower() == "nan":
            continue
        col_label = normalize_arabic(str(col))
        val_norm = normalize_arabic(val)
        parts.append(f"{col_label}: {val_norm}")

    # Extra synonyms for specific codes
    extra = EXTRA_UNSPSC_KEYWORDS_AR.get(code, "")
    if extra:
        parts.append(f"Extra: {extra}")

    full = " ; ".join(parts)
    return f"passage: {full}"


def prepare_unspsc(unspsc: pd.DataFrame) -> pd.DataFrame:
    df = unspsc.copy()

    # Identify key columns
    def find_col_by_exact(name: str):
        for c in df.columns:
            if str(c).strip().lower() == name.lower():
                return c
        return None

    code_col     = find_col_by_exact("Code") or "Code"
    title_en_col = find_col_by_exact("Title English") or "Title English"
    title_ar_col = find_col_by_exact("Title Arabic") or "Title Arabic"
    key_col      = find_col_by_exact("Key")
    parent_col   = find_col_by_exact("Parent key") or find_col_by_exact("Parent Key")

    missing = [c for c in [code_col, title_en_col, title_ar_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required UNSPSC columns: {missing}. Available: {list(df.columns)}")

    df[code_col]     = df[code_col].astype(str)
    df[title_en_col] = df[title_en_col].fillna("").astype(str)
    df[title_ar_col] = df[title_ar_col].fillna("").astype(str)

    # We only map to full commodities (8-digit codes)
    df = df[df[code_col].str.len() == 8].reset_index(drop=True)

    print(f"\n📌 UNSPSC key columns:")
    print(f"  Code       : {code_col}")
    print(f"  Title EN   : {title_en_col}")
    print(f"  Title AR   : {title_ar_col}")
    print(f"  Key        : {key_col}")
    print(f"  Parent Key : {parent_col}")
    print(f"  Rows (8-digit commodities): {len(df)}")

    print("\n🧱 Building full text representation for each UNSPSC row from ALL columns...")
    df["label_text"] = df.apply(
        lambda r: build_unspsc_fulltext(r, code_col, title_en_col, title_ar_col, key_col, parent_col),
        axis=1
    )

    df["Code"]          = df[code_col]
    df["Title English"] = df[title_en_col]
    df["Title Arabic"]  = df[title_ar_col]

    return df


# ---------------- Embedding + matching ----------------

def compute_embeddings(items_df: pd.DataFrame, unspsc_df: pd.DataFrame):
    print(f"\n🧠 Initializing semantic model '{MODEL_NAME}' ...")
    print("   (First run will download the model; this may take some time depending on your connection.)")
    model = SentenceTransformer(MODEL_NAME)  # this will download on first call

    print("\n📦 Encoding UNSPSC labels (passages)...")
    unspsc_embeddings = model.encode(
        unspsc_df["label_text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    print("\n📦 Encoding item rows (queries)...")
    item_embeddings = model.encode(
        items_df["full_item_text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    print("\n✅ Embeddings computed.")
    return model, item_embeddings, unspsc_embeddings


def find_top_matches(items_df: pd.DataFrame,
                     unspsc_df: pd.DataFrame,
                     item_embeddings,
                     unspsc_embeddings) -> pd.DataFrame:
    print("\n📐 Computing cosine similarities and extracting top matches...")
    sim_matrix = util.cos_sim(item_embeddings, unspsc_embeddings)
    top_scores, top_indices = torch.topk(sim_matrix, k=TOP_K, dim=1)

    top_scores  = top_scores.cpu().numpy()
    top_indices = top_indices.cpu().numpy()

    items_df = items_df.copy()
    code_col     = "Code"
    title_en_col = "Title English"
    title_ar_col = "Title Arabic"

    n_items = len(items_df)
    unspsc_codes = unspsc_df[code_col].values

    # Raw top-1 from e5
    items_df["Pred_UNSPSC_Code"]     = unspsc_df.iloc[top_indices[:, 0]][code_col].values
    items_df["Pred_UNSPSC_Title_EN"] = unspsc_df.iloc[top_indices[:, 0]][title_en_col].values
    items_df["Pred_UNSPSC_Title_AR"] = unspsc_df.iloc[top_indices[:, 0]][title_ar_col].values
    items_df["UNSPSC_Similarity"]    = top_scores[:, 0]

    # Store Alt1/Alt2
    for k in range(1, TOP_K):
        idx_k = top_indices[:, k]
        sim_k = top_scores[:, k]
        items_df[f"Alt{k}_Code"]       = unspsc_df.iloc[idx_k][code_col].values
        items_df[f"Alt{k}_Title_EN"]   = unspsc_df.iloc[idx_k][title_en_col].values
        items_df[f"Alt{k}_Title_AR"]   = unspsc_df.iloc[idx_k][title_ar_col].values
        items_df[f"Alt{k}_Similarity"] = sim_k

    # Apply category-based prefix constraints to refine final choice
    best_codes      = [None] * n_items
    best_titles_en  = [None] * n_items
    best_titles_ar  = [None] * n_items
    best_scores     = [np.nan] * n_items
    used_prefix     = [False] * n_items

    for i in range(n_items):
        prefixes = items_df.at[i, "Expected_Prefixes"]
        if not isinstance(prefixes, list):
            prefixes = []

        chosen_idx   = top_indices[i, 0]
        chosen_score = top_scores[i, 0]
        pref_used    = False

        if prefixes:
            for rank in range(TOP_K):
                cand_idx   = top_indices[i, rank]
                cand_score = top_scores[i, rank]
                cand_code  = unspsc_codes[cand_idx]
                if any(str(cand_code).startswith(p) for p in prefixes):
                    chosen_idx   = cand_idx
                    chosen_score = cand_score
                    pref_used    = True
                    break

        best_codes[i]     = unspsc_df.iloc[chosen_idx][code_col]
        best_titles_en[i] = unspsc_df.iloc[chosen_idx][title_en_col]
        best_titles_ar[i] = unspsc_df.iloc[chosen_idx][title_ar_col]
        best_scores[i]    = chosen_score
        used_prefix[i]    = pref_used

    items_df["Final_UNSPSC_Code"]      = best_codes
    items_df["Final_UNSPSC_Title_EN"]  = best_titles_en
    items_df["Final_UNSPSC_Title_AR"]  = best_titles_ar
    items_df["Final_Similarity"]       = best_scores
    items_df["PrefixConstraint_Used"]  = used_prefix
    items_df["High_Confidence"]        = items_df["Final_Similarity"] >= HIGH_CONF_THRESHOLD

    print("\n✅ Matching completed.")
    return items_df


# ---------------- MAIN ----------------

def main():
    items_raw, unspsc_raw = load_items_and_unspsc()

    items_df  = prepare_items(items_raw)
    unspsc_df = prepare_unspsc(unspsc_raw)

    print(f"\n🔢 Using {len(items_df)} items and {len(unspsc_df)} UNSPSC labels for semantic mapping...")

    _, item_emb, unspsc_emb = compute_embeddings(items_df, unspsc_df)
    mapped = find_top_matches(items_df, unspsc_df, item_emb, unspsc_emb)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    mapped.to_excel(OUTPUT_PATH, index=False)
    print(f"\n💾 Results saved to:\n{OUTPUT_PATH}")

    preview_cols = [
        "__ItemDescription",
        "__ItemCategory",
        "Expected_Prefixes",
        "Pred_UNSPSC_Code",
        "Pred_UNSPSC_Title_AR",
        "UNSPSC_Similarity",
        "Final_UNSPSC_Code",
        "Final_UNSPSC_Title_AR",
        "Final_Similarity",
        "PrefixConstraint_Used",
        "High_Confidence",
    ]
    preview_cols = [c for c in preview_cols if c in mapped.columns]
    print("\n🔍 Sample rows:")
    print(mapped[preview_cols].head(10))


if __name__ == "__main__":
    main()
