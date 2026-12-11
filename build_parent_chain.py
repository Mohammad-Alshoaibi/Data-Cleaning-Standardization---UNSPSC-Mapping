import re
import sys
import argparse
from functools import lru_cache
import pandas as pd


def clean_id(x) -> str:
    """Make Key/Parent key safe and consistent (handles 102525.0, NaN, spaces)."""
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if s.endswith(".0") and re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s


def find_col(df_cols, wanted_names):
    """
    Find a column by normalized name.
    wanted_names: list of acceptable normalized names
    """
    norm_map = {re.sub(r"\s+", " ", c.strip().lower()): c for c in df_cols}
    for w in wanted_names:
        if w in norm_map:
            return norm_map[w]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unspsc", required=True, help="Path to UNGM UNSPSC Excel file")
    ap.add_argument("--out", required=True, help="Output Excel path")
    ap.add_argument("--sheet", default=None, help="Sheet name (optional)")
    args = ap.parse_args()

    # 1) Read
    df = pd.read_excel(args.unspsc, sheet_name=args.sheet, dtype=object)
    df.columns = [c.strip() for c in df.columns]

    # 2) Locate columns safely (handles minor naming differences)
    key_col = find_col(df.columns, ["key"])
    parent_col = find_col(df.columns, ["parent key", "parentkey", "parent ke", "parent"])
    code_col = find_col(df.columns, ["code"])
    en_col = find_col(df.columns, ["title english", "english title", "title en", "title_english"])
    ar_col = find_col(df.columns, ["title arabic", "arabic title", "title ar", "title_arabic"])

    missing = [name for name, col in [
        ("Key", key_col),
        ("Parent key", parent_col),
        ("Code", code_col),
        ("Title English", en_col),
        ("Title Arabic", ar_col),
    ] if col is None]

    if missing:
        raise SystemExit(f"Missing columns (or unexpected names): {missing}\n"
                         f"Found columns: {list(df.columns)}")

    # 3) Clean ids
    df["_key"] = df[key_col].map(clean_id)
    df["_parent"] = df[parent_col].map(clean_id)

    df["_code"] = df[code_col].fillna("").astype(str).str.strip()
    df["_en"] = df[en_col].fillna("").astype(str).str.strip()
    df["_ar"] = df[ar_col].fillna("").astype(str).str.strip()

    # Basic checks
    dup = df["_key"].duplicated().sum()
    if dup:
        print(f"WARNING: {dup} duplicate Keys found. Parent chain may be ambiguous.", file=sys.stderr)

    # 4) Build lookup dictionaries
    parent_of = dict(zip(df["_key"], df["_parent"]))
    code_of = dict(zip(df["_key"], df["_code"]))
    en_of = dict(zip(df["_key"], df["_en"]))
    ar_of = dict(zip(df["_key"], df["_ar"]))

    # 5) Chain builder with caching + cycle protection
    @lru_cache(maxsize=None)
    def chain_keys(k: str):
        """
        Returns (chain_root_to_leaf_keys, root_marker)
        root_marker is the first parent that is NOT found in our Key table (e.g., 'A', '', None).
        """
        if not k or k not in parent_of:
            return ([], "")

        seen = set()
        chain = []
        cur = k
        root_marker = ""

        while cur and cur in parent_of:
            if cur in seen:
                # cycle
                chain.append(cur)
                root_marker = "CYCLE_DETECTED"
                break
            seen.add(cur)
            chain.append(cur)

            p = parent_of.get(cur, "")
            if not p:
                root_marker = ""
                break

            # if parent exists as a real Key, continue climbing
            if p in parent_of:
                cur = p
                continue

            # parent not found in table (often 'A','B',... or orphan)
            root_marker = p
            break

        chain.reverse()  # root -> leaf
        return (chain, root_marker)

    # 6) Apply to every row
    chains = df["_key"].map(lambda k: chain_keys(k)[0])
    root_markers = df["_key"].map(lambda k: chain_keys(k)[1])

    df["Chain Keys"] = chains.map(lambda lst: " > ".join(lst))
    df["Root Marker"] = root_markers

    df["Chain Codes"] = chains.map(lambda lst: " > ".join([code_of.get(x, "") for x in lst if code_of.get(x, "")]))
    df["Breadcrumb EN"] = chains.map(lambda lst: " > ".join([en_of.get(x, "") for x in lst if en_of.get(x, "")]))
    df["Breadcrumb AR"] = chains.map(lambda lst: " > ".join([ar_of.get(x, "") for x in lst if ar_of.get(x, "")]))
    df["Level"] = chains.map(lambda lst: max(len(lst) - 1, 0))

    # 7) Optional: explode to fixed level columns (L0, L1, L2...)
    max_depth = int(df["Level"].max()) if len(df) else 0
    for i in range(max_depth + 1):
        df[f"L{i} Key"] = chains.map(lambda lst, i=i: lst[i] if len(lst) > i else "")
        df[f"L{i} EN"] = df[f"L{i} Key"].map(lambda k: en_of.get(k, ""))
        df[f"L{i} AR"] = df[f"L{i} Key"].map(lambda k: ar_of.get(k, ""))

    # 8) Save
    out_cols = [c for c in df.columns if not c.startswith("_")]
    df[out_cols].to_excel(args.out, index=False)
    print(f"✅ Wrote: {args.out}")
    print(f"Max depth (levels): {max_depth}")


if __name__ == "__main__":
    main()
