# -*- coding: utf-8 -*-
import pandas as pd
import re

PATH = r"C:\Users\mo_al\Downloads\DataCleaning&Standardizing\الأصناف_Item report.xlsx"
SHEET = 0  # or a sheet name like "الأصناف"

def sanitize(col: str) -> str:
    if col is None or (isinstance(col,float) and pd.isna(col)):
        return ""
    col = str(col).strip()
    col = re.sub(r"\s+", " ", col)               # collapse spaces
    col = re.sub(r"[\u00A0]", " ", col)          # non-breaking space
    return col

def slugify(col: str) -> str:
    c = sanitize(col)
    if not c:
        return ""
    # keep Arabic letters, numbers, and ASCII letters; replace others with _
    c = re.sub(r"[^\w\u0600-\u06FF]+", "_", c, flags=re.UNICODE)
    c = re.sub(r"_+", "_", c).strip("_")
    return c.lower()

# 1) Read WITHOUT headers so we can detect them
raw = pd.read_excel(PATH, sheet_name=SHEET, header=None, dtype=object)

# 2) Score each row: how many non-null cells and how many NOT "Unnamed:*"
def row_score(sr: pd.Series) -> int:
    vals = sr.astype(str).tolist()
    nn = sum(v.strip() != "" and v.lower() != "nan" for v in vals)
    not_unnamed = sum(not v.startswith("Unnamed") for v in vals)
    return nn + not_unnamed

scores = raw.head(100).apply(row_score, axis=1)  # look at first 100 rows; adjust if needed
header_idx = int(scores.idxmax())

# 3) Build columns from that row, then slice data under it
cols = [sanitize(c) for c in list(raw.iloc[header_idx])]
data = raw.iloc[header_idx + 1:].reset_index(drop=True)

# 4) If some header cells are empty/Unnamed, generate placeholders
for i, c in enumerate(cols):
    if (not c) or c.lower().startswith("unnamed"):
        cols[i] = f"col_{i+1}"

# 5) Apply columns and drop all-NaN columns
data.columns = cols
data = data.dropna(axis=1, how="all")

# 6) Make columns code-friendly (optional)
new_cols = []
seen = {}
for c in data.columns:
    s = slugify(c)
    if not s:
        s = "col"
    # ensure uniqueness
    if s in seen:
        seen[s] += 1
        s = f"{s}_{seen[s]}"
    else:
        seen[s] = 1
    new_cols.append(s)
data.columns = new_cols

# 7) Preview
print(f"Detected header row at index (0-based): {header_idx}")
print("Columns:", data.columns.tolist()[:30])
print(data.head(10))
print(data.info())
df.head(10)

