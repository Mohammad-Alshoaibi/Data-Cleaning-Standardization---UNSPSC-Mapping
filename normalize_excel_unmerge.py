import argparse
from copy import copy
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter


def unmerge_and_fill(ws, copy_style=True):
    """
    For every merged range:
      - capture the top-left cell value (and style)
      - unmerge
      - fill all cells in the former merged area with that value (and style)
    """
    merged_ranges = list(ws.merged_cells.ranges)  # copy because we mutate while iterating

    for cell_range in merged_ranges:
        min_row, min_col, max_row, max_col = (
            cell_range.min_row,
            cell_range.min_col,
            cell_range.max_row,
            cell_range.max_col,
        )

        top_left = ws.cell(row=min_row, column=min_col)
        tl_value = top_left.value

        # Copy style info if requested
        if copy_style:
            tl_style = {
                "font": copy(top_left.font),
                "fill": copy(top_left.fill),
                "border": copy(top_left.border),
                "alignment": copy(top_left.alignment),
                "number_format": top_left.number_format,
                "protection": copy(top_left.protection),
            }
        else:
            tl_style = None

        # Unmerge first
        ws.unmerge_cells(str(cell_range))

        # Fill all cells in that former merged rectangle
        for r in range(min_row, max_row + 1):
            for c in range(min_col, max_col + 1):
                cell = ws.cell(row=r, column=c)
                cell.value = tl_value

                if tl_style is not None:
                    cell.font = copy(tl_style["font"])
                    cell.fill = copy(tl_style["fill"])
                    cell.border = copy(tl_style["border"])
                    cell.alignment = copy(tl_style["alignment"])
                    cell.number_format = tl_style["number_format"]
                    cell.protection = copy(tl_style["protection"])


def set_uniform_sizes(ws, row_height=None, col_width=None, max_rows=2000, max_cols=200):
    """
    Optional: set uniform row height and/or column width.
    Limits are just to avoid iterating millions of rows/cols on huge sheets.
    """
    if row_height is not None:
        # Use worksheet max_row, but cap it
        limit = min(ws.max_row or 1, max_rows)
        for r in range(1, limit + 1):
            ws.row_dimensions[r].height = row_height

    if col_width is not None:
        limit = min(ws.max_column or 1, max_cols)
        for c in range(1, limit + 1):
            ws.column_dimensions[get_column_letter(c)].width = col_width


def process_file(in_path: Path, out_dir: Path, set_sizes: bool, row_height, col_width):
    wb = load_workbook(in_path, data_only=False)  # keep formulas if they exist

    for ws in wb.worksheets:
        unmerge_and_fill(ws, copy_style=True)
        if set_sizes:
            set_uniform_sizes(ws, row_height=row_height, col_width=col_width)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{in_path.stem}_normalized{in_path.suffix}"
    wb.save(out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Normalize Excel by unmerging merged cells and filling values so Excel Remove Duplicates works."
    )
    parser.add_argument(
        "--input",
        required=True,
        nargs="+",
        help="Excel file(s) or a folder. Examples: --input file.xlsx OR --input C:\\data\\folder",
    )
    parser.add_argument(
        "--out",
        default="normalized_out",
        help="Output folder (default: normalized_out)",
    )
    parser.add_argument(
        "--set-sizes",
        action="store_true",
        help="Also set uniform row height/column width (optional).",
    )
    parser.add_argument(
        "--row-height",
        type=float,
        default=15,
        help="Row height if --set-sizes is used (default: 15).",
    )
    parser.add_argument(
        "--col-width",
        type=float,
        default=12,
        help="Column width if --set-sizes is used (default: 12).",
    )

    args = parser.parse_args()
    out_dir = Path(args.out)

    # Expand inputs: accept files and folders
    paths = []
    for item in args.input:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.xlsx")))
            paths.extend(sorted(p.glob("*.xlsm")))
        else:
            paths.append(p)

    paths = [p for p in paths if p.exists()]
    if not paths:
        raise FileNotFoundError("No valid Excel files found from --input.")

    print(f"Found {len(paths)} file(s). Processing...")

    for in_path in paths:
        out_path = process_file(
            in_path=in_path,
            out_dir=out_dir,
            set_sizes=args.set_sizes,
            row_height=args.row_height,
            col_width=args.col_width,
        )
        print(f"✅ Saved: {out_path}")


if __name__ == "__main__":
    main()
