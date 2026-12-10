
import sys
from pathlib import Path
import pandas as pd

if len(sys.argv) < 4:
    raise SystemExit(
        "Usage: python src/combine_years.py "
        "<out_csv> <input1.csv> <input2.csv> [...]"
    )

out_path = Path(sys.argv[1])
input_paths = [Path(p) for p in sys.argv[2:]]

parts = []

for path in input_paths:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    part = pd.read_csv(
        path,
        index_col="timestamp",
        parse_dates=True
    )

    if part.index.isna().any():
        raise ValueError(f"Invalid timestamps found in {path}")

    if part.index.has_duplicates:
        raise ValueError(f"Duplicate timestamps found in {path}")

    parts.append(part)

df = pd.concat(parts).sort_index()

duplicates = int(df.index.duplicated().sum())

if duplicates:
    print("Warning: duplicate timestamps found across input files.")

    duplicate_times = df.index[df.index.duplicated(keep=False)]
    print("Duplicate timestamps:")
    print(duplicate_times.unique())

    df = df[~df.index.duplicated(keep="first")]

full = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="h",
    name="timestamp"
)

added = len(full.difference(df.index))
df = df.reindex(full)

out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path)

print("Files combined:", len(parts))
print("Duplicate timestamps removed:", duplicates)
print("Range:", df.index.min(), "to", df.index.max())
print("Rows:", len(df))
print("Missing hours inserted:", added)
print("Columns:", len(df.columns))
print("Saved:", out_path)
