"""
Consolidates tasting_notes_01.csv and tasting_notes_02.csv into the format of
tasting_notes.csv and writes a single merged tasting_notes.csv.

tasting_notes_01: same structure as original but extra columns + different datetime
tasting_notes_02: nose/palate/finish stored as JSON arrays inside a 'data' column
"""

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent
TARGET_COLS = [
    "ID", "source_type", "event_id", "whiskey_id", "datetime",
    "color", "rating", "nose", "palate", "finish_length", "finish ", "notes",
]


def _normalize_datetime(val) -> str:
    """Convert any datetime string to MM/DD/YYYY."""
    if not val or pd.isna(val):
        return ""
    s = str(val).strip()
    try:
        return pd.to_datetime(s).strftime("%m/%d/%Y")
    except Exception:
        return s


def _extract_json_field(data_str, field: str) -> str:
    """Pull a field from the JSON 'data' column and join list values."""
    try:
        data = json.loads(str(data_str))
        value = data.get(field, "")
        if isinstance(value, list):
            return ", ".join(str(v).strip() for v in value if v)
        return str(value).strip() if value else ""
    except (json.JSONDecodeError, TypeError):
        return ""


def load_original() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "tasting_notes.csv")


def load_01() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "tasting_notes_01.csv")
    out = pd.DataFrame()
    out["ID"]            = df["ID"]
    out["source_type"]   = df["source_type"]
    out["event_id"]      = df["event_id"]
    out["whiskey_id"]    = df["whiskey_id"]
    out["datetime"]      = df["datetime"].apply(_normalize_datetime)
    out["color"]         = df["color"]
    out["rating"]        = df["rating"]
    out["nose"]          = df["nose"]
    out["palate"]        = df["palate"]
    out["finish_length"] = df["finish_length"]
    out["finish "]       = df["finish"]
    out["notes"]         = df["notes"]
    return out


def load_02() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "tasting_notes_02.csv")
    out = pd.DataFrame()
    out["ID"]            = df["id"]
    out["source_type"]   = ""
    out["event_id"]      = ""
    out["whiskey_id"]    = df["whiskey_id"]
    out["datetime"]      = df["tasted_at"].apply(_normalize_datetime)
    out["color"]         = ""
    out["rating"]        = df["rating"]
    out["nose"]          = df["data"].apply(lambda x: _extract_json_field(x, "nose"))
    out["palate"]        = df["data"].apply(lambda x: _extract_json_field(x, "palate"))
    out["finish_length"] = 0
    out["finish "]       = df["data"].apply(lambda x: _extract_json_field(x, "finish"))
    out["notes"]         = df["data"].apply(
        lambda x: _extract_json_field(x, "overall_impression") or "n/a"
    )
    return out


def main():
    original = load_original()
    df_01    = load_01()
    df_02    = load_02()

    merged = pd.concat([original, df_01, df_02], ignore_index=True)
    merged = merged[TARGET_COLS]

    output = DATA_DIR / "tasting_notes.csv"
    merged.to_csv(output, index=False)

    print(f"tasting_notes (original) : {len(original):>5} rows")
    print(f"tasting_notes_01         : {len(df_01):>5} rows")
    print(f"tasting_notes_02         : {len(df_02):>5} rows")
    print(f"Merged → {output}  ({len(merged)} rows total)")


if __name__ == "__main__":
    main()
