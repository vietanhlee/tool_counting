import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_INPUT = "vehicle_counts_saved.json"
DEFAULT_OUTPUT = "vehicle_counts_saved.csv"
REQUIRED_COLUMNS = ["image_name", "motorcycle_count", "car_count"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chuyen file JSON ket qua dem xe sang CSV.",
    )
    parser.add_argument(
        "input_json",
        nargs="?",
        default=DEFAULT_INPUT,
        help=f"Duong dan file JSON dau vao (mac dinh: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "output_csv",
        nargs="?",
        default=DEFAULT_OUTPUT,
        help=f"Duong dan file CSV dau ra (mac dinh: {DEFAULT_OUTPUT})",
    )
    return parser


def load_json_records(input_path: Path) -> list[dict]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Khong tim thay file JSON: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Noi dung JSON phai la mot danh sach (list) object.")

    for idx, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"Phan tu tai vi tri {idx} khong phai object JSON.")

    return data


def convert_json_to_csv(input_path: Path, output_path: Path) -> int:
    records = load_json_records(input_path)
    df = pd.DataFrame(records)

    if "image_name" not in df.columns:
        df["image_name"] = ""
    if "motorcycle_count" not in df.columns:
        df["motorcycle_count"] = 0
    if "car_count" not in df.columns:
        df["car_count"] = 0

    # Chuan hoa kieu so de CSV dong nhat du lieu.
    df["motorcycle_count"] = pd.to_numeric(df["motorcycle_count"], errors="coerce").fillna(0).astype(int)
    df["car_count"] = pd.to_numeric(df["car_count"], errors="coerce").fillna(0).astype(int)

    df = df[REQUIRED_COLUMNS]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return len(df)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    input_path = Path(args.input_json).expanduser().resolve()
    output_path = Path(args.output_csv).expanduser().resolve()

    try:
        total_rows = convert_json_to_csv(input_path, output_path)
        print(f"Da chuyen doi thanh cong {total_rows} dong sang: {output_path}")
        return 0
    except Exception as ex:
        print(f"Loi: {ex}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
