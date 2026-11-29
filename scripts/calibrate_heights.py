"""
Recalibrate per-food height priors in configs/nutrition_db.yaml against weighed
ground truth.

Volume model:
    weight_g = footprint_area_cm2 * effective_height_cm * density_g_per_cm3

so weight is linear in height. If a weighed portion is `measured_g` and the
pipeline currently estimates `estimated_g`, the height needs a factor of
measured_g / estimated_g. This script applies that factor to height.scale and
appends each sample to height.samples for traceability.

Usage:
    python scripts/calibrate_heights.py --csv calibration.csv
    python scripts/calibrate_heights.py --name orange --measured 328.8 --estimated 388.0 --note "rectified auto"
    python scripts/calibrate_heights.py --csv calibration.csv --dry-run

CSV columns: name, measured_g, estimated_g, note(optional)
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import NUTRITION_DB_PATH

HEADER = (
    "# Auto-generated base values from USDA SR Legacy\n"
    "# Source: https://fdc.nal.usda.gov/download-datasets\n"
    "# height.base_cm comes from scripts/build_nutrition_db.py\n"
    "# height.scale / height.samples are maintained by scripts/calibrate_heights.py\n"
    "# effective_height_cm = height.base_cm * height.scale\n\n"
)


def load_db(path=NUTRITION_DB_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_db(db: dict, path=NUTRITION_DB_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(HEADER)
        yaml.dump(db, f, sort_keys=False, allow_unicode=True, default_flow_style=False)


def get_height_block(entry: dict) -> dict:
    """Return the height calibration block, migrating a legacy flat height_cm."""
    block = entry.get("height")
    if not isinstance(block, dict):
        block = {
            "base_cm": float(entry.get("height_cm", 0.0)),
            "scale": 1.0,
            "samples": [],
        }
        entry["height"] = block
        entry.pop("height_cm", None)
    block.setdefault("scale", 1.0)
    block.setdefault("samples", [])
    return block


def apply_samples(db: dict, samples: list[dict]) -> dict:
    by_name = defaultdict(list)
    for s in samples:
        by_name[s["name"]].append(s)

    summary = {}
    for name, ss in by_name.items():
        if name not in db:
            raise KeyError(f"unknown food '{name}' in nutrition_db.yaml")

        entry = db[name]
        block = get_height_block(entry)

        ratios = []
        for s in ss:
            measured = float(s["measured_g"])
            estimated = float(s["estimated_g"])
            if estimated <= 0:
                raise ValueError(f"{name}: estimated_g must be > 0")
            ratios.append(measured / estimated)

        mean_ratio = sum(ratios) / len(ratios)
        old_scale = float(block.get("scale", 1.0))
        new_scale = round(old_scale * mean_ratio, 6)
        block["scale"] = new_scale

        for s in ss:
            measured = float(s["measured_g"])
            estimated = float(s["estimated_g"])
            block["samples"].append({
                "measured_g": measured,
                "estimated_g": estimated,
                "ratio": round(measured / estimated, 6),
                "date": s.get("date") or date.today().isoformat(),
                "note": s.get("note", ""),
            })

        effective = round(float(block["base_cm"]) * new_scale, 4)
        summary[name] = (old_scale, new_scale, float(block["base_cm"]), effective)

    return summary


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Recalibrate food height priors from weighed ground truth"
    )
    parser.add_argument("--csv", help="CSV with columns: name, measured_g, estimated_g, note")
    parser.add_argument("--name", help="food name (single-shot)")
    parser.add_argument("--measured", type=float, help="weighed grams")
    parser.add_argument("--estimated", type=float, help="pipeline-estimated grams")
    parser.add_argument("--note", default="", help="optional note")
    parser.add_argument("--dry-run", action="store_true", help="preview without writing")
    args = parser.parse_args(argv)

    if args.csv:
        samples = []
        with open(args.csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                samples.append({
                    "name": row["name"].strip(),
                    "measured_g": float(row["measured_g"]),
                    "estimated_g": float(row["estimated_g"]),
                    "note": (row.get("note") or "").strip(),
                })
        return samples, args.dry_run

    if not (args.name and args.measured is not None and args.estimated is not None):
        parser.error("provide --csv or (--name + --measured + --estimated)")

    return [
        {
            "name": args.name,
            "measured_g": args.measured,
            "estimated_g": args.estimated,
            "note": args.note,
        }
    ], args.dry_run


def main(argv) -> int:
    samples, dry_run = parse_args(argv)
    db = load_db()
    summary = apply_samples(db, samples)

    for name, (old, new, base, effective) in summary.items():
        print(f"{name}: scale {old:.4f} -> {new:.4f} | "
              f"base {base:.2f} cm | effective {effective:.3f} cm")

    if dry_run:
        print("[dry-run] nutrition_db.yaml NOT modified")
        return 0

    save_db(db)
    print(f"Wrote {NUTRITION_DB_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
