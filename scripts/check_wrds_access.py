"""Inspect required WRDS entitlements without querying filing outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nlp.wrds_data import PROFILES, connect_wrds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    result = {"connection_attempted": False, "candidate_profiles": PROFILES}
    if args.live:
        db = connect_wrds()
        try:
            libraries = set(db.list_libraries())
            availability = {}
            for profile, items in PROFILES.items():
                checks = {}
                for role, qualified in items.items():
                    library, table = qualified.split(".", 1)
                    tables = set(db.list_tables(library=library)) if library in libraries else set()
                    checks[role] = {"qualified_name": qualified, "available": table in tables}
                availability[profile] = checks
            result.update({
                "connection_attempted": True,
                "connection_succeeded": True,
                "availability": availability,
            })
        finally:
            db.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
