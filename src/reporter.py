from typing import Dict, List
import pandas as pd

def print_groups(groups: Dict[int, List[str]]) -> None:
    for gid in sorted(groups):
        print(f"Group {gid} → {groups[gid]}")

def save_groups_csv(groups: Dict[int, List[str]], path: str = "results.csv") -> None:
    rows = []
    for gid, members in groups.items():
        for sid in members:
            rows.append({"Student": sid, "Group": gid})
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"📄 Saved mapping: {path}")
