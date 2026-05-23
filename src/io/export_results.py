from pathlib import Path
import json
from datetime import datetime

def new_run_dir(results_root: Path) -> Path:
    runs_root = results_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = runs_root / ts
    run_dir.mkdir(exist_ok=False)

    return run_dir

def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

def save_flows_csv(path: Path, flows: dict[tuple[int,int], float]) -> None:
    lines = ["u,v,flow"]
    for (u, v), f in flows.items():
        lines.append(f"{u},{v},{f}")
    path.write_text("\n".join(lines), encoding="utf-8")
