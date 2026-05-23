# Bilevel Bike Network Optimization — Master Thesis

Bilevel optimization framework for bicycle infrastructure planning in Würzburg.
The planner selects road segments to upgrade under a budget constraint
cyclists re-route via shortest paths on the updated network.

---

## Quick Start

### 1. Open the project in VS Code

Open the folder `Bileveloptnew/` in VS Code.

### 2. Activate the virtual environment

In every new terminal session, run:

```powershell
.\.venv\Scripts\Activate.ps1
```

You should see `(.venv)` in the prompt. 

### 3. Build the network (notebook)

Open and run `notebooks/01_build_wue_innenstadt_network.ipynb` 

At the top of the notebook, set the area you want:

```python
AREA_MODE = "selected"           # "selected" = pick specific districts, "all" = entire city
SELECTED_DISTRICTS = ["Altstadt"]   # only used when AREA_MODE = "selected"
AOI_SLUG = "altstadt"   # used for output file names  change to match your area
```

The notebook will export processed files to `notebooks/data/processed/`:
- `wue_<AOI_SLUG>_nodes.csv`
- `wue_<AOI_SLUG>_edges.csv`
- `random_od_pairs_<AOI_SLUG>.json`

> **Important:** If you change `AREA_MODE` or `SELECTED_DISTRICTS`, re-run the notebook
> from the graph download cell (cell 6) so OSMnx fetches a fresh network.

### 4. Run the optimization



**Full case study Alstadt** :

```powershell
python -m src.experiments.run_casestudy_innenstadt `
  --nodes-path notebooks/data/processed/wue_altstadt_nodes.csv `
  --edges-path notebooks/data/processed/wue_altstadt_edges.csv `
  --od-path notebooks/data/processed/random_od_pairs_altstadt.json `
  --area-label "Altstadt" `
  --run-prefix wue_casestudy_altstadt
```

Results are saved to `results/runs/<run-prefix>_<timestamp>/`.



## CLI Flags

| Flag | Default | Scope | Description |
|---|---|---|---|
| `--n-od-pairs-limit N` | 0 (= all) | both runners | Limit number of OD pairs (0 = use all) |
| `--prefilter-top-k N` | 200 | both runners | Number of candidate segments kept after prefiltering (`0` = keep all ranked candidates) |
| `--prefilter-min-flow F` | 1.0 | full runner | Minimum baseline segment flow required to survive prefiltering |
| `--allow-local-upgrades` | off | full runner | Allow local roads as upgrade candidates (otherwise arterials only) |
| `--budget-levels-eur LIST` | empty | full runner | Comma-separated explicit budget levels in EUR (overrides synthetic budget scaling), e.g. `0,1000000,3000000,6000000,10000000` |
| `--ls-max-iters N` | 200 | both runners | Max local search iterations per budget level |
| `--ls-max-swap-pairs N` | 500 | both runners | Max swap pairs evaluated per local search iteration |
| `--max-budget-levels N` | 0 (= all) | both runners | Only run first N budget levels (0 = all) |
| `--max-runtime-minutes M` | 120 | both runners | Stop after M minutes even if not finished |

## Synthetic Network

### Run the synthetic bilevel experiment

```powershell
python -m src.experiments.run_bilevel_synth
```

This script builds a synthetic grid network, runs the bilevel solvers for several budgets, and saves output to `results/runs/bilevel_synth_<timestamp>/`.

## Project Structure

```
bilevel abgabe/
├── notebooks/
│   ├── 01_build_wue_innenstadt_network.ipynb   ← build network + OD pairs
│   └── data/
│       └── processed/                          ← notebook exports nodes/edges/OD here
│           ├── random_od_pairs_Altstadt.json
│           ├── random_routes_Altstadt.json
│           ├── wue_Altstadt_edges.csv
│           ├── wue_Altstadt_nodes.csv
│           ├── wue_Altstadt_network.gpkg
│           ├── wue_design_edges.gpkg
│           ├── wue_design_nodes.gpkg
│           ├── wue_user_edges.gpkg
│           └── wue_user_nodes.gpkg
│
├── src/
│   ├── config.py
│   ├── bilevel/
│   │   ├── problem.py
│   │   └── solvers.py
│   ├── experiments/
│   │   ├── plot_budget_sweep.py
│   │   ├── run_bilevel_synth.py
│   │   ├── run_casestudy_innenstadt.py
│   │   ├── run_sensitivity_analysis.py
│   │   ├── summarize_sweep.py
│   │   └── validate_bilevel_synth.py
│   ├── io/
│   │   ├── export_results.py
│   │   ├── load_data.py
│   │   └── upgraded_streets.py
│   ├── lower_level/
│   │   └── assignment.py
│   ├── network/
│   │   ├── plotting.py
│   │   ├── synthetic.py
│   │   └── types.py
│   └── upper_level/
│       ├── budget.py
│       ├── evaluate.py
│       ├── greedy.py
│       ├── heuristics.py
│       ├── local_search_budget.py
│       ├── local_search.py
│       └── prefilter.py
│
├── results/
│   └── runs/             ← experiment outputs (timestamped folders)
├── data/
│   └── raw/
│       └── wuerzburg_stadtbezirke.geojson
├── requirements.txt
└── README.md
```

---

## Output Files (per run)

Each run folder contains:

| File | Description |
|---|---|
| `summary.csv` | One row per budget × solver with objective, improvement %, runtime |
| `sweep_results.json` | Full results including chosen upgrade segment IDs |
| `upgraded_streets_summary.csv` | Street names + lengths upgraded per budget level |
| `upgraded_streets_summary_split_by_facility.csv` | Same, split by existing facility status |
| `upgraded_edges_map.gpkg` | GeoPackage for QGIS — shows upgrade locations on map |
| `figures/network_before_upgrading.png` | Network map: green = existing bike facilities |
| `figures/network_budget_<B>.png` | Per-budget map: green = existing, red = proposed upgrades |
| `meta.json` | Run configuration (paths, parameters, runtime) |

---




# run with another AOI export (example: Sanderau) (but first: rerun notebook)
python -m src.experiments.run_casestudy_innenstadt `
	--nodes-path notebooks/data/processed/wue_sanderau_nodes.csv `
	--edges-path notebooks/data/processed/wue_sanderau_edges.csv `
	--od-path notebooks/data/processed/random_od_pairs.json `
	--area-label Sanderau `
	--run-prefix wue_casestudy_sanderau

# run with full-city export (example:full WÜ) (but first: rerun notebook)
python -m src.experiments.run_casestudy_innenstadt `
	--nodes-path notebooks/data/processed/wue_full_nodes.csv `
	--edges-path notebooks/data/processed/wue_full_edges.csv `
	--od-path notebooks/data/processed/random_od_pairs.json `
	--area-label "Würzburg Full" `
	--run-prefix wue_casestudy_full
```


