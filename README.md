# SonoSeg

Speckle-aware breast ultrasound segmentation study on BUSI. Work in progress: no results yet.

## Setup on Windows (PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
ruff check .
mypy
pytest -q
```

If activation is blocked, run this once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## Data

BUSI: Al-Dhabyani et al., "Dataset of breast ultrasound images", Data in Brief, 2020. Download it
from Kaggle, check the licence on the dataset page, and extract it into `data/raw/`. Raw images are
not committed to this repo.

## Phase 1: data audit

Locally:

```powershell
python scripts/run_audit.py --data-root data/raw
```

On Kaggle (add the BUSI dataset as notebook input, and turn on Internet in settings):

```python
!git clone https://github.com/Anurag-YadavIIH/sonoseg.git
%cd sonoseg
!pip install -q -e .
!python scripts/run_audit.py --data-root /kaggle/input
```

The loader searches under `--data-root` for the `benign`, `malignant` and `normal` folders, so
the exact Kaggle path does not matter. Then download `reports/` from the notebook output and
commit it. Outputs:

- `reports/data_audit.md`: the report
- `reports/audit/folds.csv` and its `.sha256`: the grouped folds every later phase uses
- `reports/audit/images.csv`, `near_duplicate_pairs.csv`, `leakage.csv`
- `reports/figures/audit_*.png`: check sheets to review by eye
