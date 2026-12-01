# CrackScout experiment log

## CS-007 Phase 1 methodological repair (1 December 2026)

- **Status:** completed
- **Code:** `crackscout/cs007_repair.py`, `run_cs007_repair.py`, `tests/test_cs007_repair.py`
- **Metrics change:** `crackscout/metrics.py` now uses F1 = 2TP/(2TP+FP+FN) with F1=0 when the denominator is zero; IoU=0 when the union is empty. Historical CS-003 CSV files under `outputs/deepcrack_evaluation/` were **not** rewritten.
- **Primary outputs:** `outputs/deepcrack_cs007_repair/`
- **Smoke outputs:** `outputs/deepcrack_cs007_repair_smoke/` (B=2)
- **Seed:** 0
- **Bootstrap:** 50 selection-aware replicates (threshold re-selected each replicate). Configurable via `--n-bootstrap`. A 1000-replicate run is supported but was not required for the default deliverable.
- **Random abstention trials:** 1000
- **Operating rule:** Protocol v1.1 — coverage ≥ 0.70, minimize accepted-image mean loss (1 − F1)
- **Prior CS-007 validation** (`outputs/deepcrack_robustness_evaluation/`, `crackscout/robustness_evaluation.py`) remains the CS-006 fixed-threshold check and was not replaced.
- **Historical directories preserved:** `deepcrack_evaluation`, `deepcrack_failure_analysis`, `deepcrack_failure_visualization`, `deepcrack_quality_analysis`, `deepcrack_reliability_prediction`, `deepcrack_abstention_evaluation`, `deepcrack_robustness_evaluation`
- **Deviation:** Black-hat full-training Q25 changes because the former undefined F1 is now 0 and enters the percentile (n=300). Historical CS-005 used n=299 defined F1 only.
- **Commands:**
  - `.venv\Scripts\python.exe -m unittest discover -s tests -q`
  - `.venv\Scripts\python.exe run_cs007_repair.py --n-bootstrap 2 --n-random-trials 20 --output-dir outputs/deepcrack_cs007_repair_smoke`
  - `.venv\Scripts\python.exe run_cs007_repair.py --n-bootstrap 50 --n-random-trials 1000 --output-dir outputs/deepcrack_cs007_repair`

## CS-007 protocol-conforming analysis (1 December 2026)

- **Status:** completed
- **Primary objective:** accepted-image **failure proportion** (`research_protocol.md` section 7)
- **Secondary exploratory:** mean loss (existing `outputs/deepcrack_cs007_repair/` preserved, not overwritten)
- **Code:** `select_threshold_min_failure_risk`, `run_cs007_protocol_conforming.py`, Laplacian comparator (section 9), identity-preserving bootstrap
- **Outputs:** `outputs/deepcrack_cs007_protocol_conforming/` (smoke: `..._smoke/`)
- **Bootstrap:** B=50, `preserve_identity=True`, reduction=`absolute_failure_reduction`, seed=0
- **Reporting:** outer coverage shortfalls 8/15 under failure-proportion selection; mean-loss secondary highlights pooled adaptive coverage 0.6967
- **Duplicate audit:** paths, SHA-256, aHash, Hamming in `near_duplicate_candidates.csv`
- **Section 11:** not claimed
- **CS-008:** not started
- **Commands:**
  - `.venv\Scripts\python.exe -m unittest discover -s tests -q`
  - `.venv\Scripts\python.exe run_cs007_protocol_conforming.py --n-bootstrap 2 --output-dir outputs/deepcrack_cs007_protocol_conforming_smoke`
  - `.venv\Scripts\python.exe run_cs007_protocol_conforming.py --n-bootstrap 50 --n-random-trials 1000 --output-dir outputs/deepcrack_cs007_protocol_conforming`
