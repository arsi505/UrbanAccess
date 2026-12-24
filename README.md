# UrbanAccess

**Population-Aware Multi-Scenario Frequent Pattern Selection for Urban Accessibility Deficiencies**

UrbanAccess is an undergraduate research project investigating how frequent pattern mining and collective coverage optimization can identify recurring combinations of urban service accessibility deficiencies across transportation modes and census tracts.

## 1. Research Problem and Motivation

Access to essential services—grocery stores, healthcare facilities, education, and social support—varies widely across urban neighborhoods and travel modes. A census tract with adequate driving access may still experience poor walking or cycling access within a fixed travel-time threshold.

Conventional frequent pattern mining ranks recurring deficiency combinations individually by unweighted support. This approach has three practical limitations for urban planning analysis:
- Highly ranked patterns often overlap and repeatedly cover the same neighborhoods.
- Unweighted tract counts ignore differences in resident population exposure.
- Evaluating a single travel mode can overlook deficiencies that appear under other modes.

UrbanAccess addresses these limitations through the **Population-Aware Multi-Scenario Pattern Selection (PAMPS)** framework, which integrates exact frequent itemset mining with population-weighted collective union coverage across walking, cycling, and driving scenarios.

## 2. Dataset

This project uses the **Spatial Access of America** dataset published by Verma, Mittal, and Ukkusuri:
- **Research Article:** *Spatial Access of America: Multiple indicators of accessibility to opportunities*, *Scientific Data*, vol. 12, art. 1223, 2025. DOI: `https://doi.org/10.1038/s41597-025-05440-8` (article license: `CC BY-NC-ND 4.0`).
- **Dataset Archive (v1):** Figshare repository, DOI: `https://doi.org/10.6084/m9.figshare.28330463.v1` (dataset license: `CC BY 4.0`).

Raw source archives are intentionally excluded from this repository. After verifying integrity and applying deterministic cleaning:
- **50** source urban areas were audited; **Louisville** (281 tracts) was excluded due to 60 missing Social Support metrics.
- **49** eligible urban areas remain (**37,360** city-specific census tract records, **37,344** unique tract GEOIDs, **301** zero-population tracts).
- Two geographically overlapping city pairs (Bridgeport–New York and Phoenix–Tucson; 16 shared GEOIDs) are grouped together, forming **47** connected geographical evaluation groups.
- **81** binary deficiency transaction datasets are constructed (75 core mode × travel-time × percentile scenarios plus 6 sensitivity configurations).

## 3. Proposed Methodology

For each city, service category, and scenario (mode and travel-time threshold), cumulative-opportunity accessibility scores are classified using a city-relative percentile cutoff (35th percentile in the primary configuration, inclusive `<=`). This defines *relative* within-city accessibility deficiencies rather than official absolute deprivation standards.

The workflow separates training and evaluation strictly:
1. **Frequent pattern mining:** Custom implementations of Apriori and FP-Growth (verified against exhaustive enumeration and `mlxtend`) mine length-`l` deficiency itemsets on training partitions (`min_support = 0.05`).
2. **Collective coverage selection:** Rather than ranking patterns individually, a budget of `k` patterns is selected to maximize the union of covered tract populations across scenarios:
   - **PAMPS-Mean (`M01`):** Maximizes mean population-weighted union coverage across walking, cycling, and driving.
   - **PAMPS-Worst (`M02`):** Maximizes minimum (worst-case) population-weighted union coverage across the three scenarios.
3. **Exact enumeration:** Because the primary four-service vocabulary yields at most `C(4, 2) = 6` pairs and `C(6, 2) = 15` candidate combinations at `k = 2`, exact enumeration is fast, deterministic, and provably optimal.

![UrbanAccess methodology architecture](results/figures/F01_methodology_architecture.png)

## 4. Experimental Setup

- **Primary scenarios:** Walking, cycling, and driving at 30 minutes, 35th-percentile threshold (`inclusive_le`, zero-population tracts retained).
- **Mining & budget:** `min_support = 0.05`, pattern length `l = 2`, selection budget `k = 2`.
- **Evaluation design:** 47-fold leave-one-geographical-group-out cross-validation with zero city or GEOID leakage between training and evaluation partitions.
- **Baselines (identical candidate pools and budgets):**
  - `B01` Random selection (`seed=42` plus exact expectation over all 15 combinations)
  - `B02` Unweighted support ranking (walking only)
  - `B03` Population-weighted support ranking (walking only)
  - `B04` Single-scenario exact population coverage (walking only)
  - `B05` Unweighted multi-scenario exact union coverage (all three modes)
- **Sensitivity and ablations:** Modes (`E05`), travel-time thresholds 15–90 min (`E06`), percentiles P20–P40 and strict/zero-pop policies (`E07`), pattern length/budget (`E08`), and matched pairwise ablations (`E09`), totaling 5,609 planned entries (5,076 feasible selections, 188 scientifically justified infeasible `len=4, k=2` entries, 329 reused primary evaluations, 16 non-selection checks).

## 5. Key Results

### Primary Benchmark Comparison (`N = 49` Cities, `l = 2, k = 2`)

| Method | Worst-Case Coverage | Mean Coverage | Pairwise Redundancy |
| :--- | :---: | :---: | :---: |
| `B01` Random (sampled, `seed=42`) | 0.3467 | 0.4257 | 0.7226 |
| `B01` Random (exact 15-combo expectation, `N=47` groups) | 0.3461 | 0.4071 | — |
| `B02` Support ranking (walking) | 0.3364 | 0.4451 | 0.6931 |
| `B03` Weighted support ranking (walking) | 0.3364 | 0.4451 | 0.6931 |
| `B04` Single-scenario exact (walking) | 0.3364 | 0.4451 | 0.6931 |
| `B05` Unweighted multi-scenario exact | **0.3827** | **0.4606** | **0.5955** |
| `M01` PAMPS-Mean | **0.3827** | **0.4606** | **0.5955** |
| `M02` PAMPS-Worst | **0.3827** | **0.4606** | **0.5955** |

### Principal Findings

- **Collective multi-scenario gain:** Relative to conventional support ranking (`B02`–`B04`), `M01`, `M02`, and `B05` raise city-macro worst-case population coverage from **0.3364** to **0.3827** (**+4.63 pp**, +13.77% relative; 44 of 49 cities improved) and reduce mean pairwise redundancy from **0.6931** to **0.5955** (**-9.76 pp**).
- **Geographical-group estimate (`N = 47`):** Pairing overlapping cities gives a mean difference of **+4.62 pp** (+13.73% relative; 42 wins, 5 losses), with a conditional 95% group-block bootstrap interval of **[+3.31, +6.09] pp** (`10,000` resamples, `seed=42`).
- **Strongest baseline match:** `M01`, `M02`, and unweighted `B05` select identical pattern pairs across all 47 primary folds. Matched ablations confirm that **collective multi-scenario union coverage**—not population weighting alone—drives the primary improvement.
- **Negative city-level outcomes:** Five held-out cities declined relative to `B02`: Bridgeport (-3.45 pp), Hartford (-2.25 pp), Providence (-2.02 pp), Jacksonville (-0.51 pp), and Buffalo (-0.0026 pp). See `results/tables/T10_negative_cities.csv`.
- **Mean vs. worst-case sensitivity:** Across 1,128 configuration-fold pairs, 47 (`E08_len4_k2`) are jointly infeasible (`|P| = 1 < k = 2`). Across the **1,081 feasible comparisons**, `M01` and `M02` agree on **893 (82.61%)** and diverge on **188 (17.39%)** under larger pattern lengths, higher budgets, or strict percentile thresholds (`results/tables/d10_corrected_T09_mean_worst_agreement.csv`).

## 6. Selected Visualizations

Geographical coverage of the 50 audited U.S. urban areas (49 eligible, 1 excluded):

![Geographical distribution of audited urban areas](results/figures/F02_geographical_distribution.png)

Primary seven-method comparison and city-level paired differences (`M01` minus `B02`):

![Primary benchmark comparison](results/figures/F06_primary_benchmark.png)

![City-level paired differences](results/figures/F08_city_paired_differences.png)

Matched pairwise ablations isolating collective multi-scenario union optimization, and travel-time sensitivity:

![Matched pairwise ablations](results/figures/F14_matched_ablations.png)

![Travel-time threshold sensitivity](results/figures/F11_travel_time_sensitivity.png)

Additional verified figures are stored under `results/figures/`: `F04_pattern_support_heatmap.png`, `F09_effect_sizes_forest.png`, and `F15_mean_worst_agreement.png`.

## 7. Installation and Reproduction

Tested on **Windows (AMD64, Python 3.11.9, CPU-only, 16 GB RAM)**.

```powershell
# 1. Clone the repository and create a virtual environment
git clone https://github.com/<your-username>/UrbanAccess.git
cd UrbanAccess
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

Download `access.zip` and `access_metrics.csv` from the official Figshare archive (`https://doi.org/10.6084/m9.figshare.28330463.v1`) and place both files in `data/raw/`.

```powershell
# 2. Run the full end-to-end reproduction pipeline into an isolated workspace
powershell -ExecutionPolicy Bypass -File .\scripts\reproduce_all.ps1 -OutputWorkspace ..\UrbanAccess_Repro

# 3. Run code linting (works without raw data)
.\.venv\Scripts\ruff.exe check src tests scripts experiments
```

Expected raw input checksums (SHA-256):
- `access.zip`: `A63ED1170696AFEA453EE05A86D099D72B314633752AE85F90B4D22084B8542C` (`345,789,829` bytes)
- `access_metrics.csv`: `92129FB81326D9B05E88693187F2E6D27CDBD7FC46157CD31EF32E25EF1FAFC6` (`29,991` bytes)

After running the pipeline (which regenerates all data, experiments, statistics, figures, and tables), the complete automated test suite (`72` tests) can be run with `.\.venv\Scripts\pytest.exe -v`.

## 8. Repository Structure

```text
UrbanAccess/
├── configs/                # YAML configurations and frozen experiment protocol
├── data/                   # Empty placeholders (raw/processed data excluded from Git)
├── experiments/            # Historical reproduction adapters
├── results/
│   ├── figures/            # 9 verified PNG research figures
│   └── tables/             # 10 compact verified CSV result tables
├── scripts/                # Pipeline runners (D01–D10), setup, and reproduction entry point
├── src/urbanaccess/        # Installable Python package (mining, baselines, PAMPS, eval, stats, viz)
├── tests/                  # Automated unit and integration test suite
├── pyproject.toml          # Package metadata, pytest, and ruff configuration
├── requirements.txt        # High-level dependency specifications
└── requirements.lock       # Exact pinned Python 3.11.9 dependency versions
```

## 9. Limitations

- Deficiencies are defined relative to each city's 35th percentile rather than absolute service-adequacy or socioeconomic deprivation standards.
- The primary vocabulary includes four service categories (`|P| <= 6` pairs), which limits generalization to larger high-dimensional pattern spaces.
- All 49 evaluated cities were inspected during earlier exploratory work; grouped cross-validation folds share overlapping training sets, so bootstrap intervals and p-values should be interpreted as exploratory.
- PAMPS does not outperform the strongest unweighted multi-scenario baseline (`B05`) under the primary configuration, and five cities show negative held-out differences.
- Findings describe non-causal co-occurrences within 49 U.S. urban areas and have not been independently replicated on non-U.S. cities.
- Reproduction has been verified on Windows (Python 3.11.9); Linux and macOS environments have not been tested.

## 10. References and Acknowledgments

- R. Verma, S. Mittal, and S. V. Ukkusuri, "Spatial Access of America: Multiple indicators of accessibility to opportunities," *Scientific Data*, vol. 12, art. 1223, 2025. `https://doi.org/10.1038/s41597-025-05440-8`
- R. Verma, S. Mittal, and S. V. Ukkusuri, "Spatial Access of America (Figshare Dataset v1)," *figshare*, 2025. `https://doi.org/10.6084/m9.figshare.28330463.v1`
- R. Agrawal and R. Srikant, "Fast Algorithms for Mining Association Rules in Large Databases," *Proc. VLDB*, pp. 487–499, 1994.
- J. Han, J. Pei, and Y. Yin, "Mining frequent patterns without candidate generation," *Proc. ACM SIGMOD*, pp. 1–12, 2000. `https://doi.org/10.1145/335191.335372`
- S. Khuller, A. Moss, and J. Naor, "The budgeted maximum coverage problem," *Information Processing Letters*, vol. 70, no. 1, pp. 39–45, 1999. `https://doi.org/10.1016/s0020-0190(99)00031-9`
- A. Krause, H. B. McMahan, C. Guestrin, and A. Gupta, "Robust Submodular Observation Selection," *JMLR*, vol. 9, pp. 2761–2801, 2008.
- D. R. Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure," *Ecography*, vol. 40, no. 8, pp. 913–929, 2017. `https://doi.org/10.1111/ecog.02881`
- C. Nadeau and Y. Bengio, "Inference for the Generalization Error," *Machine Learning*, vol. 52, no. 3, pp. 239–281, 2003. `https://doi.org/10.1023/a:1024068626366`

Original project source code is maintained independently of the third-party *Spatial Access of America* dataset (`CC BY 4.0`). No source-code license file has been added pending repository owner selection.
