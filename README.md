# RAG: Random-Forest-Based Generative Design Framework

**Paper:** [RAG: A Random-Forest-Based Generative Design Framework for Uncertainty-Aware Design of Metamaterials with Complex Functional Response Requirements](https://arxiv.org/abs/2601.13233)

**Authors:** Bolin Chen, Dex Doksoo Lee, Wei (Wayne) Chen, Wei Chen

---

## Overview

Metamaterials design for advanced functionality often hinges on the inverse design of nonlinear and condition-dependent responses, which are described by continuous functions. Most existing design methods focus on vector-valued responses (e.g., stiffness and bandgap properties), while inverse design of functional responses remains challenging due to their high-dimensionality, the complexity of accommodating design requirements in inverse-design frameworks, and the potential non-existence or non-uniqueness of feasible solutions. Although generative design approaches have shown promise, they are often data-hungry, rely on heuristic handling of design requirements, and may generate infeasible designs due to the lack of uncertainty quantification.

To address these challenges, we introduce **RAG** (a **R**Andom-forest-based **G**enerative approach). By leveraging the small-data compatibility of random forests and reformulating the forward mapping, RAG enables data-efficient and discretization-invariant predictions of high-dimensional functional responses. During inverse design, RAG estimates the likelihood of a design directly conditioned on the design requirement, which can be flexibly specified. The likelihood estimated through the ensemble quantifies the trustworthiness of generated designs while reflecting the relative difficulty across different requirements. The one-to-many mapping is addressed through single-shot design generation by sampling from the conditional likelihood.

We demonstrate RAG on:
1. **Acoustic metamaterials** with prescribed partial passbands/stopbands (~500 training samples).
2. **Mechanical metamaterials** with targeted snap-through responses — RAG achieves competitive performance using only **40% of the training data** required by neural networks (~1,057 samples), benchmarked against neural networks on a public mechanical metamaterial dataset with nonlinear stress-strain relations.

Overall, RAG provides a lightweight, trustworthy pathway to inverse design involving functional responses, expensive simulations, and complex design requirements, beyond metamaterials.

---

## Repository Structure

```
.
├── Acoustic Metamaterial/
│   ├── Data_processing.ipynb          # Preprocess raw simulation CSVs → band_info_2D.csv
│   ├── rf_forward.ipynb               # Step 1: Train RF surrogate (forward model)
│   ├── rf_inverse.ipynb               # Step 2: Inverse design via MCMC sampling
│   ├── inverse.py                     # MCMC and likelihood functions (used by rf_inverse.ipynb)
│   ├── utils_acoustic.py              # Band diagram analysis utilities
│   ├── config_regression.json         # Hyperparameters and example target specification
│   ├── band_info_2D.csv               # Preprocessed training dataset (18MB)
│   └── original_dataset_acoustic_metamaterial/  # Raw FEM simulation results
│
├── Mechanical Metamaterial/
│   ├── Data_processing.ipynb          # Preprocess raw data for RF training
│   ├── rf_forward.ipynb               # Step 1: Train RF surrogate (forward model)
│   ├── rf_inverse_by_forward_regression.ipynb  # Step 2: Inverse design via MCMC
│   ├── inverse.py                     # MCMC and likelihood functions
│   ├── forward.py                     # Forward prediction utilities
│   ├── utils.py                       # Stress-strain property extraction
│   ├── config_regression.json         # Hyperparameters and dataset paths
│   └── dataset_mechanical_metamaterial/
│       ├── stress_strain_training_data.csv   # Training dataset (3.6MB)
│       └── stress_strain_testing_data.csv    # Testing dataset (410KB)
│
├── requirements.txt
├── environment.yml
└── LICENSE
```

---

## Installation

**Option 1: conda (recommended)**
```bash
conda env create -f environment.yml
conda activate rag-metamaterials
```

**Option 2: pip**
```bash
pip install -r requirements.txt
```

---

## Quick Start

### Case Study 1: Acoustic Metamaterials

**Goal:** Generate acoustic metamaterial designs satisfying prescribed stopband/passband requirements.

1. **(Optional) Data preprocessing** — skip if using the provided `band_info_2D.csv`:
   ```
   Run: Acoustic Metamaterial/Data_processing.ipynb
   ```

2. **Train the forward surrogate model** (~60 seconds):
   ```
   Run: Acoustic Metamaterial/rf_forward.ipynb
   Output: results_rf_regression/forest.joblib  (not tracked in git; re-train locally)
   ```

3. **Run inverse design** — generates designs satisfying the target specification in `config_regression.json`:
   ```
   Run: Acoustic Metamaterial/rf_inverse.ipynb
   ```

To change the target bandgap requirements, edit the `stopband` and `passband` fields in `Acoustic Metamaterial/config_regression.json`.

---

### Case Study 2: Mechanical Metamaterials

**Goal:** Generate mechanical metamaterial designs with a targeted snap-through stress-strain response.

1. **(Optional) Data preprocessing:**
   ```
   Run: Mechanical Metamaterial/Data_processing.ipynb
   ```

2. **Train the forward surrogate model** (~3 seconds at 40% data fraction):
   ```
   Run: Mechanical Metamaterial/rf_forward.ipynb
   Output: results_rf_regression/forest.joblib  (not tracked in git; re-train locally)
   ```

3. **Run inverse design:**
   ```
   Run: Mechanical Metamaterial/rf_inverse_by_forward_regression.ipynb
   ```

---

## Pre-trained Models

The trained Random Forest models (`forest.joblib`) are **not included** in this repository due to file size (~2.1 GB for the acoustic model). To obtain the models:

- **Re-train locally** by running `rf_forward.ipynb` in either case study directory. Training takes approximately 60 seconds (acoustic) and 3 seconds (mechanical at 40% data fraction).

---

## Reproducing Paper Results

| Figure/Result | Notebook | Key config |
|---|---|---|
| Acoustic forward model (R²=0.9988) | `Acoustic Metamaterial/rf_forward.ipynb` | `num_estimators=100`, full dataset |
| Acoustic inverse design (bandgap examples) | `Acoustic Metamaterial/rf_inverse.ipynb` | `config_regression.json` |
| Mechanical forward model (MAPE=0.0349) | `Mechanical Metamaterial/rf_forward.ipynb` | `max_depth=25`, full dataset |
| Mechanical data efficiency (40% threshold) | `Mechanical Metamaterial/rf_forward.ipynb` | Data efficiency sweep cell |
| Mechanical inverse design | `Mechanical Metamaterial/rf_inverse_by_forward_regression.ipynb` | — |

---

## Citation

```bibtex
@article{chen2026rag,
  title   = {{RAG}: A Random-Forest-Based Generative Design Framework for
             Uncertainty-Aware Design of Metamaterials with Complex
             Functional Response Requirements},
  author  = {Chen, Bolin and Lee, Dex Doksoo and Chen, Wei and Chen, Wei},
  journal = {arXiv preprint arXiv:2601.13233},
  year    = {2026}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
