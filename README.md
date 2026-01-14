# BreastMNIST Coursework Project

This repository contains two reproducible pipelines for the BreastMNIST classification task and the LaTeX reports built from their outputs. Task A implements a classical SVM with configurable feature extractors, while Task B provides a CNN pipeline with training utilities and experiment automation.

## Project Organization
- `main.py`: CLI entrypoint that dispatches to Task A or Task B based on the config `task_name`.
- `A/`: Task A (SVM) code.
  - `A_config.yaml`: Default configuration for Task A.
  - `A_data.py`: Loads BreastMNIST into numpy arrays with optional offline augmentation/subsampling.
  - `A_features.py`: Feature extractors (flatten, PCA, HOG) and SVM pipeline builder.
  - `A_trainer.py`: Training/evaluation loop for SVM, learning-curve plotting, confusion matrices, metrics serialization.
  - `A_utils.py`: Utility helpers (seeding, metrics formatting, JSON/dir helpers).
  - `multi_exp.py`: Batch runner to generate all figures/tables referenced in reports.
  - `A_results/`: Time-stamped outputs from Task A runs (metrics, plots, optional model).
- `B/`: Task B (CNN) code.
  - `B_config.yaml`: Default configuration for Task B.
  - `B_data.py`: PyTorch dataloaders with optional augmentation/subsampling.
  - `B_models.py`: CNN architectures (SimpleCNN, LeNet, ResNet18 variants) and factory.
  - `B_trainer.py`: Training/evaluation loop with early stopping, checkpoints, curves, confusion matrices.
  - `B_utils.py`: Utility helpers (seeding, metrics formatting, JSON/dir helpers).
  - `B_results/`: Time-stamped outputs from Task B runs (metrics, plots, optional checkpoint).
- `Datasets/`: Download/cache target for MedMNIST BreastMNIST data.
- `Report/`: LaTeX sources (`main.tex`, `cn_2_main.tex`, `cn_main.tex`, styles) and generated PDFs/logs.
- `Code/report_assets/`: Tables/figures included by the LaTeX reports.
- `Teacher's/`, `中文论文.docx`: Supplied reference material (not used by the code).

## Requirements
Python 3.9+ with the following packages:
- Core: `numpy`, `pandas`, `pyyaml`, `matplotlib`, `joblib`
- Classical ML: `scikit-learn`, `scikit-image` (for HOG features)
- Deep Learning: `torch`, `torchvision`, `medmnist`
- Experiment linting/formatting (optional): `pylint`

Install via pip:
```bash
python3 -m pip install numpy pandas pyyaml matplotlib joblib scikit-learn scikit-image torch torchvision medmnist pylint
```

## Setup and Usage
1. Ensure `Datasets/` exists (created automatically) and run from the repo root.
2. Run both tasks sequentially with bundled configs and produce report assets (default):
   ```bash
   python main.py
   ```
   This loads `A/A_config.yaml` and `B/B_config.yaml`, saves results under `A_results/` and `B/B_results/`, and then runs `A/multi_exp.py` to regenerate report figures/tables. No CLI flags are needed.

## Outputs
- Task A runs: `A_results/<run_id>/metrics.json`, `learning_curve.png`, confusion matrices, optional `svm_pipeline.joblib`.
- Task B runs: `B_results/<run_id>/metrics.json`, `loss_curve.png`, `accuracy_curve.png`, confusion matrices, optional `best_model.pt`.
- Reports include generated figures from `Report/generated/images/` and tables from `Report/generated/tables/`.

## Notes
- BreastMNIST downloads automatically to `Datasets/BreastMNIST` if missing.
- Configs expose `subset_ratio`, augmentation toggles, model hyperparameters, and checkpoint options.
- All code comments and documentation are in English for clarity.
