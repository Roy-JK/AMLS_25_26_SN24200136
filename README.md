# AMLS 23-24 Coursework Scaffold

This project provides two atomic training pipelines for the BreastMNIST dataset:

- **Task A (SVM)**: Classical pipeline with configurable feature extraction (flatten/PCA/HOG) and an SVM classifier. Produces a learning curve instead of epoch loss.
- **Task B (CNN)**: PyTorch pipeline with configurable CNN architectures, full train/val/test loop, early stopping, and checkpointing.

## Repository Layout
```
├── A/                   # Task A: SVM
│   ├── A_config.yaml
│   ├── A_data.py, A_features.py, A_trainer.py, A_utils.py
│   └── A_results/      # Outputs (folder names like experiment_mmddhhmmss)
├── B/                   # Task B: CNN
│   ├── B_config.yaml
│   ├── B_data.py, B_models.py, B_trainer.py, B_utils.py
│   └── B_results/      # Outputs (folder names like experiment_mmddhhmmss)
├── Datasets/
│   └── BreastMNIST/     # MedMNIST cache/download target
├── main.py              # Entry point (dispatch only)
└── README.md
```

## Dependencies
- Python 3.9+
- Core: `numpy`, `pandas` (optional for later aggregation), `pyyaml`, `matplotlib`, `scikit-learn`, `joblib`
- SVM extras: `scikit-image` (only if HOG is selected)
- CNN: `torch`, `torchvision`, `medmnist`

Install with:
```bash
pip install numpy pyyaml matplotlib scikit-learn joblib scikit-image torch torchvision medmnist
```

## Running Experiments
Run everything from the project root:
```bash
# Run Task A then Task B sequentially using bundled configs
python main.py
```
`main.py` automatically loads `A/A_config.yaml` and `B/B_config.yaml` and dispatches by `task_name`. Adjust configs to change behavior.

## Outputs
Each run creates a time-stamped folder under `A_results/` or `B_results/` containing:
- `metrics.json`: configuration snapshot, dataset info, accuracy/precision/recall/F1 (2 decimal precision), and losses.
- Plots: `learning_curve.png` (SVM) or `loss_curve.png` + `accuracy_curve.png` (CNN).
- Optional model artifacts: `svm_pipeline.joblib` or `best_model.pt` if enabled in the config.

## Notes
- BreastMNIST is auto-downloaded to `Datasets/BreastMNIST` via `medmnist` on first use.
- `subset_ratio` lets you down-sample the training set for budget-controlled experiments.
- All code and comments are kept in English; discussion and guidance can be in Chinese.
