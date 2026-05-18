# Green AI

## Quick Start

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
# Clone & set up
source .venv/bin/activate # optional – uv run handles this automatically
uv sync # creates .venv and installs all dependencies
```

### Run experiments

```bash
uv run main.py
```

Results are saved to `experiment_results.json`.

### Format code

```bash
uv run ruff format main.py
```

Or press `Ctrl + Shift + I` in VS Code.

## Datasets

Downloaded automatically via [kagglehub](https://github.com/Kaggle/kagglehub) on first run.

| Dataset | Target column | Task |
|---------|--------------|------|
| [Adult Income](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset/data) | `income` (≤50K / >50K → 0/1) | Binary classification |
| [COMPAS Recidivism](https://www.kaggle.com/datasets/danofer/compass) | `Two_yr_Recidivism` | Binary classification |
| [Heart Disease Cleveland](https://www.kaggle.com/datasets/ritwikb3/heart-disease-cleveland) | `target` | Binary classification |

## Experiment Configuration

All experiment parameters live in `training_strategies.py`:

| Parameter | Values | Description |
|-----------|--------|-------------|
| **Architecture** | `mlp_3`, `mlp_5`, `mlp_10` | Number of hidden layers (128 units each) |
| **Data volume** | 100%, 80%, 60%, 40%, 20% | Fraction of training data used |
| **Pruning strategy** | `random`, `static` | How the subset is selected |
| **Seeds** | 42, 123, 456 | For reproducibility across runs |

This gives 3 datasets × 3 architectures × 5 volumes × 2 strategies × 3 seeds = 270 runs.


All [exact environmental impacts](https://docs.codecarbon.io/latest/reference/output/) are measured by [CodeCarbon](https://github.com/mlco2/codecarbon) during training.

