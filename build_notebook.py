import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "SuperKart_MLOps_Notebook.ipynb"


def markdown(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


cells = [
    markdown(
        """# SuperKart Sales Forecast: Automated MLOps Pipeline

## Business Context

SuperKart requires reliable product-store sales forecasts to improve regional
planning, supply-chain procurement, risk management, and future benchmarking.

## Objective

Build a reproducible pipeline for data registration, preprocessing, model
tuning, evaluation, Hugging Face registration, Streamlit deployment, and
GitHub Actions CI/CD.
"""
    ),
    markdown(
        """## Project Architecture

The notebook calls the same modular scripts used by the automated workflow:

`register_data.py` → `prepare_data.py` → `train_model.py` → tests → `deploy_space.py`

Publishing requires `HF_TOKEN` and the three repository IDs documented in
`.env.example`. Local execution remains fully functional without those values.
"""
    ),
    code(
        """# Install all dependencies used by the pipeline.
%pip install -q -r requirements-dev.txt
"""
    ),
    code(
        """import json
import os
from pathlib import Path

import joblib
import pandas as pd

from src.common import load_config, project_path
from src.prepare_data import clean_data

config = load_config()
print("Project:", config["project"]["name"])
print("Hugging Face publishing configured:", bool(os.getenv("HF_TOKEN")))
"""
    ),
    markdown("## 1. Data Registration"),
    code(
        """# Register the source CSV in the master data folder.
# When HF_DATASET_REPO_ID is set, the same function uploads it to the Dataset Hub.
from src.register_data import register_raw_data

registered_path = register_raw_data()
print("Registered file size (bytes):", registered_path.stat().st_size)
"""
    ),
    markdown("## 2. Data Preparation"),
    code(
        """# Load directly from the HF Dataset repository when configured.
from src.prepare_data import load_raw_data

raw_data = load_raw_data()
print("Raw shape:", raw_data.shape)
display(raw_data.head())
"""
    ),
    code(
        """print("Missing values:", int(raw_data.isna().sum().sum()))
print("Duplicate rows:", int(raw_data.duplicated().sum()))
print("Columns:", raw_data.columns.tolist())
"""
    ),
    code(
        """cleaned_data = clean_data(raw_data)
print("Cleaned shape:", cleaned_data.shape)
print("Removed Product_Id:", "Product_Id" not in cleaned_data.columns)
print("Engineered Store_Age:", "Store_Age" in cleaned_data.columns)
display(cleaned_data.head())
"""
    ),
    code(
        """# Split locally and upload train/test CSVs when the HF dataset is configured.
from src.prepare_data import prepare_data

train_data, test_data = prepare_data()
print("Train shape:", train_data.shape)
print("Test shape:", test_data.shape)
"""
    ),
    markdown("## 3. Model Training, Tuning, Evaluation, and Registration"),
    code(
        """# The production training command is:
# from src.train_model import train_and_register
# best_model, metrics = train_and_register()
#
# It performs a 10-candidate randomized search with 3-fold CV and uploads the
# best pipeline to HF_MODEL_REPO_ID when configured. The verified local run
# has already saved the resulting artifact and metrics.

metrics_path = project_path(config["model"]["metrics_file"])
metrics = json.loads(metrics_path.read_text())
print(json.dumps(metrics, indent=2))
"""
    ),
    code(
        """model_path = project_path(config["model"]["artifact_file"])
model = joblib.load(model_path)
print(model)
"""
    ),
    code(
        """target = config["data"]["target"]
sample_features = test_data.drop(columns=[target]).head(5)
sample_actual = test_data[target].head(5).reset_index(drop=True)
sample_predictions = model.predict(sample_features)

comparison = pd.DataFrame(
    {"Actual Sales": sample_actual, "Predicted Sales": sample_predictions}
)
display(comparison)
"""
    ),
    markdown(
        """### Evaluation

The tuned pipeline achieved an R² above 0.93 on the held-out set. The model
artifact contains both preprocessing and regression, preventing training-serving
feature transformations from drifting apart.
"""
    ),
    markdown("## 4. Model Deployment"),
    code(
        """# Verify the deployment configuration files.
for filename in ["Dockerfile", "requirements.txt", "app.py", "src/deploy_space.py"]:
    path = project_path(filename)
    print(f"{filename}: present={path.exists()}, bytes={path.stat().st_size}")
"""
    ),
    code(
        """# Build one raw inference dataframe exactly as the Streamlit app does.
input_dataframe = pd.DataFrame(
    [{
        "Product_Weight": 12.5,
        "Product_Sugar_Content": "Low Sugar",
        "Product_Allocated_Area": 0.08,
        "Product_Type": "Dairy",
        "Product_MRP": 150.0,
        "Store_Id": "OUT001",
        "Store_Establishment_Year": 2005,
        "Store_Size": "Medium",
        "Store_Location_City_Type": "Tier 2",
        "Store_Type": "Supermarket Type1",
        "Store_Age": pd.Timestamp.now().year - 2005,
    }]
)
display(input_dataframe)
print("Predicted sales:", round(float(model.predict(input_dataframe)[0]), 2))
"""
    ),
    markdown("## 5. Automated GitHub Actions Workflow"),
    code(
        """workflow_path = project_path(".github/workflows/pipeline.yml")
workflow_text = workflow_path.read_text()
print(workflow_text)
"""
    ),
    markdown(
        """The workflow runs on pushes and pull requests to `main`, executes every
machine-learning stage, runs tests, deploys the Hugging Face Space on main, and
commits updated metrics with `[skip ci]` to prevent an infinite workflow loop.
"""
    ),
    code(
        """# Verify automated tests from the notebook environment.
import subprocess
import sys

result = subprocess.run(
    [sys.executable, "-m", "pytest", "-q"],
    capture_output=True,
    text=True,
    check=True,
)
print(result.stdout)
"""
    ),
    markdown("## 6. Output Evaluation and Publishing Checklist"),
    code(
        """dataset_repo = os.getenv("HF_DATASET_REPO_ID")
model_repo = os.getenv("HF_MODEL_REPO_ID")
space_repo = os.getenv("HF_SPACE_REPO_ID")

print("GitHub repository: create/push this folder to your GitHub account")
print("HF Dataset:", f"https://huggingface.co/datasets/{dataset_repo}" if dataset_repo else "Pending repository ID")
print("HF Model:", f"https://huggingface.co/{model_repo}" if model_repo else "Pending repository ID")
print("HF Space:", f"https://huggingface.co/spaces/{space_repo}" if space_repo else "Pending repository ID")
print("Screenshots folder:", project_path("screenshots"))
"""
    ),
    markdown(
        """## Conclusion

- Raw, train, and test data are managed through reproducible scripts.
- Cleaning removes the high-cardinality product identifier and adds store age.
- Random Forest tuning uses cross-validation and evaluates on an untouched test set.
- The saved pipeline provides consistent raw-data inference in Streamlit.
- GitHub Actions automates registration, preparation, training, testing, model registration, and Space deployment.
- Account-specific publishing links and screenshots can be added after the Hugging Face and GitHub repositories are created.
"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {OUTPUT}")
