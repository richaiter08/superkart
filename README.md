# SuperKart Sales Forecast MLOps

End-to-end MLOps project for predicting `Product_Store_Sales_Total`.

## Structure

```text
SuperKart_MLOps/
├── .github/workflows/pipeline.yml
├── data/
├── artifacts/
├── screenshots/
├── src/
├── tests/
├── app.py
├── Dockerfile
├── config.yaml
├── requirements.txt
└── SuperKart_MLOps_Notebook.ipynb
```

## Local workflow

```bash
python -m pip install -r requirements-dev.txt
python src/register_data.py
python src/prepare_data.py
python src/train_model.py
pytest -q
streamlit run app.py
```

When Hugging Face variables are configured, scripts download/upload the dataset,
register the model, and publish the Streamlit Docker Space. Without them, the
pipeline runs locally and reports which publishing step was skipped.

## Required secrets

- `HF_TOKEN`
- `HF_DATASET_REPO_ID`
- `HF_MODEL_REPO_ID`
- `HF_SPACE_REPO_ID`

Add the same values to GitHub Actions repository secrets for CI/CD.

## Evidence

After publishing, add:

- GitHub repository URL
- Hugging Face Dataset URL
- Hugging Face Model URL
- Hugging Face Space URL
- Workflow and Streamlit screenshots under `screenshots/`
