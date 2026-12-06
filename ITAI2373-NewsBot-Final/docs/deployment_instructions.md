# Deployment Instructions

The complete deployment guide is in [deployment_guide.md](deployment_guide.md). In short:

1. **Notebooks (recommended for review):** open any notebook in `notebooks/` in Google Colab and select *Runtime > Run all*. The first cell installs everything and downloads the data.
2. **Local Python:** `pip install -r requirements.txt`, `python -m spacy download en_core_web_sm`, put the two Kaggle files in `data/raw/`, then `python -m pytest tests -q`.
3. **As a service:** build the system once, save the models, and expose `comprehensive_analysis` and `query_interface` through a small web API (Flask example in the deployment guide).

No web application is deployed for this project (the optional bonus was not attempted).
