# NewsBot 2.0 Deployment Guide

NewsBot 2.0 is delivered as a Python package with Colab notebooks. This guide describes how to run it outside notebooks: as a script, as a scheduled batch job, or behind a simple web API.

## 1. Environment

- Python 3.10 or newer, 8 GB RAM minimum (16 GB recommended when all transformer models are loaded)
- Optional GPU (CUDA) for faster summarization, translation and emotion detection
- Install as described in `docs/technical_documentation.md`, section 5

## 2. Pre-building and saving models

Training takes a few minutes, so production deployments should train once and load the saved components:

```python
import joblib, pandas as pd
from config.settings import NewsBot2Config
from src.data_processing.data_validator import load_bbc, load_huffpost
from src.newsbot_system import NewsBot2System

config = NewsBot2Config()
bbc = load_bbc("data/raw/BBC News Train.csv")
hp = load_huffpost("data/raw/News_Category_Dataset_v3.json", sample_size=config.huffpost_sample_size)
newsbot = NewsBot2System(config)
newsbot.build(bbc, pd.concat([bbc, hp], ignore_index=True))
newsbot.classifier.save(config.models_dir / "news_classifier.joblib")
joblib.dump(newsbot.topics, config.models_dir / "topic_model.joblib")
```

Hugging Face models are cached automatically in `~/.cache/huggingface` after the first download.

## 3. Batch processing (scheduled job)

```python
articles = pd.read_csv("todays_articles.csv")          # columns: title, text
results = newsbot.batch_analysis(articles["text"].tolist())
results.to_csv("todays_analysis.csv", index=False)      # failures are recorded per row, not fatal
```
Schedule with cron (Linux/macOS) or Task Scheduler (Windows).

## 4. Web API (Flask example)

```python
from flask import Flask, jsonify, request
app = Flask(__name__)

@app.post("/analyze")
def analyze():
    text = (request.get_json() or {}).get("text", "")
    return jsonify(newsbot.comprehensive_analysis(text))

@app.post("/query")
def query():
    q = (request.get_json() or {}).get("query", "")
    out = newsbot.query_interface(q)
    return jsonify({"response": out["response"], "intent": out["intent"]})
```
Run with `gunicorn -w 1 -t 120 app:app` (one worker, because the models are held in memory; increase memory rather than workers). Note that conversation state is shared by one `QueryProcessor`; for multiple users, create one `QueryProcessor` per session.

## 5. Production checklist

- [ ] Train once and load saved models at startup
- [ ] Set `use_transformers` according to available hardware
- [ ] Never commit `kaggle.json` or API keys (see `config/api_keys_template.txt`)
- [ ] Log the `backends()` output at startup so fallbacks are visible
- [ ] Monitor latency (see notebook 07 performance table) and the review-flag rate; a rising review rate signals domain drift and the need to retrain
- [ ] Retrain the classifier periodically on recent, labeled articles
- [ ] Keep a human in the loop for flagged classifications and fact cross-references
