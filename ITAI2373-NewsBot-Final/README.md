# NewsBot 2.0: News Intelligence System

**ITAI 2373 Natural Language Processing · Final Project · Raelon Reed (individual project)**

NewsBot 2.0 is a news analysis platform that classifies articles, discovers topics and trends, tracks sentiment over time, maps the people and organizations in the news, summarizes coverage, works across languages, and answers questions in plain English. It builds on my midterm NewsBot and integrates every course module (1-12).

> **Try it:** open any notebook in Google Colab, run the first cell, and follow the prompts. The setup cell clones this repository, installs everything, and downloads the datasets once into your Google Drive.

---

## What NewsBot 2.0 can do

| Module | Capability | How it works |
|---|---|---|
| **A. Content Analysis** | Classification with confidence, multi-label output and a human-review flag | Soft-voting ensemble (calibrated linear SVM, logistic regression, complement Naive Bayes) on sublinear TF-IDF |
| | Explanations for every prediction | Term contributions and the most similar training articles |
| | Topic discovery and topic evolution | LDA and NMF compared by NPMI coherence; topic shares per year; emerging and declining topics |
| | Sentiment and emotion over time | Sentence-level VADER (fixes saturation seen in the midterm), emotion model, aspect sentiment, anomaly detection |
| | Entity relationship mapping | spaCy NER, entity linking ("blair" -> "tony blair"), dependency-based relations, knowledge graph |
| **B. Language Models** | Summaries and headlines | TextRank (extractive) and DistilBART (abstractive), evaluated with ROUGE |
| | Semantic search, query expansion, clustering | Sentence embeddings (all-MiniLM-L6-v2) with metadata filters |
| | Content enhancement | Entity background, related coverage, statistical context, information gaps |
| **C. Multilingual** | Language detection, translation, cross-lingual comparison | langdetect + function-word profiles, MarianMT (OPUS-MT), round-trip chrF quality, consistency experiment, cultural expressions |
| **D. Conversation** | Natural-language questions with follow-ups | Intent classifier (10 intents), slot extraction (category, sentiment, dates, entities), conversation memory |

Every component has a lightweight fallback, so the system still runs (with simpler methods) if a large model cannot be downloaded.

## Results at a glance

All numbers come from the final Google Colab run (December 2026); details are in each notebook's Findings section.

| Component | Metric | Result |
|---|---|---|
| Classification (BBC test split, 288 articles) | Accuracy / macro F1 | 97.6% / 0.976 (5-fold CV: 97.8% ± 1.1) |
| Calibration and review flag | ECE; accuracy of automatic decisions at threshold 0.60 | 0.058; 98.9% with 5.6% sent to review (57% of errors caught) |
| Domain shift (BBC model on 899 HuffPost articles) | Accuracy; accuracy when confident | 54.5%; 84.1% (74% flagged for review) |
| Topic modeling (8,008 HuffPost articles) | Best model, NPMI coherence, diversity | NMF, 15 topics, 0.129, 0.913 |
| Summarization (50 CNN/DailyMail articles) | ROUGE-1 / 2 / L | DistilBART 0.339 / 0.149 / 0.250 vs Lead-3 0.287 / 0.128 / 0.215 |
| Semantic search | Precision@10 (8 queries) | 0.79 with MiniLM embeddings vs 0.56 with LSA |
| Language detection | Accuracy at 3 / 12 / 40 words | 55% / 93% / 100% |
| Cross-lingual consistency (ES, FR, DE) | Category agreement; round-trip chrF | 100%; 75.0 to 83.2 |
| Conversation | Intent accuracy on 40 hand-written queries; multi-turn task completion | 92.5%; 9 of 9 turns |
| Integration | Knowledge graph; edge cases; tests | 883 entities and 2,497 relationships; 9 of 9 handled; 35 of 35 tests pass |

![Summarization quality](reports/figures/rouge_comparison.png)

## Repository structure

```
ITAI2373-NewsBot-Final/
├── README.md                      # this file
├── requirements.txt               # dependencies
├── config/
│   ├── settings.py                # all settings in one place (NewsBot2Config)
│   └── api_keys_template.txt      # template only, no real keys
├── src/
│   ├── newsbot_system.py          # NewsBot2System: the orchestrator
│   ├── data_processing/           # preprocessing, features, data loading and validation
│   ├── analysis/                  # classifier, sentiment, NER and knowledge graph, topic models
│   ├── language_models/           # summarizer, semantic search, content enhancement
│   ├── multilingual/              # language detection, translation, cross-lingual analysis
│   ├── conversation/              # intent classifier, query processor, response generator
│   └── utils/                     # visualization, evaluation, export, Colab setup
├── notebooks/                     # 01-07: run in order in Google Colab
├── tests/                         # pytest suite (35 tests)
├── data/                          # raw/processed/models/results (datasets are not committed)
├── docs/                          # technical docs, user guide, API reference, deployment, contributions
└── reports/                       # executive summary, technical report, presentation (PDF)
```

## Quick start

**Google Colab (recommended)**
1. Open a notebook from `notebooks/` in Colab (File > Open notebook > GitHub, paste this repository's URL).
2. Choose *Runtime > Change runtime type > T4 GPU* (faster language models).
3. Run the first cell. On the first run you are asked for your `kaggle.json` key; the datasets are then cached in `MyDrive/NewsBot2`.
4. Run the notebooks in order: 01 Data Exploration, 02 Classification, 03 Topic Modeling, 04 Language Models, 05 Multilingual, 06 Conversational Interface, 07 System Integration.

**Python code**
```python
import pandas as pd
from config.settings import NewsBot2Config
from src.data_processing.data_validator import load_bbc, load_huffpost
from src.newsbot_system import NewsBot2System

bbc = load_bbc("data/raw/BBC News Train.csv")
hp = load_huffpost("data/raw/News_Category_Dataset_v3.json", sample_size=8000)
newsbot = NewsBot2System(NewsBot2Config())
newsbot.build(labeled_df=bbc, collection_df=pd.concat([bbc, hp], ignore_index=True))

analysis = newsbot.comprehensive_analysis("Paste any news article here ...")
answer = newsbot.query_interface("Show me positive technology news from 2016")
print(answer["response"])
```

**Run the tests:** `python -m pytest tests -q`

## Data

| Dataset | Source | Used for |
|---|---|---|
| BBC News Classification (1,490 articles, 5 categories, 2004-2005) | [Kaggle: learn-ai-bbc](https://www.kaggle.com/competitions/learn-ai-bbc/data) | Classification, NER, summarization |
| News Category Dataset (HuffPost, 2012-2022, sampled to 8,000) | [Kaggle: rmisra/news-category-dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset) | Topic evolution, sentiment trends, conversation |
| CNN/DailyMail (50 test articles with human summaries) | [Hugging Face: abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail) | Summarization evaluation only |

The datasets are not stored in this repository; the notebooks download them.

## Documentation

- [Technical documentation](docs/technical_documentation.md): architecture, design decisions, evaluation, configuration manual
- [User guide](docs/user_guide.md): step-by-step usage, example questions, FAQ and troubleshooting
- [API reference](docs/api_reference.md): every class and function
- [Deployment guide](docs/deployment_guide.md): running NewsBot as a service
- [Individual contributions and AI assistance](docs/individual_contributions.md)

## Individual contribution summary

This was an individual project: I was responsible for the design, implementation, evaluation and documentation of every module. Details, including how AI assistance was used, are in [docs/individual_contributions.md](docs/individual_contributions.md).

## Acknowledgements

Open-source libraries: scikit-learn, NLTK (VADER), spaCy, Hugging Face Transformers and Sentence-Transformers, Helsinki-NLP OPUS-MT models, langdetect, NetworkX, pandas, matplotlib, seaborn and plotly. Datasets from Kaggle and Hugging Face as listed above.
