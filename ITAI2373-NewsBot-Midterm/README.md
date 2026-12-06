# NewsBot Intelligence System

**ITAI 2373: Natural Language Processing, Mid-Term Project**
**Notebook:** [Midterm_NewsBot_Intelligence_System.ipynb](Midterm_NewsBot_Intelligence_System.ipynb)

## Project Overview

The NewsBot Intelligence System is an end-to-end NLP pipeline that automatically processes, categorizes and extracts insights from news articles. It integrates the techniques from Modules 1 through 8 of the course into one working system: for any article, it predicts the news category, extracts named entities, measures sentiment and emotional tone, and generates insights that a media monitoring or business intelligence team could act on.

### Business Case

Organizations that monitor news (media companies, communications and PR teams, financial analysts and researchers) receive far more articles than people can read. NewsBot converts each unstructured article into a structured record (category, entities, sentiment) that can be routed, searched and aggregated automatically. Target users include editors who need articles routed to the correct section and analysts who track coverage of companies, people and topics.

## Dataset

- **Source:** [BBC News Classification dataset on Kaggle](https://www.kaggle.com/competitions/learn-ai-bbc/data) (file used: `BBC News Train.csv`)
- **Size:** 1,490 labeled articles; 50 exact duplicates removed, leaving **1,440 articles**
- **Categories:** Business, Entertainment, Politics, Sports, Technology
- **Notes:** Articles were published by BBC News in 2004-2005. The Kaggle text is stored in lowercase and has no separate titles, dates or sources, which affects some analyses (see Limitations).

The dataset is not included in this repository. Download it from Kaggle using the link above.

## How to Run

1. Open the notebook in [Google Colab](https://colab.research.google.com/) (File > Upload notebook).
2. Download `BBC News Train.csv` from Kaggle and upload it to the Colab session using the folder icon on the left.
3. Select **Runtime > Run all**. The full pipeline takes about 10 to 15 minutes on the Colab free tier.

All required libraries are installed by the first code cell. A list is also provided in the repository's `requirements.txt`.

## System Components

| Module | Component | What it does in NewsBot |
|--------|-----------|-------------------------|
| 1 | Real-world application | Business case, target users and value proposition |
| 2 | Text preprocessing | Cleaning, tokenization, stop word removal and lemmatization |
| 3 | TF-IDF feature extraction | Category-specific key terms, word clouds, heatmaps and parameter optimization |
| 4 | Part-of-speech analysis | Grammatical profiles and writing style differences between categories |
| 5 | Syntax and semantic analysis | Dependency parsing, sentence complexity and agent-action-patient extraction |
| 6 | Sentiment and emotion analysis | VADER sentiment, subjectivity and emotional intensity by category |
| 7 | Text classification | Naive Bayes, Logistic Regression and SVM comparison, tuning and error analysis |
| 8 | Named entity recognition | PERSON, ORG, GPE, DATE and MONEY extraction, entity network and entity-sentiment links |

## Key Findings

| Model | Test accuracy |
|-------|---------------|
| Multinomial Naive Bayes | 93.8% |
| Logistic Regression | 93.4% |
| SVM (best original model) | 94.4% |
| Tuned Linear SVM, sublinear TF-IDF (GridSearchCV) | **96.9%** |

- **Classification:** Linear models on TF-IDF features classify the articles with high accuracy. Most errors occur in multi-topic articles, most often Technology articles about company finances predicted as Business.
- **Vocabulary, not style, drives topic classification:** TF-IDF alone (96.6% cross-validated) outperformed TF-IDF combined with sentiment and length features (95.5%). Syntactic features alone reached 44.5% and sentiment features alone 37.2% (chance is 20%).
- **Distinctive vocabulary:** Each category has a clear set of key terms (for example "labour", "blair" and "election" for Politics, and "film", "award" and "oscar" for Entertainment). The word "game" ranks highly in both Sports and Technology.
- **Writing style differs by category:** Politics has the most complex sentences and the most passive voice; Sports has the shortest, simplest sentences; Business uses the most numbers.
- **Sentiment:** Entertainment is the most positive category and Politics the most negative (47% of Politics articles are labeled negative).
- **Entities:** spaCy extracted more than 42,000 entities. Sports, Politics and Entertainment are people-centered, while Business and Technology are organization-centered, and Business contains the most money references.

Detailed results, visualizations and analysis are in the notebook.

## Limitations and Future Work

- The lowercased source text weakens proper noun tagging and named entity recognition. Correctly capitalized articles or a truecasing step would improve results.
- The dataset has no Health category, no dates and a single source, so the system cannot classify health news, track trends over time or compare outlets.
- Future improvements include transformer models such as BERT, entity linking (merging "blair" and "tony blair"), aspect-based sentiment for individual entities, multi-label classification for articles that cover more than one topic, and an interactive Streamlit or Gradio dashboard.

## Author and Contributions

**Author:** Raelon Reed (individual project)

I completed this project independently, including:
- Selecting and preparing the BBC News dataset (loading, duplicate removal and data quality checks)
- Building the preprocessing pipeline and the TF-IDF, POS, syntax, sentiment and NER analyses
- Training, comparing and tuning the classification models, including error analysis
- Integrating all components into the NewsBot Intelligence System and testing it on new articles
- Writing the analysis, business insights and documentation

## Video Demonstration (Optional)

[Add the link to the video demonstration here if your team records one]

## Tools

Python, Google Colab, pandas, NumPy, scikit-learn, NLTK, spaCy, VADER, TextBlob, Matplotlib, Seaborn, WordCloud, NetworkX
