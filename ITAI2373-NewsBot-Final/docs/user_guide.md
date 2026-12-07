# NewsBot 2.0 User Guide

This guide is for anyone who wants to use NewsBot 2.0. No programming experience is needed for the Colab notebooks.

## 1. What you need
- A Google account (for Google Colab and Google Drive)
- The two dataset files from Kaggle (free account): **BBC News Train.csv** from the [Learn AI BBC competition](https://www.kaggle.com/competitions/learn-ai-bbc/data) and the zip of the [News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset) (you can upload the zip as it is)
- Optional: a Kaggle API key (`kaggle.json`) for automatic downloads. Kaggle's newer settings page may show the key as text to copy instead of a file download; in that case, simply upload the dataset files instead. Keep any key private: it works like a password.

## 2. Running the notebooks (tutorial)

1. Go to [colab.research.google.com](https://colab.research.google.com) → **File > Open notebook > GitHub** and paste `https://github.com/HouseofReed/Raelon-Reed-NLP-Course`. Choose a notebook from `ITAI2373-NewsBot-Final/notebooks/`.
2. **Runtime > Change runtime type > T4 GPU** (optional, but the language models run much faster).
3. Click **Runtime > Run all**.
4. Allow access to Google Drive when asked (the datasets are saved in `MyDrive/NewsBot2` so you only download them once).
5. The first time, an upload button appears. Click **Cancel upload** if you have no `kaggle.json`; the notebook then asks for the dataset files, and you can select **BBC News Train.csv** and the News Category zip (or the unzipped `News_Category_Dataset_v3.json`) together. They are copied to Google Drive, so the other notebooks find them without asking again.

| Notebook | What you will see | Time (GPU) |
|---|---|---|
| 01 Data Exploration | Dataset sizes, quality checks, categories, articles per year, key terms | ~2 min |
| 02 Advanced Classification | Accuracy, confusion matrix, calibration, review trade-off, explanations, domain shift | ~3 min |
| 03 Topic Modeling | LDA vs NMF, interactive topic map, topic trends, sentiment trends and anomalies | ~5 min |
| 04 Language Models | Summary quality (ROUGE), headlines, semantic search, query expansion, enhancement | ~6 min |
| 05 Multilingual Analysis | Language detection, translation quality, cross-language consistency, cultural context | ~8 min |
| 06 Conversational Interface | Intent accuracy, slot extraction, a full multi-turn conversation | ~6 min |
| 07 System Integration | Full article analyses, knowledge graph, performance, edge cases, insights, tests | ~8 min |

Figures and result files are saved to `MyDrive/NewsBot2/results`.

## 3. Analyzing your own article

In notebook 07 (after the system is built), run:
```python
result = newsbot.comprehensive_analysis("Paste the article text here", title="Optional headline")
from src.utils.export import export_report
export_report(result, "my_article_report.html", fmt="html")   # download it from the file browser
```
The result contains: language, category with confidence (and a review flag if uncertain), key terms, sentiment and emotions, people/organizations/places, relationships, topics, a summary, a suggested headline, related articles and possible information gaps. Articles in Spanish, French, German, Italian or Portuguese are translated automatically.

## 4. Asking questions

```python
print(newsbot.query_interface("Show me positive technology news from 2016")["response"])
```

| You can ask | Example |
|---|---|
| Find articles | "Find articles about electric cars", "top 3 health articles since 2019" |
| Summaries | "Summarize politics coverage in 2016" |
| Sentiment | "What is the sentiment of health news?" |
| Trends | "How has climate change coverage changed over time?", "What topics are emerging?" |
| Comparisons | "Compare Apple and Google coverage", "Compare sports and politics" |
| People and organizations | "Who is Barack Obama?", "How is Barack Obama connected to Hillary Clinton?" |
| Topics | "What are the main topics in 2014?" |
| Classification | "Classify this: the central bank raised interest rates" |
| Translation | "Translate this to French" |
| Help | "What can you do?" |

**Follow-up questions work:** after "Show me technology news from 2016", you can ask "what about 2018?" or "only the negative ones". Call `newsbot.conversation.reset()` to start a new conversation.

**Time expressions** such as "this year" or "last month" are measured from the newest article in the collection (the data ends in 2022), not from today's date.

## 5. Reading the results

- **Confidence** is how sure the classifier is. Below 60%, NewsBot recommends human review.
- **Sentiment polarity** ranges from -1 (very negative) to +1 (very positive) and is the average of sentence scores. Around 0 means neutral or mixed.
- **Topics** are discovered automatically; their labels are their three most important words.
- **Information gaps** are words that related articles mention but this article does not: prompts for further research, not errors.

## 6. FAQ and troubleshooting

**The first cell asks for Google Drive access. Is that required?** It is used to store the datasets and results between notebooks. If you prefer not to, cancel and upload the two dataset files when asked; they will be kept only for that session.

**"403 Forbidden" when downloading the BBC data.** Open the [competition page](https://www.kaggle.com/competitions/learn-ai-bbc/data), click **Join Competition / I Understand and Accept**, then run the cell again.

**The upload finished but the notebook says a dataset is missing.** Make sure the file names match (`BBC News Train.csv`, `News_Category_Dataset_v3.json`, or the Kaggle zip that contains it), then run the cell again.

**A language model failed to download.** NewsBot automatically uses the lighter fallback (for example extractive summaries instead of DistilBART) and prints a warning. Rerun later or check your internet connection.

**It is slow.** Use a GPU runtime; lower `huffpost_sample_size` in `config/settings.py`; or set `NewsBot2Config(use_transformers=False)` for the fast fallbacks.

**Colab disconnected.** Run all cells again; the datasets are already cached in Drive.

**Why does a health article get a sports label?** The classifier only knows the five BBC categories. Such articles usually get low confidence and are flagged for review.

**Are my articles stored anywhere?** No. Analyses run inside your Colab session; only the result files you choose to save are written to your Drive.

**How do I run the tests?** In notebook 07 the tests run automatically, or run `python -m pytest tests -q` in the project folder.
