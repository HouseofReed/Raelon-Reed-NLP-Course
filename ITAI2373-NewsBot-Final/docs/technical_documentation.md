# NewsBot 2.0 Technical Documentation

**Author:** Raelon Reed · ITAI 2373 Natural Language Processing · Final Project

## 1. Architecture overview

NewsBot 2.0 is organized as four analysis modules around a shared data-processing layer, coordinated by one orchestrator class (`src/newsbot_system.py: NewsBot2System`).

![Architecture](../reports/figures/architecture.png)

```
            ┌──────────────────────── NewsBot2System (orchestrator) ────────────────────────┐
 input ──►  │ Data processing: TextPreprocessor · DataValidator · FeatureExtractor           │
 (article,  │        │                                                                        │
 question,  │        ├─► A. Content analysis: NewsClassifier · SentimentAnalyzer ·            │ ──► analysis report,
 any        │        │                       EntityRelationshipMapper · TopicModeler         │     answers, insights,
 language)  │        ├─► B. Language models: IntelligentSummarizer · SemanticSearchEngine ·  │     exports
            │        │                       ContentEnhancer                                  │
            │        ├─► C. Multilingual:    LanguageDetector · Translator ·                  │
            │        │                       CrossLingualAnalyzer                             │
            │        └─► D. Conversation:    IntentClassifier · QueryProcessor ·              │
            │                                ResponseGenerator                                │
            └──────────────────────────────────────────────────────────────────────────────┘
```

### 1.1 Data flow for one article (`comprehensive_analysis`)
1. **Validate input** (at least five words).
2. **Detect language.** If the text is reliably non-English, translate it to English with MarianMT and record cultural expressions found in the original.
3. **Classify** (category, confidence, alternatives, multi-label set, review flag, key terms, similar training articles).
4. **Sentiment** at sentence level, plus emotions and aspect sentiment for each detected entity.
5. **Entities and relationships** (spaCy NER, entity linking, dependency patterns).
6. **Topics** (distribution over the fitted NMF topics).
7. **Summary and headline** (DistilBART when available, TextRank otherwise).
8. **Enhancement** (entity background, related coverage, statistical context, information gaps).

Each step runs inside its own error handler: if one component fails, the analysis returns everything else and lists the failure under `errors`.

### 1.2 Data flow for a question (`query_interface`)
`IntentClassifier` → slot extraction → follow-up detection and slot merging (`ConversationState`) → the matching `NewsBot2System` capability (`search_articles`, `summarize_articles`, `sentiment_summary`, `trend_summary`, `compare_coverage`, `entity_info`, `topics_overview`, `translate`, `classify_text`) → `ResponseGenerator`.

### 1.3 Building the system (`build`)
`build(labeled_df, collection_df)` trains the classifier on the labeled BBC articles, computes sentence-level sentiment for the whole collection (BBC + HuffPost), fits the topic model, encodes the collection for semantic search, builds the knowledge graph from up to 3,000 articles, indexes entities for the enhancer, and trains the intent classifier. The returned report lists timings and the backend each component is using.

## 2. Component design

### 2.1 Data processing (`src/data_processing`)
- **TextPreprocessor**: unicode normalization; removal of HTML, URLs, e-mails and handles; tokenization; stop words (scikit-learn list plus reporting words such as *said*, which dominated the midterm's frequency counts); negations are **kept**; WordNet lemmatization (suffix rules as fallback). Raw text is always kept for components that need case and punctuation.
- **DataValidator**: missing values, short texts, duplicates, class balance, lowercase detection, date range.
- **Loaders**: `load_bbc` (handles column-name variants, removes the 50 duplicate articles) and `load_huffpost` (maps 15 HuffPost categories to 9 NewsBot categories and samples evenly across years so trends are not dominated by the busiest years).
- **FeatureExtractor**: TF-IDF (unigrams and bigrams, sublinear TF, 10,000 features: the best configuration found in the midterm), sentence-transformer embeddings with an LSA fallback, and text statistics.

### 2.2 Classification (`src/analysis/classifier.py`)
- **Model:** soft-voting ensemble of a sigmoid-calibrated LinearSVC (weight 2), logistic regression (C=20) and complement Naive Bayes. The configuration was selected by 5-fold cross-validation among five candidates; all were within 0.3 percentage points, so the ensemble was chosen for its calibrated probabilities rather than for raw accuracy.
- **Consistency:** the predicted label is always the argmax of the ensemble probabilities. This fixes the midterm bug where SVM `predict()` and `predict_proba()` disagreed.
- **Multi-label:** a secondary category is reported if its probability is at least 0.25 and at least half of the top probability.
- **Review flag:** predictions below 0.60 confidence are flagged for human review.
- **Explanations:** logistic-regression term contributions (TF-IDF value × class coefficient) and the most similar training articles by cosine similarity.
- **Evaluation:** accuracy, macro F1, per-class report, confusion matrix, expected calibration error (ECE), review rate, accuracy on confident predictions, and a domain-shift test on HuffPost articles.

### 2.3 Sentiment (`src/analysis/sentiment_analyzer.py`)
The midterm showed that VADER's document-level compound score saturates on long articles (63-76% of BBC articles beyond ±0.9). NewsBot 2.0 scores every sentence and reports the mean polarity, intensity (mean absolute score), share of strongly emotional sentences, and the most positive and negative sentences. Emotions come from `j-hartmann/emotion-english-distilroberta-base` (lexicon fallback). Aspect sentiment averages the sentences that mention each entity. Temporal tracking aggregates by month, quarter or year (optionally per category), and anomalies are periods whose z-score against the previous six periods exceeds 2.

### 2.4 Entities and knowledge graph (`src/analysis/ner_extractor.py`)
spaCy `en_core_web_sm` extracts entities; names are normalized (titles, possessives and punctuation removed) and pronoun-like false positives (for example "us" as a country, seen in the midterm) are filtered. **Entity linking** maps a one-word person name to the most frequent full name ending with it. Relations come from three patterns: subject-verb-object between entities, appositive roles ("X, chief executive of Y"), and sentence co-occurrence. The graph (NetworkX) stores mention counts and categories on nodes and article counts and typed relations on edges; `find_entity_connections` returns direct links or shortest paths.

### 2.5 Topic modeling (`src/analysis/topic_modeler.py`)
LDA (word counts) and NMF (TF-IDF) from scikit-learn. Quality is measured with **NPMI coherence** (document co-occurrence of each topic's top 10 words, range -1 to 1) and **topic diversity** (unique share of all topics' top words). `select_n_topics` compares candidate topic counts. Trends are the mean topic share per period; emerging and declining topics are ranked by the slope of a linear fit. Articles are clustered with KMeans on their topic distributions (silhouette score). Visualizations include static word charts and interactive plotly maps.

### 2.6 Language models (`src/language_models`)
- **Summarizer:** TextRank over TF-IDF sentence similarity with a lead bias and redundancy filter; DistilBART-CNN for abstractive summaries and headlines; MMR for multi-document summaries; ROUGE-1/2/L implemented directly; reference-free quality checks (compression, keyword coverage, redundancy, capitalized words not found in the source as a hallucination warning).
- **Semantic search:** all-MiniLM-L6-v2 sentence embeddings (LSA fallback), cosine ranking, metadata filters (category, date range), pseudo-relevance query expansion, KMeans clustering and near-duplicate detection.
- **ContentEnhancer:** entity background (article count, categories, average sentiment of coverage, first and last mention), related coverage, statistical context (length and sentiment percentiles within the category), information gaps (terms prominent in related coverage but missing from the article), and a numbers cross-reference for human fact-checking.

### 2.7 Multilingual (`src/multilingual`)
- **LanguageDetector:** langdetect probabilities, with a transparent function-word fallback for six languages; confidence is reduced for very short texts; per-sentence detection handles mixed-language text.
- **Translator:** Helsinki-NLP OPUS-MT MarianMT models, sentence-aligned chunking, beam search; quality is measured by round-trip chrF.
- **CrossLingualAnalyzer:** translate-then-analyze for any supported language, comparison of two versions of a story (shared entities, sentiment difference, same category, semantic similarity), cultural expressions (matched tolerant of inflection and word order) and regional references, and the **consistency experiment**.

### 2.8 Conversation (`src/conversation`)
- **IntentClassifier:** 10 intents; about 500 training queries generated from templates and slot values; word and character n-gram TF-IDF with logistic regression; "unknown" below 0.35 confidence.
- **QueryProcessor:** rule-based slots (category keywords, sentiment words, time expressions resolved relative to the newest article, entities from the knowledge graph and capitalized phrases, relationship questions, language, result count, comparison targets); follow-up detection merges new slots into the previous request.
- **ResponseGenerator:** template responses whose numbers come only from computed results, so the assistant cannot invent facts; every answer suggests a next question.

## 3. Key design decisions

| Decision | Reason |
|---|---|
| Two datasets (BBC + HuffPost) | BBC has full articles and clean labels but no dates; HuffPost provides 2012-2022 dates for trend analysis |
| Ensemble instead of a single SVM | Same accuracy (within cross-validation noise) but calibrated probabilities enable the review flag and multi-label output |
| Sentence-level sentiment | Document-level VADER saturates on long texts (midterm finding) |
| NMF as the default topic model | Higher NPMI coherence and diversity than LDA on our data (notebook 03) |
| Open-source models only | No API keys or costs; reproducible in free Colab |
| Fallback for every heavy component | The system and tests run anywhere; Colab uses the full models |
| Template-based responses | Factual answers grounded in computed results; no hallucinated numbers |

## 4. Evaluation methodology

| Component | Method | Notebook |
|---|---|---|
| Classification | Stratified 80/20 split + 5-fold CV; accuracy, macro F1, ECE, review trade-off; HuffPost domain-shift test | 02 |
| Topics | NPMI coherence and diversity across topic counts and methods; silhouette and cluster purity | 03 |
| Sentiment trends | Yearly category trends; anomaly months inspected against headlines | 03 |
| Summarization | ROUGE-1/2/L on 50 CNN/DailyMail test articles vs Lead-3 baseline | 04 |
| Semantic search | Precision@10 on category-describing queries; embeddings vs LSA | 04 |
| Language detection | Accuracy by text length (3-40 words) on machine-translated BBC text | 05 |
| Translation | Round-trip chrF and chrF against the original English | 05 |
| Cross-lingual consistency | Agreement of category, sentiment label and entities after EN→ES/FR/DE→EN | 05 |
| Conversation | Intent accuracy on held-out templates and 40 hand-written queries; scripted multi-turn task completion | 06 |
| Integration | End-to-end analyses, batch error handling, latency and memory, edge cases, pytest | 07 |

## 5. Installation guide

**Google Colab:** no installation needed; the first cell of each notebook clones the repository, installs `requirements.txt`, downloads the spaCy model and NLTK data, and prepares the datasets.

**Local (Python 3.10+):**
```bash
git clone https://github.com/HouseofReed/Raelon-Reed-NLP-Course.git
cd Raelon-Reed-NLP-Course/ITAI2373-NewsBot-Final
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; [nltk.download(p) for p in ('vader_lexicon','wordnet','omw-1.4','punkt','punkt_tab')]"
# put "BBC News Train.csv" and "News_Category_Dataset_v3.json" in data/raw/
python -m pytest tests -q
```

## 6. Configuration manual

All settings are in `config/settings.py` (`NewsBot2Config`). Pass keyword arguments to override them, for example `NewsBot2Config(n_topics=12, use_transformers=False)`. Some can also be set with environment variables.

| Setting | Default | Effect |
|---|---|---|
| `random_state` (`NEWSBOT_RANDOM_STATE`) | 42 | Reproducible splits, sampling and models |
| `huffpost_sample_size` (`NEWSBOT_HUFFPOST_SAMPLE`) | 8000 | HuffPost articles sampled evenly across years; larger = slower but richer trends |
| `tfidf_max_features`, `tfidf_ngram_range`, `tfidf_sublinear_tf` | 10000, (1, 2), True | Classifier features |
| `confidence_threshold` | 0.60 | Below this, predictions are flagged for review. Raise for more caution, lower for more automation (see notebook 02 trade-off table) |
| `secondary_label_threshold` | 0.25 | Minimum probability for a second (multi-label) category |
| `n_topics`, `topic_candidate_range` | 10, (6, 8, 10, 12, 15) | Topic model size and candidates for selection |
| `strong_sentiment_threshold` | 0.5 | Sentence score that counts as strongly emotional |
| `anomaly_z_threshold` | 2.0 | Sensitivity of sentiment anomaly detection |
| `summarizer_model`, `embedding_model`, `emotion_model`, `translation_model_template` | Hugging Face model names | Swap in other models |
| `use_transformers` (`NEWSBOT_USE_TRANSFORMERS`) | True | Set to 0/False to force the lightweight fallbacks (fast, no downloads) |
| `supported_languages` | en, es, fr, de, it, pt | Languages for detection and translation |
| `intent_confidence_threshold` | 0.35 | Below this, the assistant asks for clarification |

**Optimization tips:** use a GPU runtime for DistilBART, MarianMT and the emotion model; lower `huffpost_sample_size` or `kg_max_articles` in `build()` for faster startup; set `use_transformers=False` for quick experiments.

## 7. Results

All results come from the final Google Colab run (T4 GPU runtime, December 2026). Figures are in `reports/figures/`.

### 7.1 Data
BBC: 1,440 articles after cleaning, 5 balanced categories (imbalance ratio 1.46), average 385 words, fully lowercased. HuffPost: 8,008 articles sampled across January 2012 to September 2022, 9 mapped categories (imbalance ratio 28.4), average 30 words. Preprocessing reduced the vocabulary by 42% (BBC) and 52% (HuffPost).

### 7.2 Classification
| Measure | Result |
|---|---|
| Test accuracy / macro F1 (288 articles) | 97.6% / 0.976 |
| 5-fold cross-validation accuracy | 97.8% ± 1.1% |
| Midterm-style single model on the same split | 97.9% / 0.979 |
| Members: SVM / logistic regression / Naive Bayes | 97.6% / 96.5% / 97.2% |
| Expected calibration error | 0.058 |
| Threshold 0.60: auto-routed, accuracy, errors caught by review | 94.4%, 98.9%, 57% |
| Threshold 0.70: auto-routed, accuracy, errors caught by review | 92.0%, 99.6%, 86% |
| Articles with a secondary label | 5.6% |
| HuffPost domain shift (899 articles): accuracy, macro F1, flagged, accuracy when confident | 54.5%, 0.535, 74%, 84.1% |

The ensemble matches the single model's accuracy (a one-article difference) but adds calibrated confidence, which is what the review flag and multi-label output rely on. The 7 test errors are all overlapping topics (mainly Business and Politics).

### 7.3 Topics, trends and sentiment
NMF with 15 topics was selected (NPMI 0.129, diversity 0.913); LDA peaked at 6 topics (NPMI 0.060). Emerging topics: Trump, Biden, Republican party. Declining: lifestyle and wellness topics. Topic clustering: silhouette 0.318, purity 0.55. Average polarity by category ranges from -0.177 (World) to +0.074 (Health); 15 months were flagged as sentiment anomalies (|z| > 2), the strongest being December 2014 (z = +5.79) and August 2017 (z = -4.65).

### 7.4 Language models
| Summarizer (50 CNN/DailyMail articles) | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Lead-3 baseline | 0.287 | 0.128 | 0.215 |
| TextRank | 0.278 | 0.114 | 0.199 |
| DistilBART | 0.339 | 0.149 | 0.250 |

Semantic search precision@10 averaged 0.79 with MiniLM embeddings and 0.56 with LSA. Duplicate detection found 5 near-identical pairs (cosine ≥ 0.95).

### 7.5 Multilingual
Language detection accuracy (langdetect) was 55%, 78%, 93% and 100% at 3, 6, 12 and 40 words; the function-word fallback scored 52%, 75%, 96% and 100%. In the consistency experiment (20 articles per language), detection and category agreement were 100% for Spanish, French and German; round-trip chrF was 79.8, 75.0 and 83.2; sentiment label agreement was 85%; entity Jaccard was 0.544, 0.427 and 0.614.

### 7.6 Conversation
The intent classifier (498 generated training queries, 10 intents) scored 100% on held-out templates and 92.5% on 40 hand-written queries. Scripted multi-turn conversations: 9 of 9 turns understood and answered.

### 7.7 Integration and performance
The full system was built on 9,448 articles. Knowledge graph: 883 entities, 2,497 relationships (275 with typed relations). Batch processing of 204 inputs: no crash, 3 recorded errors (all intentionally invalid inputs). Edge cases handled: 9 of 9. Tests: 35 of 35 passed in Colab.

| Operation | Average time per item |
|---|---|
| Classification | 31 ms |
| Sentiment | 28 ms |
| Entities | 134 ms |
| Semantic search | 75 ms |
| Conversational query | 655 ms |
| Abstractive summary | 13.5 s |
| Full analysis | 21.1 s |

Times were measured with Python memory tracing enabled, which adds overhead, so they are upper bounds.

## 8. Limitations and ethical considerations

- **Lowercased BBC text** weakens NER and proper-noun detection. The knowledge graph therefore relies more on the correctly cased HuffPost articles.
- **Time and domain:** BBC articles are from 2004-2005 (UK English); HuffPost headlines are short and US-focused. The domain-shift test in notebook 02 quantifies the effect.
- **Category coverage:** the classifier knows only five BBC categories. The review flag catches many out-of-scope articles, but not all.
- **Sentiment is article tone, not stance:** a negative article about a person is not necessarily critical of that person. Aspect sentiment helps but is approximate.
- **Machine translation** can lose nuance, idioms and named entities; round-trip scores flag weak translations but are not a substitute for human review.
- **Bias:** the training data reflects the editorial choices of two outlets. Insights about how groups or people are covered describe this collection only, not reality.
- **Human oversight:** NewsBot is designed to assist editors and analysts. Uncertain classifications are flagged and fact cross-references are presented for human judgment, not as verdicts.
