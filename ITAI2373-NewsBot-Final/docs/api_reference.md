# NewsBot 2.0 API Reference

This reference is generated from the docstrings in the source code, so it always matches the implementation. All components live under `src/`; configuration lives in `config/settings.py`.

**Main entry point:** `src.newsbot_system.NewsBot2System`. Most users only need `build()`, `comprehensive_analysis()`, `query_interface()` and `generate_insights_report()`. See `docs/user_guide.md` for examples.

## Contents

- [`config.settings`](#configsettings)
- [`src.newsbot_system`](#srcnewsbot_system)
- [`src.data_processing.text_preprocessor`](#srcdata_processingtext_preprocessor)
- [`src.data_processing.feature_extractor`](#srcdata_processingfeature_extractor)
- [`src.data_processing.data_validator`](#srcdata_processingdata_validator)
- [`src.analysis.classifier`](#srcanalysisclassifier)
- [`src.analysis.sentiment_analyzer`](#srcanalysissentiment_analyzer)
- [`src.analysis.ner_extractor`](#srcanalysisner_extractor)
- [`src.analysis.topic_modeler`](#srcanalysistopic_modeler)
- [`src.language_models.summarizer`](#srclanguage_modelssummarizer)
- [`src.language_models.embeddings`](#srclanguage_modelsembeddings)
- [`src.language_models.generator`](#srclanguage_modelsgenerator)
- [`src.multilingual.language_detector`](#srcmultilinguallanguage_detector)
- [`src.multilingual.translator`](#srcmultilingualtranslator)
- [`src.multilingual.cross_lingual_analyzer`](#srcmultilingualcross_lingual_analyzer)
- [`src.conversation.intent_classifier`](#srcconversationintent_classifier)
- [`src.conversation.query_processor`](#srcconversationquery_processor)
- [`src.conversation.response_generator`](#srcconversationresponse_generator)
- [`src.utils.evaluation`](#srcutilsevaluation)
- [`src.utils.visualization`](#srcutilsvisualization)
- [`src.utils.export`](#srcutilsexport)
- [`src.utils.colab_setup`](#srcutilscolab_setup)
- [`src.utils.optional`](#srcutilsoptional)

## config.settings

Configuration management for NewsBot 2.0.

### class `NewsBot2Config`

Central configuration object for every NewsBot 2.0 component.

```python
NewsBot2Config(project_root: Path = PosixPath(/home/claude/raelon-reed-nlp-course/ITAI2373-NewsBot-Final), raw_data_dir: Path = PosixPath(/home/claude/raelon-reed-nlp-course/ITAI2373-NewsBot-Final/data/raw), processed_data_dir: Path = PosixPath(/home/claude/raelon-reed-nlp-course/ITAI2373-NewsBot-Final/data/processed), models_dir: Path = PosixPath(/home/claude/raelon-reed-nlp-course/ITAI2373-NewsBot-Final/data/models), results_dir: Path = PosixPath(/home/claude/raelon-reed-nlp-course/ITAI2373-NewsBot-Final/data/results), bbc_file: str = BBC News Train.csv, huffpost_file: str = News_Category_Dataset_v3.json, random_state: int = <factory>, max_articles: int = <factory>, huffpost_sample_size: int = <factory>, tfidf_max_features: int = 10000, tfidf_ngram_range: tuple = (1, 2), tfidf_sublinear_tf: bool = True, confidence_threshold: float = 0.6, secondary_label_threshold: float = 0.25, n_topics: int = 10, topic_candidate_range: tuple = (6, 8, 10, 12, 15), topic_top_words: int = 10, strong_sentiment_threshold: float = 0.5, anomaly_z_threshold: float = 2.0, summarizer_model: str = sshleifer/distilbart-cnn-12-6, embedding_model: str = sentence-transformers/all-MiniLM-L6-v2, emotion_model: str = j-hartmann/emotion-english-distilroberta-base, translation_model_template: str = Helsinki-NLP/opus-mt-{src}-{tgt}, use_transformers: bool = <factory>, supported_languages: tuple = (en, es, fr, de, it, pt), intent_confidence_threshold: float = 0.35, default_top_k: int = 5) -> None
```

| Method | Description |
|---|---|
| `ensure_dirs(self) -> None` | Create the data directories if they do not exist yet. |
| `as_dict(self) -> dict` | Return the configuration as a plain dictionary (useful for logging). |

## src.newsbot_system

NewsBot 2.0 integrated system (orchestrator).

### class `NewsBot2System`

Complete NewsBot 2.0 system with all components integrated.

```python
NewsBot2System(config: Optional[NewsBot2Config] = None)
```

| Method | Description |
|---|---|
| `build(self, labeled_df: pd.DataFrame, collection_df: Optional[pd.DataFrame] = None, kg_max_articles: int = 3000, select_topics: bool = False) -> dict` | Fit every component. |
| `backends(self) -> dict` | Which implementation each component is using (full models or fallbacks). |
| `comprehensive_analysis(self, article_text: str, title: str = , translate: bool = True) -> dict` | Full analysis of one article; non-English text is translated first. |
| `batch_analysis(self, articles: List[str], light: bool = True) -> pd.DataFrame` | Analyze many articles; failures are recorded per article instead of stopping the batch. |
| `query_interface(self, user_query: str, article_text: Optional[str] = None) -> dict` | Answer a natural-language question through the conversational interface. |
| `search_articles(self, query: str, filters: Optional[dict] = None, k: int = 5) -> dict` | Top ``k`` articles for a query, with metadata and relevance scores. |
| `summarize_articles(self, query: str, filters: Optional[dict] = None, k: int = 15) -> dict` | Multi-document summary of the articles that match a query. |
| `sentiment_summary(self, query: str, filters: Optional[dict] = None, k: int = 200) -> dict` | Average sentiment, label distribution and main emotion of matching articles. |
| `trend_summary(self, query: str, filters: Optional[dict] = None, freq: str = YS, k: int = 2000) -> dict` | Article counts and sentiment per period, peaks, anomalies and emerging topics. |
| `compare_coverage(self, targets: List[str], filters: Optional[dict] = None) -> dict` | Compare coverage volume, tone and category of two subjects or categories. |
| `entity_info(self, entity: str, other: Optional[str] = None) -> dict` | Background on one entity, or how two entities are connected. |
| `topics_overview(self, filters: Optional[dict] = None) -> dict` | Topic shares within the filtered collection. |
| `translate(self, text: str, target_language: str = en) -> dict` | Translate text into ``target_language`` (source language is detected). |
| `classify_text(self, text: str) -> dict` | Category, confidence and explanation for a piece of text. |
| `generate_insights_report(self, report_type: str = comprehensive) -> dict` | Collection-level insights. report_type: summary, comprehensive, trends. |

## src.data_processing.text_preprocessor

Text preprocessing for NewsBot 2.0 (enhanced from the midterm pipeline).

### class `TextPreprocessor`

Clean, tokenize and normalize news text.

```python
TextPreprocessor(stop_words: Iterable[str] | None = None, use_lemmatizer: bool = True, min_token_length: int = 2)
```

| Method | Description |
|---|---|
| `normalize_unicode(text: str) -> str` | Normalize unicode (curly quotes, accents in English text, odd spaces). |
| `clean_text(self, text: str) -> str` | Remove HTML, URLs, emails and handles; lowercase; keep letters only. |
| `light_clean(self, text: str) -> str` | Minimal cleaning that keeps case and punctuation (for NER, POS, sentiment). |
| `tokenize(text: str) -> List[str]` | Split text into word and number tokens. |
| `split_sentences(text: str) -> List[str]` | Split text into sentences using punctuation boundaries. |
| `lemmatize(self, token: str) -> str` | Lemmatize one lowercase token (WordNet if available, else suffix rules). |
| `preprocess(self, text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> str` | Full pipeline: clean -> tokenize -> stop words -> lemmatize -> join. |
| `preprocess_batch(self, texts: Iterable[str], **kwargs) -> List[str]` | Apply ``preprocess`` to many texts. |
| `stats(self, raw_texts: List[str], processed_texts: List[str]) -> dict` | Before/after statistics (average length and vocabulary size). |

## src.data_processing.feature_extractor

Feature extraction: TF-IDF, dense semantic embeddings and handcrafted features.

### class `FeatureExtractor`

Create TF-IDF, embedding and statistical features for news articles.

```python
FeatureExtractor(max_features: int = 10000, ngram_range=(1, 2), sublinear_tf: bool = True, min_df: int = 2, max_df: float = 0.8, embedding_model: Optional[str] = None, lsa_components: int = 200, random_state: int = 42)
```

| Method | Description |
|---|---|
| `fit_tfidf(self, texts: List[str])` | Fit the TF-IDF vectorizer and return the document-term matrix. |
| `transform_tfidf(self, texts: List[str])` | TF-IDF vectors for new texts with the fitted vocabulary. |
| `top_terms_per_class(self, X, labels, n: int = 10) -> dict` | Mean TF-IDF score of each term within each class, top ``n`` terms. |
| `fit_embeddings(self, texts: List[str]) -> np.ndarray` | Dense, L2-normalized document embeddings. |
| `embed(self, texts: List[str]) -> np.ndarray` | Embed new texts with the backend chosen by ``fit_embeddings``. |
| `text_statistics(text: str) -> dict` | Simple readability-style statistics for one article. |

## src.data_processing.data_validator

Data loading and data quality checks for NewsBot 2.0.

### class `DataValidator`

Data quality checks run before any model is trained.

```python
DataValidator(min_words: int = 8, max_imbalance_ratio: float = 3.0)
```

| Method | Description |
|---|---|
| `validate(self, df: pd.DataFrame, text_col: str = text, label_col: str = category) -> dict` | Return a dictionary report of data quality issues. |

### function `find_dataset`

Look for a dataset file in the usual places (data/raw, cwd, Colab content).

```python
find_dataset(filename: str, search_dirs=None) -> Optional[Path]
```

### function `load_bbc`

Load the BBC News dataset into a standard NewsBot data frame.

```python
load_bbc(path: str | Path, min_words: int = 50, drop_duplicates: bool = True) -> pd.DataFrame
```

### function `load_huffpost`

Load the HuffPost News Category dataset (JSON lines) with dates.

```python
load_huffpost(path: str | Path, sample_size: Optional[int] = 8000, random_state: int = 42, category_map: dict | None = None) -> pd.DataFrame
```

## src.analysis.classifier

Enhanced news classification (Modules 3, 4 and 7).

### class `NewsClassifier`

Ensemble news classifier with confidence scoring and explanations.

```python
NewsClassifier(max_features: int = 10000, ngram_range=(1, 2), confidence_threshold: float = 0.6, secondary_threshold: float = 0.25, random_state: int = 42, preprocessor: Optional[TextPreprocessor] = None)
```

| Method | Description |
|---|---|
| `train(self, texts, labels) -> "NewsClassifier"` | Fit the TF-IDF + ensemble pipeline. |
| `cross_validate(self, texts, labels, folds: int = 5) -> Dict[str, float]` | Stratified k-fold accuracy of the full pipeline (vectorizer refit per fold). |
| `predict_proba(self, texts) -> np.ndarray` | Class probabilities for each text (columns follow ``classes_``). |
| `predict(self, texts) -> np.ndarray` | Predicted labels, always consistent with ``predict_proba``. |
| `predict_with_confidence(self, article_text: str) -> dict` | Primary category, confidence, alternatives, multi-label set and review flag. |
| `explain_prediction(self, article_text: str, top_n: int = 8, similar_k: int = 3) -> dict` | Explain a prediction with contributing terms and similar training articles. |
| `evaluate(self, texts, labels) -> dict` | Accuracy, macro F1, per-class report, confusion matrix and calibration. |
| `save(self, path) -> None` | Save the trained classifier with joblib. |
| `load(path) -> "NewsClassifier"` | Load a classifier saved with ``save``. |

### function `expected_calibration_error`

Expected Calibration Error: gap between confidence and accuracy (lower is better).

```python
expected_calibration_error(probabilities: np.ndarray, y_true, classes, n_bins: int = 10) -> float
```

## src.analysis.sentiment_analyzer

Advanced sentiment analysis with temporal tracking (Modules 6/7).

### class `SentimentAnalyzer`

Sentence-level sentiment, emotions, aspects and trends.

```python
SentimentAnalyzer(strong_threshold: float = 0.5, use_transformers: bool = True, emotion_model: str = j-hartmann/emotion-english-distilroberta-base)
```

| Method | Description |
|---|---|
| `score_sentence(self, sentence: str) -> float` | Compound polarity of one sentence in [-1, 1]. |
| `analyze_sentiment(self, article_text: str, top_k: int = 3, include_emotions: bool = True) -> dict` | Article-level sentiment built from sentence scores. |
| `detect_emotions(self, text: str) -> Dict[str, float]` | Distribution over basic emotions (sums to 1 when any emotion is found). |
| `aspect_sentiment(self, article_text: str, aspects: Iterable[str]) -> Dict[str, dict]` | Sentiment toward each aspect/entity: mean score of sentences that mention it. |
| `analyze_corpus(self, texts: List[str]) -> pd.DataFrame` | Sentence-level sentiment summary for many texts. |
| `track_sentiment_over_time(df: pd.DataFrame, date_col: str = date, value_col: str = polarity, freq: str = QS, group_col: Optional[str] = None) -> pd.DataFrame` | Average sentiment per period (optionally per category). |
| `detect_sentiment_anomalies(timeline: pd.DataFrame, value_col: str = avg_sentiment, z_threshold: float = 2.0, window: int = 6) -> pd.DataFrame` | Flag periods whose sentiment deviates strongly from the recent trend. |

## src.analysis.ner_extractor

Named entity recognition, relationship extraction and knowledge graph (Modules 5/8).

### class `EntityRelationshipMapper`

Entity extraction, entity linking, relationship extraction and knowledge graphs.

```python
EntityRelationshipMapper(spacy_model: str = en_core_web_sm)
```

| Method | Description |
|---|---|
| `learn_truecase(self, cased_texts: Iterable[str], min_count: int = 2) -> int` | Learn capitalization of multi-word names from correctly cased text. |
| `truecase(self, text: str) -> str` | Restore capitalization for known names and sentence starts in lowercased text. |
| `extract_entities(self, article_text: str, types: Iterable[str] = (PERSON, ORG, GPE, LOC, NORP, EVENT, PRODUCT, DATE, MONEY), doc=None) -> List[dict]` | Return entities with label, normalized name and character offsets. |
| `extract_relationships(self, article_text: str, doc=None) -> List[dict]` | Typed relations from dependency patterns plus sentence co-occurrence. |
| `build_alias_map(self, entity_lists: List[List[dict]]) -> Dict[str, str]` | Link short PERSON names to the most frequent full name ending with them. |
| `build_knowledge_graph(self, articles: List[str], categories: Optional[List[str]] = None, min_edge_weight: int = 2) -> nx.Graph` | Build an entity graph from many articles. |
| `find_entity_connections(self, entity1: str, entity2: str, max_paths: int = 3) -> dict` | Explain how two entities are connected in the knowledge graph. |
| `top_entities(self, n: int = 15, entity_type: Optional[str] = None) -> List[tuple]` | Most connected entities by weighted degree. |

### function `normalize_entity`

Lowercase, strip titles, possessives and punctuation.

```python
normalize_entity(text: str) -> str
```

## src.analysis.topic_modeler

Topic modeling and content discovery (Module 9).

### class `TopicModeler`

LDA/NMF topic modeling with coherence evaluation and trend analysis.

```python
TopicModeler(n_topics: int = 10, method: str = lda, max_features: int = 5000, min_df: int = 3, max_df: float = 0.5, random_state: int = 42, preprocessor: Optional[TextPreprocessor] = None)
```

| Method | Description |
|---|---|
| `fit_transform(self, documents: Sequence[str]) -> np.ndarray` | Train the topic model; return the document-topic matrix (rows sum to 1). |
| `transform(self, documents: Sequence[str]) -> np.ndarray` | Topic distributions for new documents. |
| `get_topic_words(self, topic_id: int, n_words: int = 10) -> List[str]` | Top ``n_words`` words of one topic, most important first. |
| `get_topics(self, n_words: int = 10) -> Dict[int, List[str]]` | Top words for every topic, keyed by topic id. |
| `topic_labels(self, n_words: int = 3) -> Dict[int, str]` | Short human-readable labels from each topic's top words. |
| `get_article_topics(self, article_text: str, top_n: int = 3) -> List[dict]` | Main topics of a single article with their weights. |
| `coherence_npmi(self, n_words: int = 10) -> Dict[str, float]` | Mean NPMI coherence per topic using document co-occurrence (range -1 to 1). |
| `topic_diversity(self, n_words: int = 10) -> float` | Share of unique words among all topics' top words (1.0 = no overlap). |
| `select_n_topics(self, documents: Sequence[str], candidates=(6, 8, 10, 12, 15)) -> pd.DataFrame` | Fit several topic counts and compare coherence and diversity. |
| `topic_alignment(self, categories: Sequence[str]) -> pd.DataFrame` | Average topic weight per labeled category (how topics map to categories). |
| `topic_trends(self, dates: Sequence, freq: str = YS) -> pd.DataFrame` | Average share of each topic per period (rows: periods, columns: topics). |
| `emerging_topics(trends: pd.DataFrame, top_n: int = 3) -> dict` | Rank topics by the slope of their share over time. |
| `cluster_articles(self, n_clusters: Optional[int] = None) -> dict` | Group articles by topic distribution with KMeans. |
| `visualize_topics(self, n_words: int = 8, path: Optional[str] = None)` | Bar chart grid of the top words for every topic. |

## src.language_models.summarizer

Intelligent summarization (Modules 10/11).

### class `IntelligentSummarizer`

Extractive and abstractive summaries with quality assessment.

```python
IntelligentSummarizer(use_transformers: bool = True, model_name: str = sshleifer/distilbart-cnn-12-6, lead_bias: float = 0.15)
```

| Method | Description |
|---|---|
| `extractive_summary(self, text: str, n_sentences: int = 3, redundancy_threshold: float = 0.6) -> str` | Top-ranked, non-redundant sentences in their original order. |
| `summarize_article(self, article_text: str, summary_type: str = balanced, method: str = auto) -> dict` | Summarize one article. ``method`` is 'auto', 'extractive' or 'abstractive'. |
| `summarize_multiple_articles(self, articles: Sequence[str], focus_topic: Optional[str] = None, n_sentences: int = 5, diversity: float = 0.7) -> str` | Multi-document summary using Maximal Marginal Relevance. |
| `generate_headlines(self, article_text: str) -> dict` | Informative headline (abstractive if possible) and a keyword-style headline. |
| `assess_summary_quality(self, original_text: str, summary: str, reference: Optional[str] = None) -> dict` | Reference-free quality checks (plus ROUGE when a reference is given). |

### function `rouge_scores`

ROUGE-1, ROUGE-2 and ROUGE-L F1 (implemented directly, no extra packages).

```python
rouge_scores(reference: str, candidate: str) -> dict
```

## src.language_models.embeddings

Semantic embeddings and semantic search (Module 10).

### class `SemanticSearchEngine`

Embedding-based search over an article collection.

```python
SemanticSearchEngine(embedding_model: Optional[str] = sentence-transformers/all-MiniLM-L6-v2, random_state: int = 42)
```

| Method | Description |
|---|---|
| `backend(self) -> str` *(property)* | Name of the embedding method in use. |
| `encode_documents(self, documents: Sequence[str], metadata: Optional[pd.DataFrame] = None) -> np.ndarray` | Embed the collection (and keep optional metadata such as title/category/date). |
| `semantic_search(self, query_text: str, top_k: int = 5, filters: Optional[dict] = None) -> List[dict]` | Rank documents by cosine similarity to a natural-language query. |
| `find_similar_articles(self, query_article, top_k: int = 5) -> List[dict]` | Similar articles to an index in the collection or to a new article text. |
| `expand_query(self, query_text: str, n_terms: int = 5, top_docs: int = 10) -> List[str]` | Pseudo-relevance feedback: add the most distinctive terms of the top results. |
| `cluster_similar_content(self, n_clusters: int = 8) -> dict` | KMeans clusters of the embedding space with representative articles. |
| `find_near_duplicates(self, threshold: float = 0.95, max_pairs: int = 50) -> List[tuple]` | Pairs of documents whose embeddings are almost identical. |

## src.language_models.generator

Content enhancement and insight generation (Modules 10-12).

### class `ContentEnhancer`

Add contextual information and generate insights from a collection.

```python
ContentEnhancer(search_engine=None, entity_mapper=None, sentiment_analyzer=None, corpus: Optional[pd.DataFrame] = None)
```

| Method | Description |
|---|---|
| `index_entities(self, entity_lists: List[List[dict]]) -> None` | Map each canonical entity to the corpus rows that mention it. |
| `entity_background(self, name: str) -> Optional[dict]` | Coverage statistics for one entity across the collection. |
| `enhance_article(self, article_text: str, entities: Optional[List[dict]] = None, category: Optional[str] = None, polarity: Optional[float] = None, top_k: int = 3) -> dict` | Context for one article: entity background, related coverage, statistics and gaps. |
| `detect_information_gaps(self, article_text: str, related_texts: List[str], top_n: int = 6) -> List[str]` | Terms that are prominent in related coverage but absent from this article. |
| `cross_reference_facts(self, article_text: str, entity: str, max_items: int = 5) -> dict` | Compare numbers reported near an entity with other articles mentioning it. |
| `generate_insights(df: pd.DataFrame, topic_trends: Optional[pd.DataFrame] = None, emerging: Optional[dict] = None, top_entities: Optional[List[tuple]] = None) -> List[str]` | Plain-language findings from a collection with category/polarity/date columns. |

## src.multilingual.language_detector

Language detection with confidence scores (Module 11).

### class `LanguageDetector`

Detect the language of a text, a sentence, or each sentence of a text.

```python
LanguageDetector(supported=(en, es, fr, de, it, pt), min_confidence: float = 0.5)
```

| Method | Description |
|---|---|
| `detect_language(self, text: str) -> dict` | Most likely language with confidence and alternatives. |
| `detect_by_sentence(self, text: str) -> List[dict]` | Per-sentence detection for mixed-language or code-switched text. |
| `language_mix(self, text: str) -> Dict[str, float]` | Share of sentences in each language. |

## src.multilingual.translator

Translation with quality assessment (Module 11).

### class `Translator`

MarianMT translation between English and other languages.

```python
Translator(model_template: str = Helsinki-NLP/opus-mt-{src}-{tgt}, use_transformers: bool = True, max_chars_per_chunk: int = 400)
```

| Method | Description |
|---|---|
| `translate_text(self, text: str, source_language: str, target_language: str = en) -> dict` | Translate text; returns the translation and the model used. |
| `assess_quality(self, original: str, source_language: str, translation: Optional[str] = None, pivot_language: str = en) -> dict` | Round-trip quality: translate to the pivot and back, compare with the original. |

### function `chrf_score`

chrF: character n-gram F-score (0-100). Robust for morphologically rich languages.

```python
chrf_score(reference: str, hypothesis: str, n: int = 6, beta: float = 2.0) -> float
```

### function `word_overlap_bleu1`

Clipped unigram precision with brevity penalty (a simple BLEU-1), 0-100.

```python
word_overlap_bleu1(reference: str, hypothesis: str) -> float
```

## src.multilingual.cross_lingual_analyzer

Cross-lingual analysis and cultural context (Module 11).

### class `CrossLingualAnalyzer`

Compare analyses of the same story across languages.

```python
CrossLingualAnalyzer(translator: Optional[Translator] = None, detector: Optional[LanguageDetector] = None, classifier=None, sentiment_analyzer=None, entity_mapper=None, search_engine=None)
```

| Method | Description |
|---|---|
| `process_foreign_text(self, text: str) -> dict` | Detect the language, translate to English when needed, and analyze. |
| `extract_cultural_context(self, text: str, source_language: str) -> dict` | Culture-specific expressions and regional references found in a text. |
| `analyze_cross_lingual(self, articles_by_language: Dict[str, List[str]]) -> pd.DataFrame` | Analyze articles grouped by language and summarize differences per language. |
| `compare_versions(self, text_a: str, text_b: str) -> dict` | Compare two versions of a story (any languages) after translation to English. |
| `consistency_experiment(self, english_texts: List[str], target_language: str = es) -> pd.DataFrame` | Translate English articles to ``target_language`` and back through the full pipeline. |
| `summarize_experiment(df: pd.DataFrame) -> dict` | Aggregate the consistency experiment into headline numbers. |

## src.conversation.intent_classifier

Intent classification for user queries (Modules 7 and 12).

### class `IntentClassifier`

Classify a user query into one of the NewsBot intents.

```python
IntentClassifier(confidence_threshold: float = 0.35, random_state: int = 42)
```

| Method | Description |
|---|---|
| `train(self, queries: List[str] \| None = None, labels: List[str] \| None = None, evaluate: bool = True) -> "IntentClassifier"` | Train the intent model (on generated queries by default) and store a held-out evaluation. |
| `classify_intent(self, user_query: str) -> dict` | Most likely intent with confidence; 'unknown' below the confidence threshold. |
| `evaluate_on(self, queries: List[str], labels: List[str]) -> dict` | Accuracy on a separate, hand-written query set. |

### function `generate_training_queries`

Expand templates with random slot values into a labeled query set.

```python
generate_training_queries(n_per_template: int = 6, seed: int = 42) -> Tuple[List[str], List[str]]
```

## src.conversation.query_processor

Natural language query processing with conversation context (Module 12).

### class `ConversationState`

What the assistant remembers between turns.

```python
ConversationState(history: List[dict] = <factory>, last_intent: Optional[str] = None, last_slots: Dict = <factory>, last_results: Optional[object] = None) -> None
```

| Method | Description |
|---|---|
| `update(self, query: str, intent: str, slots: dict, results) -> None` | Record one completed turn of the conversation. |

### class `QueryProcessor`

Turn user messages into NewsBot actions and natural-language replies.

```python
QueryProcessor(newsbot_system=None, intent_classifier: Optional[IntentClassifier] = None, known_entities: Optional[List[str]] = None, reference_date=None, categories=None)
```

| Method | Description |
|---|---|
| `extract_query_entities(self, user_query: str) -> dict` | Extract parameters from a query. |
| `is_follow_up(self, user_query: str, intent_info: dict) -> bool` | True when a message refers back to the previous request. |
| `process_query(self, user_query: str, article_text: Optional[str] = None) -> dict` | Understand a query, execute it and return the answer plus the reasoning. |
| `handle_follow_up(self, follow_up_query: str) -> dict` | Explicit follow-up handling (same as process_query, kept for the template API). |
| `reset(self) -> None` | Forget the conversation history (start a new conversation). |
| `execute(self, intent: str, slots: dict, query: str)` | Call the NewsBot capability that matches the intent. |

## src.conversation.response_generator

Natural-language response generation (Module 12).

### class `ResponseGenerator`

Format NewsBot results as conversational answers.

```python
ResponseGenerator()
```

| Method | Description |
|---|---|
| `generate_response(self, results, intent: str, slots: dict) -> str` | Answer text for the given intent, or a helpful error message. |

## src.utils.evaluation

Evaluation utilities shared by notebooks, tests and the evaluator.

### class `NewsBot2Evaluator`

Collect evaluation results for every component into one report.

```python
NewsBot2Evaluator()
```

| Method | Description |
|---|---|
| `add(self, component: str, metrics: dict) -> None` | Store the metrics of one component. |
| `generate_evaluation_report(self) -> pd.DataFrame` | Numeric metrics of all components as a tidy table. |
| `save(self, path: str) -> None` | Write all stored results to a JSON file. |

### function `classification_table`

Turn an sklearn classification_report dict into a tidy table.

```python
classification_table(report: dict) -> pd.DataFrame
```

### function `evaluate_summaries`

Average ROUGE scores over many summaries.

```python
evaluate_summaries(references: List[str], candidates: List[str]) -> dict
```

### function `evaluate_translations`

Average chrF of translations against references.

```python
evaluate_translations(references: List[str], hypotheses: List[str]) -> dict
```

### function `measure_performance`

Run ``func`` over ``inputs``; report throughput and peak memory.

```python
measure_performance(func: Callable, inputs: List, label: str = ) -> dict
```

### function `timer`

Context manager that stores elapsed seconds in ``results[key]``.

```python
timer(results: Dict, key: str)
```

## src.utils.visualization

Plotting helpers used by the notebooks (matplotlib/seaborn, plus optional plotly).

### function `interactive_topic_map`

Interactive plotly map of topics: position from PCA of topic-word weights, bubble size from topic prevalence. Returns None if plotly is unavailable.

```python
interactive_topic_map(topic_model, title: str = Intertopic map (hover for top words))
```

### function `interactive_topic_trends`

Interactive plotly line chart of topic shares over time.

```python
interactive_topic_trends(trends: pd.DataFrame, title: str = Topic share by year (click legend to filter))
```

### function `plot_architecture`

Diagram of the NewsBot 2.0 architecture (used in the documentation).

```python
plot_architecture(path=None)
```

### function `plot_bar`

Simple bar chart of a pandas Series.

```python
plot_bar(series: pd.Series, title: str, xlabel: str = , ylabel: str = , color=#2E5A88, path=None, horizontal: bool = False)
```

### function `plot_confusion_matrix`

Heatmap of a confusion matrix.

```python
plot_confusion_matrix(matrix, labels: List[str], title: str = Confusion matrix, path=None)
```

### function `plot_knowledge_graph`

Network plot of the most connected entities, colored by entity type.

```python
plot_knowledge_graph(graph: nx.Graph, top_n: int = 35, title: str = Entity knowledge graph, path=None)
```

### function `plot_reliability`

Reliability diagram: predicted confidence vs observed accuracy.

```python
plot_reliability(probabilities, y_true, classes, n_bins: int = 10, path=None)
```

### function `plot_sentiment_timeline`

Sentiment over time, optionally per group, with anomalies highlighted.

```python
plot_sentiment_timeline(timeline: pd.DataFrame, date_col: str = date, value_col: str = avg_sentiment, group_col: Optional[str] = None, anomalies: Optional[pd.DataFrame] = None, title: str = Sentiment over time, path=None)
```

### function `plot_topic_trends`

Line chart of the most prevalent topics' shares over time.

```python
plot_topic_trends(trends: pd.DataFrame, top_n: int = 6, title: str = Topic share over time, path=None)
```

## src.utils.export

Report export: analysis results to JSON, Markdown and standalone HTML.

### function `analysis_to_markdown`

Readable Markdown report for one ``comprehensive_analysis`` result.

```python
analysis_to_markdown(analysis: dict, title: str = NewsBot 2.0 article analysis) -> str
```

### function `export_json`

Write a dictionary to a JSON file (creating folders as needed).

```python
export_json(data: dict, path: str | Path) -> Path
```

### function `export_report`

Save one article analysis as a Markdown or HTML report.

```python
export_report(analysis: dict, path: str | Path, fmt: str = md) -> Path
```

### function `insights_to_markdown`

Markdown report from a list of insights and optional extra sections.

```python
insights_to_markdown(insights: List[str], title: str = NewsBot 2.0 insights report, extra_sections: Optional[dict] = None) -> str
```

### function `markdown_to_html`

Minimal Markdown to HTML conversion for headings, bold text and bullets.

```python
markdown_to_html(markdown_text: str, title: str = NewsBot 2.0 report) -> str
```

## src.utils.colab_setup

Google Colab helpers: persistent data storage and dataset download.

### function `ensure_datasets`

Make sure the datasets are in ``raw_dir``; return their paths.

```python
ensure_datasets(raw_dir: str | Path = data/raw, need_huffpost: bool = True) -> dict
```

### function `in_colab`

True when running inside Google Colab.

```python
in_colab() -> bool
```

### function `mount_drive`

Mount Google Drive and return the NewsBot2 folder (None outside Colab).

```python
mount_drive() -> Path | None
```

### function `results_dir`

Folder for figures and JSON results (Drive when available, so they survive the session).

```python
results_dir(local: str | Path = data/results) -> Path
```

## src.utils.optional

Helpers for optional dependencies.

### function `has_module`

Return True when ``module_name`` can be imported.

```python
has_module(module_name: str) -> bool
```

### function `load_hf_pipeline`

Create a Hugging Face transformers pipeline, or return None on failure.

```python
load_hf_pipeline(task: str, model: str)
```

### function `load_spacy`

Load a spaCy pipeline, or return None if spaCy or the model is missing.

```python
load_spacy(model_name: str = en_core_web_sm)
```

### function `load_summarizer`

Load an abstractive summarizer (pipeline on transformers v4, direct model on v5).

```python
load_summarizer(model: str)
```

### function `load_vader`

Return NLTK's VADER analyzer, or None when NLTK or the lexicon is missing.

```python
load_vader()
```

### function `optional_import`

Import a module if it is installed, otherwise return ``None``.

```python
optional_import(module_name: str)
```
