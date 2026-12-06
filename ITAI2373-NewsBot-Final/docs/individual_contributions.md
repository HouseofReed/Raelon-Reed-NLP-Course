# Individual Contributions and AI Assistance

**Author:** Raelon Reed · ITAI 2373 Final Project (individual project; no team members)

## My contributions

As the only member of this project, I was responsible for every part of NewsBot 2.0:

- **Scope and design:** chose the four-module architecture, the two-dataset approach (BBC for classification and NER, HuffPost for trends), the PowerPoint presentation format, and which midterm findings to address (SVM confidence mismatch, VADER saturation on long articles, lowercase text weakening NER, split entity names).
- **Data:** obtained both Kaggle datasets, ran the data quality checks, and confirmed the duplicate removal (50 BBC duplicates) and the year-balanced HuffPost sample.
- **Implementation and integration:** the `src/` package (data processing, classification, sentiment, NER and knowledge graph, topic modeling, summarization, semantic search, multilingual processing, conversational interface) and the `NewsBot2System` orchestrator.
- **Experiments:** ran all seven notebooks end to end in Google Colab, including model selection by cross-validation, topic-count selection by coherence, the summarization ROUGE evaluation, the cross-lingual consistency experiment and the conversation tests.
- **Testing:** the pytest suite (35 tests) covering preprocessing, classification, sentiment, NER, topic modeling, summarization, search, language detection and end-to-end conversations.
- **Documentation and reporting:** README, technical documentation, user guide, API reference, deployment guide, executive summary, technical report, presentation and reflective journal.

## AI assistance (disclosure required by the project rules)

I used **Claude (Anthropic)** as an AI coding and writing assistant throughout this project, as permitted by the course policy that allows AI assistance when it is documented. Specifically:

- **Code:** Claude generated much of the initial code for the `src/` modules, notebooks and tests from my requirements and the course templates, and helped debug issues found while testing (for example a co-occurrence overflow in the coherence calculation, a pandas compatibility issue, and parsing of follow-up questions such as "what about 2018?").
- **Documentation:** Claude drafted the documentation, reports and slides based on the actual results produced by my notebook runs.
- **My role:** I set the project scope and made the design choices listed above, provided the datasets, ran every notebook in Colab to produce the results, reviewed the outputs, and requested corrections where results or wording did not match the work.

All reported numbers come from running the code on the real datasets; no results were written by hand or estimated.

## External resources

| Resource | Use |
|---|---|
| scikit-learn, NLTK (VADER, WordNet), spaCy (`en_core_web_sm`), NetworkX, pandas, matplotlib, seaborn, plotly | Core NLP, machine learning and visualization |
| Hugging Face Transformers: `sshleifer/distilbart-cnn-12-6`, `j-hartmann/emotion-english-distilroberta-base`, `Helsinki-NLP/opus-mt-*` | Abstractive summarization, emotion detection, translation |
| Sentence-Transformers: `all-MiniLM-L6-v2` | Semantic embeddings |
| langdetect | Language identification |
| BBC News Classification (Kaggle), News Category Dataset by Rishabh Misra (Kaggle), CNN/DailyMail (Hugging Face) | Data |
| ITAI 2373 midterm and final project templates | Project structure and requirements |
