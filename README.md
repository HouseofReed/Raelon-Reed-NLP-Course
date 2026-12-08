# Natural Language Processing Course Portfolio

## Raelon Reed

**Course:** ITAI 2373 - Natural Language Processing

Welcome to my Natural Language Processing (NLP) course portfolio. This repository documents my learning journey throughout the course and showcases the labs and projects I completed while building skills in how computers process and understand human language.

---

## About Me

I am currently pursuing an Associate of Applied Science in Artificial Intelligence. This course builds on my machine learning coursework ([ITAI 1371 portfolio](https://github.com/HouseofReed/Raelon-Reed-ML-Course)) by focusing on how computers process, represent and interpret human language. My goal is to apply these skills to real-world problems such as understanding customer feedback, organizing large collections of documents and extracting useful information from text.

---

## Skills Developed

Throughout this course I learned how to:

- Preprocess text: cleaning, tokenization, stop word removal and lemmatization
- Represent text with Bag of Words and TF-IDF, including n-grams
- Apply part-of-speech tagging and analyze grammatical patterns
- Use dependency parsing to extract subject-verb-object relationships
- Perform rule-based sentiment analysis (VADER, TextBlob) and machine learning sentiment classification
- Analyze speech emotion using audio features (pitch, energy, spectral features)
- Combine text and audio features in multimodal analysis (early fusion)
- Build multi-class text classifiers and evaluate them (accuracy, precision, recall, F1-score, confusion matrices, cross-validation)
- Perform named entity recognition and entity relationship analysis
- Discover topics with LDA and NMF and track how topics change over time
- Summarize text with extractive (TextRank) and abstractive (DistilBART) methods and evaluate summaries with ROUGE
- Build semantic search with sentence embeddings
- Detect languages and translate text with machine translation models (MarianMT)
- Build a conversational interface with intent classification, slot extraction and conversation memory
- Evaluate bias, fairness and ethical risks in NLP systems

---

## Technologies Used

- Python
- Jupyter Notebook and Google Colab
- pandas and NumPy
- scikit-learn
- NLTK
- spaCy
- VADER and TextBlob
- librosa (audio processing)
- Hugging Face Transformers and Sentence-Transformers
- PyTorch
- langdetect
- Matplotlib, Seaborn and WordCloud
- NetworkX
- pytest
- Git and GitHub

**Data sources:** Kaggle (BBC News, HuffPost News Category Dataset) and Hugging Face (CNN/DailyMail)

---

## Repository Structure

```
Raelon-Reed-NLP-Course/
│
├── Labs/
│   ├── Lab01-NLP-in-Action/
│   ├── Lab02-Basic-NLP-Preprocessing/
│   ├── Lab04-Text-Representation/
│   ├── Lab05-POS-Tagging/
│   └── Lab07-Sentiment-and-Emotion-Analysis/
│
├── ITAI2373-NewsBot-Midterm/
├── ITAI2373-NewsBot-Final/
│
├── README.md
├── requirements.txt
└── .gitignore
```

Labs 03 and 06 are not included in this portfolio.

---

## Featured Projects

### NewsBot 2.0 Intelligence System (Final Project)

NewsBot 2.0 extends the midterm into a full news intelligence platform. It combines two Kaggle datasets (BBC News for classification and HuffPost news from 2012-2022 for trends) and integrates every course module into one system that:

- Classifies articles with a calibrated ensemble, confidence scores, multi-label output and a human-review flag
- Discovers topics with LDA and NMF and tracks how topics and sentiment change over time
- Maps people, organizations and places into a knowledge graph
- Summarizes articles and finds related coverage with sentence embeddings
- Detects and translates Spanish, French, German, Italian and Portuguese articles
- Answers natural-language questions with follow-ups, such as "Show me positive technology news from 2016"

Full details, notebooks, tests and documentation are in the [project folder](ITAI2373-NewsBot-Final/).

### NewsBot Intelligence System (Mid-Term Project)

The NewsBot Intelligence System is an end-to-end NLP pipeline that processes news articles and turns them into structured, searchable information. Using the BBC News dataset (1,440 articles across Business, Entertainment, Politics, Sports and Technology), the system:

- Cleans and preprocesses article text
- Identifies the most distinctive terms in each category with TF-IDF
- Compares grammatical and syntactic writing styles across categories
- Measures sentiment and emotional tone
- Classifies articles into categories by comparing Naive Bayes, Logistic Regression and SVM models
- Extracts people, organizations, places, dates and money amounts, and maps how entities are connected
- Processes new, unseen articles through one integrated pipeline

Key concepts demonstrated include:

- Text preprocessing
- Feature engineering with TF-IDF
- Syntax and semantic analysis
- Sentiment analysis
- Machine learning classification and model comparison
- Named entity recognition

Full details and results are in the [project folder](ITAI2373-NewsBot-Midterm/).

---

## Course Highlights

Some of the topics explored during this course, and where each one appears in this portfolio:

| Module | Topic | Where it appears |
|--------|-------|------------------|
| 1 | Introduction to NLP and real-world applications | [Lab 01](Labs/Lab01-NLP-in-Action/), NewsBot business case |
| 2 | Text preprocessing | [Lab 02](Labs/Lab02-Basic-NLP-Preprocessing/), NewsBot preprocessing pipeline |
| 3 | Audio and speech preprocessing | Lab 07 speech features |
| 4 | Text representation (Bag-of-Words, TF-IDF) | [Lab 04](Labs/Lab04-Text-Representation/), Lab 07, NewsBot |
| 5 | Part-of-speech tagging | [Lab 05](Labs/Lab05-POS-Tagging/), NewsBot POS analysis |
| 6 | Syntax parsing and semantic analysis | NewsBot dependency parsing |
| 7 | Sentiment and emotion analysis | [Lab 07](Labs/Lab07-Sentiment-and-Emotion-Analysis/), NewsBot |
| 8 | Text classification and named entity recognition | NewsBot classifier and NER |
| 9 | Topic modeling | [NewsBot 2.0](ITAI2373-NewsBot-Final/) topic discovery (LDA, NMF) and topic trends |
| 10 | Large language models | NewsBot 2.0 summarization (DistilBART), sentence embeddings and semantic search |
| 11 | Machine translation | NewsBot 2.0 language detection and translation (MarianMT) |
| 12 | Conversational AI | NewsBot 2.0 conversational query interface |

---

## Reflection

This portfolio represents the work I have completed throughout my Natural Language Processing course, and this course changed how I think about language data. In my machine learning course I treated text mostly as input for a classifier. In this course I learned that each step of the pipeline, from how text is cleaned to how sentences are parsed, shapes what a model can and cannot understand. One of the clearest lessons came from comparing methods: in Lab 07, a rule-based tool (VADER) outperformed machine learning models that were trained on too little data, and in the NewsBot project, lowercased source text weakened entity recognition. Both showed me that data quality and method choice matter as much as the algorithm itself. I also gained a stronger awareness of the ethical side of NLP, especially how emotion and sentiment systems can be biased against people who express themselves differently. I look forward to building on these skills in future artificial intelligence and data science projects.
