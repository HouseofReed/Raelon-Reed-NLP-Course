# Natural Language Processing Course Portfolio

## Raelon Reed

This repository is my portfolio for **ITAI 2373: Natural Language Processing**. It contains my lab work and my mid-term group project, and it documents how my skills developed as the course moved from basic text processing to complete NLP systems.

---

## About Me

I am pursuing an Associate of Applied Science in Artificial Intelligence. This course builds on my machine learning coursework ([ITAI 1371 portfolio](https://github.com/HouseofReed/Raelon-Reed-ML-Course)) by focusing on how computers process, represent and interpret human language. My goal is to apply these skills to real-world problems such as understanding customer feedback, organizing large collections of documents and extracting useful information from text.

---

## Skills Developed

- Text preprocessing: cleaning, tokenization, stop word removal and lemmatization
- Text representation with Bag-of-Words and TF-IDF, including n-grams
- Part-of-speech tagging and grammatical pattern analysis
- Dependency parsing and extraction of subject-verb-object relationships
- Rule-based sentiment analysis (VADER, TextBlob) and machine learning sentiment classification
- Speech emotion analysis using audio features (pitch, energy, spectral features)
- Multimodal analysis combining text and audio features (early fusion)
- Multi-class text classification and model evaluation (accuracy, precision, recall, F1-score, confusion matrices, cross-validation)
- Named entity recognition and entity relationship analysis
- Evaluating bias, fairness and ethical risks in NLP systems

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
- Matplotlib, Seaborn and WordCloud
- NetworkX
- Kaggle datasets
- Git and GitHub

---

## Repository Structure

```
Raelon-Reed-NLP-Course/
├── README.md
├── requirements.txt
├── .gitignore
├── Labs/
│   └── Lab07-Sentiment-and-Emotion-Analysis/
│       ├── L07_Reed_Raelon_ITAI_2373.ipynb
│       └── README.md
└── ITAI2373-NewsBot-Midterm/
    ├── Midterm_NewsBot_Intelligence_System.ipynb
    └── README.md
```

---

## Featured Project

### NewsBot Intelligence System (Mid-Term Group Project)

The NewsBot Intelligence System is an end-to-end NLP pipeline that processes news articles and turns them into structured, searchable information. Using the BBC News dataset (1,440 articles across Business, Entertainment, Politics, Sports and Technology), the system:

- Cleans and preprocesses article text
- Identifies the most distinctive terms in each category with TF-IDF
- Compares grammatical and syntactic writing styles across categories
- Measures sentiment and emotional tone
- Classifies articles into categories by comparing Naive Bayes, Logistic Regression and SVM models
- Extracts people, organizations, places, dates and money amounts, and maps how entities are connected
- Processes new, unseen articles through one integrated pipeline

Full details, results and my contributions are in the [project folder](ITAI2373-NewsBot-Midterm/).

---

## Course Highlights

| Module | Topic | Work in this repository |
|--------|-------|-------------------------|
| 1 | Introduction to NLP and real-world applications | NewsBot business case |
| 2 | Text preprocessing | NewsBot preprocessing pipeline |
| 3 | Audio and speech preprocessing | Lab 07 speech features |
| 4 | Text representation (Bag-of-Words, TF-IDF) | Lab 07, NewsBot |
| 5 | Part-of-speech tagging | NewsBot POS analysis |
| 6 | Syntax parsing and semantic analysis | NewsBot dependency parsing |
| 7 | Sentiment and emotion analysis | [Lab 07](Labs/Lab07-Sentiment-and-Emotion-Analysis/), NewsBot |
| 8 | Text classification and named entity recognition | NewsBot classifier and NER |

---

## Reflection

This course changed how I think about language data. In my machine learning course I treated text mostly as input for a classifier. In this course I learned that each step of the pipeline, from how text is cleaned to how sentences are parsed, shapes what a model can and cannot understand. One of the clearest lessons came from comparing methods: in Lab 07, a rule-based tool (VADER) outperformed machine learning models that were trained on too little data, and in the NewsBot project, lowercased source text weakened entity recognition. Both showed me that data quality and method choice matter as much as the algorithm itself. I also gained a stronger awareness of the ethical side of NLP, especially how emotion and sentiment systems can be biased against people who express themselves differently.
