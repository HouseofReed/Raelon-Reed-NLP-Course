# Natural Language Processing Course Portfolio

## Raelon Reed

**Course:** Natural Language Processing (ITAI 2373)

Welcome to my Natural Language Processing course portfolio. This repository documents my learning journey throughout the course and showcases the labs and mid-term project I completed while building skills in how computers process and understand human language.

---

## About Me

I am currently pursuing an Associate of Applied Science in Artificial Intelligence. This course builds on my machine learning coursework ([ITAI 1371 portfolio](https://github.com/HouseofReed/Raelon-Reed-ML-Course)) by focusing on how computers process, represent and interpret human language. My goal is to apply these skills to real-world problems such as understanding customer feedback, organizing large collections of documents and extracting useful information from text.

---

## Skills Developed

Throughout this course I learned how to:

- Preprocess text: cleaning, tokenization, stop word removal and lemmatization
- Represent text with Bag-of-Words and TF-IDF, including n-grams
- Apply part-of-speech tagging and analyze grammatical patterns
- Use dependency parsing to extract subject-verb-object relationships
- Perform rule-based sentiment analysis (VADER, TextBlob) and machine learning sentiment classification
- Analyze speech emotion using audio features (pitch, energy, spectral features)
- Combine text and audio features in multimodal analysis (early fusion)
- Build multi-class text classifiers and evaluate them (accuracy, precision, recall, F1-score, confusion matrices, cross-validation)
- Perform named entity recognition and entity relationship analysis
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

Some of the topics explored during this course include:

- Introduction to NLP and real-world applications
- Text preprocessing
- Audio and speech preprocessing
- Text representation (Bag-of-Words, TF-IDF)
- Part-of-speech tagging
- Syntax parsing and semantic analysis
- Sentiment and emotion analysis
- Text classification and named entity recognition

--------|-------|-------------------------|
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

This portfolio represents the work I have completed throughout my Natural Language Processing course, and this course changed how I think about language data. In my machine learning course I treated text mostly as input for a classifier. In this course I learned that each step of the pipeline, from how text is cleaned to how sentences are parsed, shapes what a model can and cannot understand. One of the clearest lessons came from comparing methods: in Lab 07, a rule-based tool (VADER) outperformed machine learning models that were trained on too little data, and in the NewsBot project, lowercased source text weakened entity recognition. Both showed me that data quality and method choice matter as much as the algorithm itself. I also gained a stronger awareness of the ethical side of NLP, especially how emotion and sentiment systems can be biased against people who express themselves differently. I look forward to building on these skills in future artificial intelligence and data science projects.
