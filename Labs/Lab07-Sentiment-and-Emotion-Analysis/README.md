# Lab 07: Sentiment and Emotion Analysis

**Course:** ITAI 2373, Natural Language Processing (Module 7)
**Notebook:** [L07_Reed_Raelon_ITAI_2373.ipynb](L07_Reed_Raelon_ITAI_2373.ipynb)

## Overview

In this lab, I built and compared several approaches to detecting sentiment and emotion in text and speech:

1. **Rule based sentiment analysis** with VADER and TextBlob
2. **Machine learning classifiers** (Logistic Regression and Random Forest) trained on TF-IDF features
3. **Speech emotion detection** using audio features extracted with librosa (pitch, energy, spectral centroid and tempo)
4. **Multimodal emotion detection** that combines text and audio features through early fusion

## Key Results

| Method | Accuracy |
|--------|----------|
| VADER (rule-based) | 0.667 |
| TextBlob (rule-based) | 0.444 |
| Logistic Regression (TF-IDF) | 0.333 |
| Random Forest (TF-IDF) | 0.333 |
| Audio emotion classifier (Random Forest) | 1.000 |
| Multimodal: text only / audio only / fused | 0.167 / 1.000 / 1.000 |

## What I Learned

- **Data size matters more than algorithm choice.** The machine learning models were trained on only 21 sentences, so they performed at chance level, while VADER's built-in lexicon gave it a clear advantage.
- **Rule-based tools struggle with sarcasm, slang and regional expressions.** My own examples, such as a sarcastic message about a late package and the expression "bless your heart", were scored as positive.
- **Speech carries emotional information that text misses.** On simulated audio, pitch and energy features separated the emotions almost perfectly, although real speech would be far more difficult because of noise, speaker differences and accents.
- **Emotion detection raises ethical concerns.** Cultural, gender and age differences in how people express emotion can lead to biased predictions if training data is not diverse.

## Tools

Python, Google Colab, VADER, TextBlob, scikit-learn, librosa, pandas, NumPy, Matplotlib, Seaborn
