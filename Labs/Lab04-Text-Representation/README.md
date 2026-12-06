# Lab 04: Text Representation: From Words to Numbers

**Course:** ITAI 2373 - Natural Language Processing  
**Module:** 04 - Text Representation

## Overview

In this lab I explored how text is converted into numbers that machine learning models can use. I worked from simple word counts to dense word embeddings, then compared the methods in a text classification system.

## What I Did

- Built a text preprocessor and a Bag of Words representation from scratch, then compared it with scikit-learn's CountVectorizer
- Implemented TF-IDF from scratch and compared it with TfidfVectorizer
- Analyzed bigrams and trigrams to capture word order
- Measured document similarity with cosine similarity and compared BOW and TF-IDF results
- Explored pre-trained word embeddings with gensim, including word similarity and word arithmetic (king - man + woman ≈ queen)
- Built text classification pipelines and compared how each representation performed
- Considered real-world applications and ethical issues such as bias in embeddings

## Key Takeaways

- Bag of Words is simple and works for tasks like spam filtering, but it loses word order and meaning.
- TF-IDF gives more weight to words that help identify a specific document, which makes it useful for search and document retrieval.
- N-grams keep some word order and context (for example, "not good"), but they increase the number of features.
- Word embeddings capture relationships between words based on how they are used, but they can also carry biases from their training data.
- There is no single best representation. The right choice depends on the task and the information that matters.

## Files

- Lab notebook (.ipynb)
- Learning journal reflection (.pdf)

## Tools

Python, Google Colab, NLTK, scikit-learn, gensim, pandas, NumPy, Matplotlib, Seaborn
