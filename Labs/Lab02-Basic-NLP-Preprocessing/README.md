# Lab 02: Basic NLP Preprocessing Techniques

**Course:** ITAI 2373 - Natural Language Processing  
**Module:** 02 - Text Preprocessing

## Overview

In this lab I explored how raw text is cleaned and prepared for NLP analysis. I compared NLTK and spaCy across five types of text (simple, academic, social media, news and product reviews) and built a customizable preprocessing pipeline.

## What I Did

- Tokenized text with NLTK and spaCy and compared how each handled contractions, punctuation, emojis and hashtags
- Removed stop words and compared the NLTK and spaCy stop word lists
- Compared stemming (Porter) and lemmatization and noted where stemming produced non-words
- Cleaned and normalized text (case, punctuation, numbers, URLs, emojis)
- Built a complete preprocessing pipeline and tested Minimal, Standard and Aggressive configurations
- Answered 13 conceptual questions about preprocessing trade-offs

## Key Takeaways

- Preprocessing is a balance between simplifying text for a computer and keeping the information that matters.
- Removing stop words and punctuation does not always help. Words like "not" change meaning, and emojis and punctuation can carry sentiment.
- spaCy provides extra information for each token (part of speech, lemma, stop word flag), while NLTK is simple and flexible. The best choice depends on the project.
- Stemming is fast and useful for search engines, but lemmatization preserves meaning better for tasks like sentiment analysis.

## Files

- [L02_RaelonReed_ITAI_2373_ (4) (2).ipynb](L02_RaelonReed_ITAI_2373_%20(4)%20(2).ipynb): completed lab notebook
- [L02_Journal_RaelonReed_ITAI_2373 (1).docx](L02_Journal_RaelonReed_ITAI_2373%20(1).docx): learning journal reflection

## Tools

Python, Google Colab, NLTK, spaCy
