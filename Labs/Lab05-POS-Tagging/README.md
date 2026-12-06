# Lab 05: Part-of-Speech Tagging

**Course:** ITAI 2373 - Natural Language Processing  
**Module:** 05 - Part-of-Speech Tagging

## Overview

In this lab I explored how computers identify the grammatical role of each word in a sentence. The lab had two parts: an in-class exercise on POS tagging fundamentals and a homework lab focused on real-world challenges.

## What I Did

**Part 1: In-Class Exercise**

- Tagged sentences with NLTK and spaCy and compared their results
- Explored ambiguous words that can take different parts of speech depending on context
- Compared the Penn Treebank and Universal tag sets

**Part 2: Homework Lab**

- Tested POS taggers on messy text such as slang, emojis and URLs
- Analyzed customer service messages as a business case study
- Benchmarked NLTK and spaCy for speed and output
- Investigated edge cases and tagging errors

## Key Takeaways

- Penn Treebank tags are more detailed, while Universal tags are simpler and easier to interpret.
- NLTK was faster in my tests and is useful for learning and comparing tag sets. spaCy provided more detailed linguistic information and was easier to use on full sentences.
- Ambiguity, slang, emojis, URLs and technical terms are the biggest challenges for POS taggers.
- POS tagging can support business tasks such as routing customer service tickets to the right department.

## Files

- Lab notebook (.ipynb)

## Tools

Python, Google Colab, NLTK, spaCy, pandas, Matplotlib, Seaborn
