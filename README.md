#### UNDP Nexus Academy — Crisis Corpus
A curated, searchable collection of crisis-related texts designed to support research, analysis, and knowledge access across humanitarian and development contexts. 
  
This repository focuses on making high-value crisis documents easier to explore and use by combining large language models (LLMs) with modern retrieval and summarization workflows. 
  
What this project does
* Cleans and standardizes crisis-related documents
* Generates summaries and semantic tags using LLMs
* Makes the corpus searchable and explorable through a RAG-based chatbot interface

Repository structure
```
.
├── summary-tag/
│   └── Code for cleaning documents and generating summaries and tags using LLMs
│
├── llm-rag-chatbot/
│   └── Databricks boilerplate adapted to expose the corpus via a RAG-powered chatbot
```
`summary-tag/`
Contains pipelines and utilities to:
* Clean and normalize raw crisis documents
* Generate concise summaries
* Apply topical and semantic tags using LLMs
These outputs are intended to power downstream search and retrieval.

`llm-rag-chatbot/`
Implements a Retrieval-Augmented Generation (RAG) chatbot (adapted using Databricks boiler-plate code):
* Adapted to index and query the Crisis Corpus
* Enables natural-language access to the curated documents

Use cases
* Rapid exploration of crisis-related knowledge
* Policy and program research
* Training, education, and institutional learning
* Prototyping AI-assisted knowledge tools for humanitarian contexts
