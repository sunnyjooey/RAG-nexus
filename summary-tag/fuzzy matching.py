# Databricks notebook source
!pip install openpyxl
!pip install rapidfuzz

# COMMAND ----------

import pandas as pd
import os
import string
from rapidfuzz import fuzz, process

# COMMAND ----------

mf = pd.read_excel('/Volumes/nexus_rag/all_docs/master_file/Consolidated Knowledge repository.xlsx', sheet_name='Mastersheet')

directory = '/Volumes/nexus_rag/all_docs/all_raw_docs'
files = [f for f in os.listdir(directory)]

# COMMAND ----------

titles = []
titles_clean = []
best_title = []
best_score = []
for i, row in mf.iterrows():
    # get rid of new line
    title = row['Title ']
    title = title.replace('\n',' ').replace("\u200b",'')
    titles.append(title)
    
    # clean the title
    title = title.replace("'s", 's').replace('’s', 's')
    punc = string.punctuation + '’' + '“' + '”' + '‘' + '—' + '–' + '…' + '„'
    clean_words = ''.join(' ' if c in punc else c for c in title)
    words = clean_words.split()
    words = words[:10]
    title_clean = ' '.join(words)
    s = str(i+1)
    padded = s.zfill(4)
    title_clean = 'KR' + padded + '_' + title_clean
    titles_clean.append(title_clean)

    # best match
    best_match = process.extractOne(title, files)
    best_title.append(best_match[0])
    best_score.append(best_match[1])
    

# COMMAND ----------

mf['Title'] = titles
mf['Filename'] = titles_clean
mf['Best Match'] = best_title
mf['Best Score'] = best_score

# COMMAND ----------

m = mf[['Filename', 'Title', 'Best Match', 'Best Score']]

# COMMAND ----------

m.to_csv('/Volumes/nexus_rag/all_docs/master_file/match.csv', index=False, encoding="utf-8")

# COMMAND ----------

display(m)