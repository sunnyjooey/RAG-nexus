# Databricks notebook source
!pip install pypdf

# COMMAND ----------

import warnings
from pypdf import PdfReader
import io
import re
import pandas as pd

def parse_bytes_pypdf(raw_doc_contents_bytes: bytes):
    #Note: in production setting you might want to try/catch errors here to handle incorrect pdf/files
    pdf = io.BytesIO(raw_doc_contents_bytes)
    reader = PdfReader(pdf)
    parsed_content = [page_content.extract_text() for page_content in reader.pages]
    return "\n".join(parsed_content)

# COMMAND ----------

file_dir = '/Volumes/nexus_rag/all_docs/all_raw_docs_clean/'

# COMMAND ----------

sdf = spark.read.table('nexus_rag.all_docs.main_file')
df = sdf.toPandas()

# COMMAND ----------

display(df)

# COMMAND ----------

from pypdf import PdfReader  # or from pypdf import PdfReader
import io

errors = []
idx = []
texts = []

for i, row in df.iterrows():
    filename = df.loc[i, 'Filename']
    filename = f'{file_dir}{filename}.pdf'
    ix = df.loc[i, 'PID']

    try: 
        # Let's say you have PDF bytes already
        with open(filename, "rb") as f:
            pdf_bytes = f.read()
        print(filename)

        # Wrap bytes in a BytesIO stream
        pdf_stream = io.BytesIO(pdf_bytes)

        # Load PDF from the stream
        reader = PdfReader(pdf_stream)

        all_text = ""
        for i, page in enumerate(reader.pages):
            text = page.extract_text() + "\n"
            all_text += text
        
        idx.append(ix)
        texts.append(all_text)
        
    except Exception as e:
        print(f'ERROR IN FILE: {filename}: {e}')
        errors.append(filename)

text_df = pd.DataFrame({'PID': idx, 'text': texts})

# COMMAND ----------

sdf = spark.createDataFrame(text_df)

# COMMAND ----------

display(sdf)

# COMMAND ----------

sdf.write.format('delta').mode("overwrite").saveAsTable('nexus_rag.all_docs.text_file')

# COMMAND ----------

errors