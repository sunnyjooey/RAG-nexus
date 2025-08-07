# Databricks notebook source
!pip install pypdf
!pip install tiktoken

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

main_prompt = """
***DIRECTIONS***
Carefully ingest the document provided and execute the following steps. The title, the language, the type of document (report, paper, book chapter, etc.), and the entire text are provided. The response MUST be in the provided format in ENGLISH.

1. Summarize the main ideas and points of the entire document using a maximum of 200 words. Write clearly and do not include information not mentioned in the document.  
2. Identify all countries in the document. Only include countries with significant mention in the document.
3. Tag the document with the sets of tags provided below. Multiple tags within each set can be used for a single document.

***TAGS***
"HDP TAGS": ["Humanitarian","Development","Peace"] 

"THEMATIC TAGS": ["Climate change","Corruption","Disaster Risk Reduction","Democracy","Disaster Risk Management","Displacement & Migration","Economic Development","Education","Employment","Energy","Environment","Equality","Food security & Nutrition","Gender","Governance","Health",
"Human rights","Human security","Human capital","Inclusive growth","Justice","Legal","Livelihood","Mental Health & Psychosocial support","Mine Action","Peace & Security","Political stability","Poverty","Prevention","Protection","Public Sector Reform","Recovery","Resilience","Rule of Law","Security Sector Reform","Shelter","Social Cohesion","Stabilization / prevention of violence","Transitional Justice","Urban planning","Water, Sanitation and Hygiene (WASH)","Youth empowerment"]

"OPERATIONAL TAGS": ["Better Coordination: Joint gender-sensitive and risk informed analysis of causes and drivers of conflict", "Better Coordination: Empowered leadership", "Better Coordination: Political engagement", "Better Programming: Prioritizing prevention, mediation and peacebuilding", "Better Programming: People at the center", "Better Programming: Do no harm", "Better Programming: Aligning programming with the risk", "Better Programming: Strengthening national and local capacities", "Better Programming: Invest in learning and evidence", "Better Financing: Developing evidence-based humanitarian, development and peace financing strategies", "Better Financing: Predictable, flexible, multi-year financing"]


***RESPONSE FORMAT***
{{
    "SUMMARY": "Summary of the report or paper",
    "COUNTRIES": ["country1", "country2"],
    "HDP_TAGS": ["tag1", "tag2"],
    "THEMATIC_TAGS": ["tag1", "tag2", "tag3"],
    "OPERATIONAL_TAGS": ["tag1", "tag2"]
}}


***DOCUMENT***
TITLE: {title}
LANGUAGE: {lang}
TYPE: {tpe}
TEXT:
{txt}

"""

# COMMAND ----------

import tiktoken

def count_chat_tokens(messages, model="gpt-4"):
    # Choose the appropriate encoding
    encoding = tiktoken.encoding_for_model(model)

    # Each message follows the format: {"role": ..., "content": ...}
    # The number of tokens per message varies by model
    if model.startswith("gpt-3.5"):
        tokens_per_message = 4  # system/assistant/user + overhead
        tokens_per_name = -1    # If "name" is in the message, adjust
    elif model.startswith("gpt-4"):
        tokens_per_message = 3
        tokens_per_name = 1
    else:
        raise NotImplementedError(f"Token counting not implemented for model {model}")

    num_tokens = 0
    for message in messages:
        num_tokens += tokens_per_message
        for key, value in message.items():
            num_tokens += len(encoding.encode(value))
            if key == "name":
                num_tokens += tokens_per_name
    num_tokens += 3  # Every reply is primed with <|start|>assistant
    return num_tokens

# COMMAND ----------

from pypdf import PdfReader  # or from pypdf import PdfReader
import io

errors = []
long = []

for i in range(len(df)):
    filename = df.loc[i, 'Filename']
    filename = f'{file_dir}{filename}.pdf'
    title = df.loc[i, 'Title']
    lang = df.loc[i, 'Language']
    tpe = df.loc[i, 'Publication_Type']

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

        pmt = main_prompt.format(title=title, lang=lang, tpe=tpe, txt=all_text)

        message = [
                    {
                        "role": "user",
                        "content": pmt,
                    },
                ]

        tkn_cnt = count_chat_tokens(message)

        if tkn_cnt >= 128000:
            long.append(filename)
        
    except Exception as e:
        errors.append(filename)


# COMMAND ----------

/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0066_The humanitarian anchor A social economy approach to assistance in.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0138_Pathways for Peace Inclusive Approaches to Preventing Violent Conflict.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0144_Resolution adopted by the General Assembly on 27th April 2016.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0240_Overview of ODA to fragile contexts.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0257_Mapping Good Practice in the Implementation of Humanitarian Development.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0267_Multi sectoral approaches to enhancing food security and nutrition.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0287_In the Eye of the Storm Humanitarian NGOs Complex Emergencies.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0315_Ethiopias Nutrition Centric Triple Nexus Approach A Summary.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0340_Humanitarian Development Peace Nexus Approaches in Conflict and Disaster Settings.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0363_Integrating Peacebuilding into Humanitarian and Development Programming.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0385_Building Institutional Capacity for Conflict Sensitive Practice The Case of.pdf
/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0414_Summary Report of Multi Stakeholder Regional Workshop on the New.pdf

# COMMAND ----------

errors

# COMMAND ----------

long

# COMMAND ----------

filename = '/Volumes/nexus_rag/all_docs/all_raw_docs_clean/KR0070_Realities and Myths of the Triple Nexus Local Perspectives on.pdf'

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

# COMMAND ----------

print(all_text)

# COMMAND ----------

