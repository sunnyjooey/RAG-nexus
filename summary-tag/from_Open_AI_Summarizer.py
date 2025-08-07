# Databricks notebook source
!pip install openai python-dotenv
!pip install azure-identity
!pip install tiktoken

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

txt = spark.read.table('nexus_rag.all_docs.text_file')
main = spark.read.table('nexus_rag.all_docs.main_file')

# COMMAND ----------

display(txt)

# COMMAND ----------

df = txt.join(main, ['PID'], how='left')
df = df.toPandas()

# COMMAND ----------

volume_dir = '2507_tags'

# COMMAND ----------

#### creds ######
from pyspark.sql import SparkSession
from pyspark.dbutils import DBUtils

spark = SparkSession.builder.getOrCreate()
dbutils = DBUtils(spark)

openai_key = dbutils.secrets.get(scope='ceha', key='openai_api_key')
openai_endpoint = dbutils.secrets.get(scope='ceha', key='openai_endpoint')

# COMMAND ----------

from openai import AzureOpenAI

# gets the API Key from environment variable AZURE_OPENAI_API_KEY
client = AzureOpenAI(api_key=openai_key,
    # https://learn.microsoft.com/azure/ai-services/openai/reference#rest-api-versioning
    api_version="2023-07-01-preview",
    # https://learn.microsoft.com/azure/cognitive-services/openai/how-to/create-resource?pivots=web-portal#create-a-resource
    azure_endpoint=openai_endpoint,
)


# COMMAND ----------

# main_prompt = """
# ***DIRECTIONS***
# Carefully ingest the document provided and execute the following steps. The title, the language, the type of document (report, paper, book chapter, etc.), and the entire text are provided. The response MUST be in the provided JSON format in ENGLISH.

# 1. Summarize the main ideas and points of the entire document using a maximum of 200 words. The tone should be similar to an abstract. Write clearly and do NOT include information not mentioned in the document.  
# 2. Identify all countries in the document. Only include countries with significant mention in the document.
# 3. Tag the document with the sets of tags provided below. Only include tags with significant coverage in the document. Multiple tags within each set can be used for a single document.

# ***TAGS***
# "HDP_TAGS": ["Humanitarian","Development","Peace"] 

# "THEMATIC_TAGS": ["Climate change","Corruption","Disaster Risk Reduction","Democracy","Disaster Risk Management","Displacement & Migration","Economic Development","Education","Employment","Energy","Environment","Equality","Food security & Nutrition","Gender","Governance","Health",
# "Human rights","Human security","Human capital","Inclusive growth","Justice","Legal","Livelihood","Mental Health & Psychosocial support","Mine Action","Peace & Security","Political stability","Poverty","Prevention","Protection","Public Sector Reform","Recovery","Resilience","Rule of Law","Security Sector Reform","Shelter","Social Cohesion","Stabilization / prevention of violence","Transitional Justice","Urban planning","Water, Sanitation and Hygiene (WASH)","Youth empowerment"]

# "OPERATIONAL_TAGS": ["Better Coordination: Joint gender-sensitive and risk informed analysis of causes and drivers of conflict", "Better Coordination: Empowered leadership", "Better Coordination: Political engagement", "Better Programming: Prioritizing prevention, mediation and peacebuilding", "Better Programming: People at the center", "Better Programming: Do no harm", "Better Programming: Aligning programming with the risk", "Better Programming: Strengthening national and local capacities", "Better Programming: Invest in learning and evidence", "Better Financing: Developing evidence-based humanitarian, development and peace financing strategies", "Better Financing: Predictable, flexible, multi-year financing"]


# ***RESPONSE FORMAT***
# {{
#     "SUMMARY": "Summary of the report or paper",
#     "COUNTRIES": ["country1", "country2"],
#     "HDP_TAGS": ["tag1", "tag2"],
#     "THEMATIC_TAGS": ["tag1", "tag2", "tag3"],
#     "OPERATIONAL_TAGS": ["tag1", "tag2"]
# }}


# ***DOCUMENT***
# TITLE: {title}
# LANGUAGE: {lang}
# TYPE: {tpe}
# TEXT:
# {txt}

# """

# COMMAND ----------

main_prompt = """
***DIRECTIONS***
Carefully ingest the document provided and execute the following step. The title, the language, the type of document (report, paper, book chapter, etc.), and the entire text are provided. The response MUST be in the provided JSON format in ENGLISH.

1. Tag the document with the sets of tags provided below. Only include tags with significant coverage in the document. Only use the tags provided and do not invent your own tags. Multiple tags within each set can be used for a single document.

***TAGS***

"THEMATIC_TAGS": ["Climate change","Corruption","Disaster Risk Reduction","Democracy","Disaster Risk Management","Displacement & Migration","Economic Development","Education","Employment","Energy","Environment","Equality","Food security & Nutrition","Gender","Governance","Health",
"Human rights","Human security","Human capital","Inclusive growth","Justice","Legal","Livelihood","Mental Health & Psychosocial support","Mine Action","Peace & Security","Political stability","Poverty","Prevention","Protection","Public Sector Reform","Recovery","Resilience","Rule of Law","Security Sector Reform","Shelter","Social Cohesion","Stabilization / prevention of violence","Transitional Justice","Urban planning","Water, Sanitation and Hygiene (WASH)","Youth empowerment"]

"OPERATIONAL_TAGS": ["Better Coordination: Joint gender-sensitive and risk informed analysis of causes and drivers of conflict", "Better Coordination: Empowered leadership", "Better Coordination: Political engagement", "Better Programming: Prioritizing prevention, mediation and peacebuilding", "Better Programming: People at the center", "Better Programming: Do no harm", "Better Programming: Aligning programming with the risk", "Better Programming: Strengthening national and local capacities", "Better Programming: Invest in learning and evidence", "Better Financing: Developing evidence-based humanitarian, development and peace financing strategies", "Better Financing: Predictable, flexible, multi-year financing"]


***RESPONSE FORMAT***
{{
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

import json
import pandas as pd
import numpy as np

chunks = np.array_split(df, 20)  
for c, chunk in enumerate(chunks):
    print(f"Processing chunk {c}...")
    
    chunk_df = pd.DataFrame()
    for i, row in chunk.iterrows():
        title = row['Title']
        lang = row['Language']
        tpe = row['Publication_Type']
        txt = row['text']
        loc = row['PID']
        pmt = main_prompt.format(title=title, lang=lang, tpe=tpe, txt=txt)

        message = [
                    {
                        "role": "user",
                        "content": pmt,
                    },
                ]

        tkn_cnt = count_chat_tokens(message)

        if tkn_cnt < 128000:
            completion = client.chat.completions.create(
                model="gpt-4o-cb",  # e.g. gpt-35-instant
                messages=message
            )
            
            try: 
                answer = json.loads(completion.to_json())['choices'][0]['message']['content']
                tmp = answer.strip('`').strip('\n').strip('json').strip('\n')
                answer = json.loads(tmp)

                sub_df = pd.DataFrame(
                    {
                        'PID': [loc],
                        'title': [title],
                        'thematic_tags': [answer['THEMATIC_TAGS']],
                        'operational_tags': [answer['OPERATIONAL_TAGS']]}
                )
                chunk_df = pd.concat([chunk_df, sub_df], axis=0)
            except:
                print(f"Error parsing {loc} in chunk {c}")
    
        else:
            print(f"Skipping {loc} in chunk {c} due to token count {tkn_cnt}")
    
    sdf = spark.createDataFrame(chunk_df)
    sdf.write.format('delta').mode("append").saveAsTable('nexus_rag.all_docs.knowledge_repo_file')


# COMMAND ----------

final_df = spark.read.table('nexus_rag.all_docs.knowledge_repo_file')
final_df = final_df.toPandas()

# COMMAND ----------

display(final_df)

# COMMAND ----------

summary = final_df[['PID', 'title', 'summary']]
summary.to_csv(f'/Volumes/nexus_rag/all_docs/{volume_dir}/summary.csv', index=False)

# COMMAND ----------

# Use MultiLabelBinarizer
from sklearn.preprocessing import MultiLabelBinarizer
mlb = MultiLabelBinarizer()

# COMMAND ----------

countries = final_df[['PID','countries']]

dummies = pd.DataFrame(mlb.fit_transform(countries['countries']), columns=mlb.classes_)
countries  = countries.reset_index(drop=True)
dummies = dummies.reset_index(drop=True)
countries = countries.join(dummies)
countries = countries.drop('countries', axis=1)
countries.to_csv(f'/Volumes/nexus_rag/all_docs/{volume_dir}/countries.csv', index=False)

# COMMAND ----------

hdp_tags = final_df[['PID','hdp_tags']]

dummies = pd.DataFrame(mlb.fit_transform(hdp_tags['hdp_tags']), columns=mlb.classes_)
hdp_tags  = hdp_tags.reset_index(drop=True)
dummies = dummies.reset_index(drop=True)
hdp_tags = hdp_tags.join(dummies)
hdp_tags = hdp_tags.drop('hdp_tags', axis=1)
hdp_tags.to_csv(f'/Volumes/nexus_rag/all_docs/{volume_dir}/hdp_tags.csv', index=False)

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

!pip install openpyxl
!pip install rapidfuzz

# COMMAND ----------

from rapidfuzz import fuzz, process
import pandas as pd

# COMMAND ----------

final_df = spark.read.table('nexus_rag.all_docs.knowledge_repo_full')
final_df = final_df.toPandas()

# COMMAND ----------

themes = ["Climate change","Corruption","Disaster Risk Reduction","Democracy","Disaster Risk Management","Displacement & Migration","Economic Development","Education","Employment","Energy","Environment","Equality","Food security & Nutrition","Gender","Governance","Health", "Human rights","Human security","Human capital","Inclusive growth","Justice","Legal","Livelihood","Mental Health & Psychosocial support","Mine Action","Peace & Security","Political stability","Poverty","Prevention","Protection","Public Sector Reform","Recovery","Resilience","Rule of Law","Security Sector Reform","Shelter","Social Cohesion","Stabilization / prevention of violence","Transitional Justice","Urban planning","Water, Sanitation and Hygiene (WASH)","Youth empowerment"]

ops = ["Better Coordination: Joint gender-sensitive and risk informed analysis of causes and drivers of conflict", "Better Coordination: Empowered leadership", "Better Coordination: Political engagement", "Better Programming: Prioritizing prevention, mediation and peacebuilding", "Better Programming: People at the center", "Better Programming: Do no harm", "Better Programming: Aligning programming with the risk", "Better Programming: Strengthening national and local capacities", "Better Programming: Invest in learning and evidence", "Better Financing: Developing evidence-based humanitarian, development and peace financing strategies", "Better Financing: Predictable, flexible, multi-year financing"]

# COMMAND ----------

thematic_tags = final_df[['PID','thematic_tags']]

# COMMAND ----------

all_tags = []
for i in range(thematic_tags.shape[0]):
    t1 = thematic_tags.iloc[i]['thematic_tags']
    tags = []
    for e1 in t1:
        best1 = process.extractOne(e1, themes)
        score1 = best1[1]
        if score1 >= 90:
           tags.append(best1[0])
    all_tags.append(tags)

thematic_tags['thematic_tags'] = all_tags

# COMMAND ----------

dummies = pd.DataFrame(mlb.fit_transform(thematic_tags['thematic_tags']), columns=mlb.classes_)
thematic_tags  = thematic_tags.reset_index(drop=True)
dummies = dummies.reset_index(drop=True)
thematic_tags = thematic_tags.join(dummies)
thematic_tags = thematic_tags.drop('thematic_tags', axis=1)
thematic_tags.to_csv(f'/Volumes/nexus_rag/all_docs/{volume_dir}/thematic_tags.csv', index=False)

# COMMAND ----------

operational_tags = final_df[['PID','operational_tags']]

# COMMAND ----------

all_tags = []
for i in range(operational_tags.shape[0]):
    t1 = operational_tags.iloc[i]['operational_tags']
    tags = []
    for e1 in t1:
        best1 = process.extractOne(e1, ops)
        score1 = best1[1]
        tags.append(best1[0])
    all_tags.append(tags)

operational_tags['operational_tags'] = all_tags

# COMMAND ----------

dummies = pd.DataFrame(mlb.fit_transform(operational_tags['operational_tags']), columns=mlb.classes_)
operational_tags  = operational_tags.reset_index(drop=True)
dummies = dummies.reset_index(drop=True)
operational_tags = operational_tags.join(dummies)
operational_tags = operational_tags.drop('operational_tags', axis=1)
operational_tags.to_csv(f'/Volumes/nexus_rag/all_docs/{volume_dir}/operational_tags.csv', index=False)

# COMMAND ----------

main = spark.read.table('nexus_rag.all_docs.main_file')
main = main.toPandas()

# COMMAND ----------

typ = main[['PID','Publication_Type']]
typ.to_csv(f'/Volumes/nexus_rag/all_docs/{volume_dir}/pub_type.csv', index=False)

# COMMAND ----------

