# Databricks notebook source
!pip install openpyxl

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import pandas as pd
import openpyxl

# COMMAND ----------

# read in masterfile
df = pd.read_excel('/Volumes/nexus_rag/all_docs/master_file/Final Consolidate Knowledge Repository for soft launch.xlsx')

# COMMAND ----------

# MAGIC %md
# MAGIC ### Create main file

# COMMAND ----------

# cleaning
df.columns = [c.strip() for c in df.columns]
df = df[['Filename', 'Title', 'Date', 'Type of publication', 'Language', 'Author', 'Affiliation']]
df.columns = ['Filename', 'Title', 'Year', 'Publication_Type', 'Language', 'Author', 'Affiliation']

# COMMAND ----------

# get links
def get_columnn_data_list(wb, column_number):
    data = []
    ws = wb["Sheet1"]
    for row in ws.iter_rows(min_row=2):
        cell = row[column_number]
        value = cell.hyperlink.target if cell.hyperlink else None
        data.append(value)
    return data


d = pd.read_excel("/Volumes/nexus_rag/all_docs/master_file/Final Consolidate Knowledge Repository for soft launch.xlsx")
wb = openpyxl.load_workbook("/Volumes/nexus_rag/all_docs/master_file/Final Consolidate Knowledge Repository for soft launch.xlsx")

column_number = d.columns.get_loc('Link')
df['Link'] = get_columnn_data_list(wb, column_number)

# COMMAND ----------

# cleaning of column content
df['Publication_Type'] = df['Publication_Type'].apply(lambda x: x.strip().title())
df['Language'] = df['Language'].apply(lambda x: x.strip().title())

# COMMAND ----------

# make unique ID
df['PID'] = df['Filename'].apply(lambda x: x.split('_')[0])
df = df[['PID', 'Filename', 'Title', 'Year', 'Publication_Type', 'Language', 'Author', 'Affiliation', 'Link']]

# COMMAND ----------

# save
sdf = spark.createDataFrame(df)
sdf.write.format('delta').mode("overwrite").saveAsTable('nexus_rag.all_docs.main_file')

# COMMAND ----------

# MAGIC %md
# MAGIC ### Authors

# COMMAND ----------

da = df[['PID']]
da['Authors'] = df['Author'].apply(lambda x: str(x).split(',') if pd.notnull(x) else [])
da['Authors'] = da['Authors'].apply(lambda ary: [x.strip() for x in ary])

# COMMAND ----------

from cleaning import cleaning

# COMMAND ----------

da['Authors'] =  da['Authors'].apply(lambda lst: [cleaning[x] if x in cleaning else x for x in lst])

# COMMAND ----------

# Use MultiLabelBinarizer
from sklearn.preprocessing import MultiLabelBinarizer
mlb = MultiLabelBinarizer()

dummies = pd.DataFrame(mlb.fit_transform(da['Authors']), columns=mlb.classes_)
da = da.join(dummies)

# COMMAND ----------

da.drop(['Authors',''], axis=1, inplace=True)

# COMMAND ----------

da.to_csv('/Volumes/nexus_rag/all_docs/master_file/authors.csv', index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Affiliation

# COMMAND ----------

daf = df[['PID']]
daf['Affiliation'] = df['Affiliation'].apply(lambda x: str(x).split(',') if pd.notnull(x) else [])
daf['Affiliation'] = daf['Affiliation'].apply(lambda ary: [x.strip() for x in ary])

# COMMAND ----------

daf['Affiliation'] =  daf['Affiliation'].apply(lambda lst: [cleaning[x] if x in cleaning else x for x in lst])

# COMMAND ----------

# Use MultiLabelBinarizer
from sklearn.preprocessing import MultiLabelBinarizer
mlb = MultiLabelBinarizer()

dummies = pd.DataFrame(mlb.fit_transform(daf['Affiliation']), columns=mlb.classes_)
daf = daf.join(dummies)

daf.drop(['Affiliation'], axis=1, inplace=True)

# COMMAND ----------

daf.to_csv('/Volumes/nexus_rag/all_docs/master_file/affiliation.csv', index=False)