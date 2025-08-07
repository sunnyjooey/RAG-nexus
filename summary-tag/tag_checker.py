# Databricks notebook source
!pip install openpyxl
!pip install rapidfuzz

# COMMAND ----------

from rapidfuzz import fuzz, process

# COMMAND ----------

themes = ["Climate change","Corruption","Disaster Risk Reduction","Democracy","Disaster Risk Management","Displacement & Migration","Economic Development","Education","Employment","Energy","Environment","Equality","Food security & Nutrition","Gender","Governance","Health", "Human rights","Human security","Human capital","Inclusive growth","Justice","Legal","Livelihood","Mental Health & Psychosocial support","Mine Action","Peace & Security","Political stability","Poverty","Prevention","Protection","Public Sector Reform","Recovery","Resilience","Rule of Law","Security Sector Reform","Shelter","Social Cohesion","Stabilization / prevention of violence","Transitional Justice","Urban planning","Water, Sanitation and Hygiene (WASH)","Youth empowerment"]

ops = ["Better Coordination: Joint gender-sensitive and risk informed analysis of causes and drivers of conflict", "Better Coordination: Empowered leadership", "Better Coordination: Political engagement", "Better Programming: Prioritizing prevention, mediation and peacebuilding", "Better Programming: People at the center", "Better Programming: Do no harm", "Better Programming: Aligning programming with the risk", "Better Programming: Strengthening national and local capacities", "Better Programming: Invest in learning and evidence", "Better Financing: Developing evidence-based humanitarian, development and peace financing strategies", "Better Financing: Predictable, flexible, multi-year financing"]

# COMMAND ----------

d1 = final_df[final_df.summary.isnull()]
d2 = final_df[final_df.summary.notnull()]

# COMMAND ----------

for i in range(d1.shape[0]):
    t1 = d1.iloc[i]['thematic_tags']
    for e1 in t1:
        best1 = process.extractOne(e1, themes)
        score1 = best1[1]
        if score1 < 80:
            print(i,'theme1:', e1, 'IS CLOSEST TO', best1[0], best1[1])
    t2 = d2.iloc[i]['thematic_tags']
    for e2 in t2:
        best2 = process.extractOne(e2, themes)
        score2 = best2[1]
        if score2 < 80:
            print(i,'theme2:', e2, 'IS CLOSEST TO', best2[0], best2[1])
    print('++++++++++++')
    print('')

# COMMAND ----------

best2

# COMMAND ----------

d2.iloc[166]['thematic_tags']