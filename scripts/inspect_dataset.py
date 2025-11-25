from pathlib import Path
import pandas as pd
import numpy as np
p=Path(__file__).resolve().parents[1]/'Quantum_Informatics_Summer_2025'/'covid_sp_dataset.xlsx'
df=pd.read_excel(p)
print('Total rows, cols:', df.shape)

print('\nColumns with 2 unique values (non-null):')
for c in df.columns:
    nun=df[c].nunique(dropna=True)
    if nun==2:
        print(f"- {c}: {df[c].value_counts(dropna=True).to_dict()}")

print('\nColumns with <=6 unique values:')
for c in df.columns:
    nun=df[c].nunique(dropna=True)
    if nun<=6:
        print(f"- {c}: nunique={nun}")

# Try a list of likely names
candidates=['covid','covid_result','result','target','label','class','SARS-Cov-2','sarscov2','PCR']
print('\nMatching candidate names:')
for cand in candidates:
    for c in df.columns:
        if cand.lower() in c.lower():
            print(f"- {c}: nunique={df[c].nunique(dropna=True)} value_counts: {df[c].value_counts(dropna=True).to_dict()}")

# show the first 5 column names
print('\nFirst 30 columns:')
print(list(df.columns[:30]))
