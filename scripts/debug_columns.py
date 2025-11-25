from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parents[1]/'Quantum_Informatics_Summer_2025'/'covid_sp_dataset.xlsx'
df=pd.read_excel(p)
print('Dataset shape:', df.shape)
print('Columns:', list(df.columns[:60]))
# find target
if 'SARS-Cov-2 exam result' in df.columns:
    target='SARS-Cov-2 exam result'
else:
    target=df.columns[-1]
print('Using target:', target)
num_df = df.select_dtypes(include=['number']).copy()
print('Numeric columns count:', num_df.shape[1])
num_df = num_df.dropna(subset=[target]) if target in num_df.columns else num_df
print('After dropna target present in numeric?:', target in num_df.columns)
print('Numeric columns after dropping target (if present):', [c for c in num_df.columns if c!=target][:60])
print('Numeric sample (5 rows):')
print(num_df.head().to_string())
