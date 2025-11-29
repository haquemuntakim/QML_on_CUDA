"""Run QSVC (ZZ & Pauli feature maps) only using Qiskit in the QML env.
Saves per-fold CSVs into results_cpu and copies them into the latest results_summary_auto_* folder.
"""
import sys
from pathlib import Path
from datetime import datetime
import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.feature_selection import SelectKBest, f_classif

root = Path(__file__).resolve().parent
results_cpu = root / 'results_cpu'
results_cpu.mkdir(exist_ok=True)
# find latest results_summary_auto_*
summary_candidates = sorted(root.glob('results_summary_auto_*'))
if summary_candidates:
    summary_out = summary_candidates[-1]
else:
    summary_out = root / ('results_summary_auto_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    summary_out.mkdir(parents=True, exist_ok=True)

logf = summary_out / 'run_qsvc_only.log'

def log(msg):
    ts = datetime.now().isoformat()
    print(f'[{ts}] {msg}')
    with open(logf, 'a', encoding='utf-8') as fh:
        fh.write(f'[{ts}] {msg}\n')

log('Starting QSVC-only run')
# check qiskit imports with fallbacks for Aer provider
QISKIT_AVAILABLE = False
try:
    # prefer top-level Aer
    from qiskit import Aer as _Aer
    Aer_backend = _Aer
    log('Imported Aer from qiskit')
    QISKIT_AVAILABLE = True
except Exception:
    try:
        # try qiskit.providers.aer
        from qiskit.providers.aer import Aer as _Aer
        Aer_backend = _Aer
        log('Imported Aer from qiskit.providers.aer')
        QISKIT_AVAILABLE = True
    except Exception:
        try:
            # try qiskit_aer package
            import qiskit_aer
            from qiskit_aer import Aer as _Aer
            Aer_backend = _Aer
            log('Imported Aer from qiskit_aer')
            QISKIT_AVAILABLE = True
        except Exception as e:
            log(f'Aer import failed: {e}')
            Aer_backend = None
try:
    from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap
    # use fidelity-based kernel provided by qiskit-machine-learning
    from qiskit_machine_learning.kernels.fidelity_statevector_kernel import FidelityStatevectorKernel
    if not QISKIT_AVAILABLE:
        QISKIT_AVAILABLE = Aer_backend is not None
except Exception as e:
    log(f'qiskit machine learning import failed: {e}')
    QISKIT_AVAILABLE = False

if not QISKIT_AVAILABLE:
    log('Qiskit components not available in this environment. Exiting.')
    sys.exit(2)
else:
    log('Qiskit available: True')

# load dataset
candidates = list(root.rglob('covid*'))
data_path = None
for p in candidates:
    if p.suffix.lower() in ('.xlsx', '.csv') and 'sp_dataset' in p.name.lower():
        data_path = p; break
if data_path is None:
    for p in candidates:
        if p.suffix.lower() in ('.xlsx', '.csv'):
            data_path = p; break
if data_path is None:
    log('Dataset not found. Exiting.'); sys.exit(1)
log(f'Loading dataset {data_path}')
if data_path.suffix.lower() in ('.xlsx', '.xls'):
    df_full = pd.read_excel(data_path)
else:
    df_full = pd.read_csv(data_path)

# target
target_col = 'SARS-Cov-2 exam result' if 'SARS-Cov-2 exam result' in df_full.columns else df_full.columns[-1]
num_df = df_full.select_dtypes(include=[np.number]).copy().dropna(axis=1, how='all')

y_series = df_full[target_col]
if y_series.dtype == object or str(y_series.dtype).startswith('category'):
    y = y_series.map(lambda v: 1 if str(v).lower().strip() in ('positive','detected','pos','1','true','yes') else 0)
else:
    y = y_series
mask = y.notna()
X_full = num_df.loc[mask].reset_index(drop=True)
y = y.loc[mask].astype(int).reset_index(drop=True)

K_VALUES = list(range(2,12))
N_SPLITS = 10
RANDOM_STATE = 42

for k in K_VALUES:
    log(f'Beginning QSVC k={k}')
    # select features
    try:
        selector = SelectKBest(f_classif, k=k)
        selector.fit(X_full.fillna(X_full.median()), y)
        feats = list(X_full.columns[selector.get_support()])
    except Exception:
        feats = list(X_full.columns[:k])
    log(f'Using {len(feats)} features: {feats[:6]}...')
    Xk = X_full[feats].copy()
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    num_qubits = min(len(feats), 12)

    # ZZ
    zz_records = []
    try:
        feature_map = ZZFeatureMap(feature_dimension=num_qubits, reps=1)
        qkernel = FidelityStatevectorKernel(feature_map=feature_map)
    except Exception as e:
        log(f'Error building quantum kernel for ZZ at k={k}: {e}')
        continue
    for fold,(ti,tei) in enumerate(skf.split(Xk,y), start=1):
        Xtr = Xk.iloc[ti].copy(); Xte = Xk.iloc[tei].copy()
        ytr = y.iloc[ti].copy(); yte = y.iloc[tei].copy()
        imp = SimpleImputer(strategy='median'); Xtr_imp = pd.DataFrame(imp.fit_transform(Xtr), columns=Xtr.columns); Xte_imp = pd.DataFrame(imp.transform(Xte), columns=Xte.columns)
        sc = StandardScaler(); Xtrs = pd.DataFrame(sc.fit_transform(Xtr_imp), columns=Xtr_imp.columns); Xtes = pd.DataFrame(sc.transform(Xte_imp), columns=Xte_imp.columns)
        try:
            Ktrain = qkernel.evaluate(x_vec=Xtrs.iloc[:,:num_qubits].values)
            Ktest = qkernel.evaluate(x_vec=Xtes.iloc[:,:num_qubits].values, y_vec=Xtrs.iloc[:,:num_qubits].values)
            svc_k = SVC(kernel='precomputed', class_weight='balanced', random_state=RANDOM_STATE)
            svc_k.fit(Ktrain, ytr)
            ypred = svc_k.predict(Ktest)
        except Exception as e:
            log(f'QSVC ZZ fold error k={k} fold={fold}: {e}')
            ypred = [0]*len(yte)
        acc = accuracy_score(yte, ypred); prec = precision_score(yte, ypred, zero_division=0); rec = recall_score(yte, ypred, zero_division=0); f1 = f1_score(yte, ypred, zero_division=0)
        cm = confusion_matrix(yte, ypred, labels=[0,1])
        zz_records.append({'k':k,'fold':fold,'accuracy':acc,'precision':prec,'recall':rec,'f1':f1,'tp':int(cm[1,1]),'tn':int(cm[0,0]),'fp':int(cm[0,1]),'fn':int(cm[1,0])})
    # save
    if zz_records:
        dfzz = pd.DataFrame(zz_records)
        per = results_cpu / f'qsvc_zz_k_{k}_folds_per_fold.csv'
        agg = results_cpu / f'qsvc_zz_k_{k}_folds_feature_size_results.csv'
        dfzz.to_csv(per, index=False)
        pd.DataFrame([{'k':k,'model':f'qsvc_zz_k_{k}_folds','accuracy_mean':dfzz['accuracy'].mean(),'accuracy_std':dfzz['accuracy'].std(),'f1_mean':dfzz['f1'].mean(),'f1_std':dfzz['f1'].std()}]).to_csv(agg, index=False)
        try:
            import shutil
            shutil.copy2(per, summary_out)
            shutil.copy2(agg, summary_out)
        except Exception:
            pass
    log(f'Completed QSVC ZZ for k={k}')

    # Pauli
    pauli_records = []
    try:
        feat_map = PauliFeatureMap(feature_dimension=num_qubits, reps=1)
        qkernel = FidelityStatevectorKernel(feature_map=feat_map)
    except Exception as e:
        log(f'Error building quantum kernel for Pauli at k={k}: {e}')
        continue
    for fold,(ti,tei) in enumerate(skf.split(Xk,y), start=1):
        Xtr = Xk.iloc[ti].copy(); Xte = Xk.iloc[tei].copy()
        ytr = y.iloc[ti].copy(); yte = y.iloc[tei].copy()
        imp = SimpleImputer(strategy='median'); Xtr_imp = pd.DataFrame(imp.fit_transform(Xtr), columns=Xtr.columns); Xte_imp = pd.DataFrame(imp.transform(Xte), columns=Xte.columns)
        sc = StandardScaler(); Xtrs = pd.DataFrame(sc.fit_transform(Xtr_imp), columns=Xtr_imp.columns); Xtes = pd.DataFrame(sc.transform(Xte_imp), columns=Xte_imp.columns)
        try:
            Ktrain = qkernel.evaluate(x_vec=Xtrs.iloc[:,:num_qubits].values)
            Ktest = qkernel.evaluate(x_vec=Xtes.iloc[:,:num_qubits].values, y_vec=Xtrs.iloc[:,:num_qubits].values)
            svc_k = SVC(kernel='precomputed', class_weight='balanced', random_state=RANDOM_STATE)
            svc_k.fit(Ktrain, ytr)
            ypred = svc_k.predict(Ktest)
        except Exception as e:
            log(f'QSVC Pauli fold error k={k} fold={fold}: {e}')
            ypred = [0]*len(yte)
        acc = accuracy_score(yte, ypred); prec = precision_score(yte, ypred, zero_division=0); rec = recall_score(yte, ypred, zero_division=0); f1 = f1_score(yte, ypred, zero_division=0)
        cm = confusion_matrix(yte, ypred, labels=[0,1])
        pauli_records.append({'k':k,'fold':fold,'accuracy':acc,'precision':prec,'recall':rec,'f1':f1,'tp':int(cm[1,1]),'tn':int(cm[0,0]),'fp':int(cm[0,1]),'fn':int(cm[1,0])})
    if pauli_records:
        dfp = pd.DataFrame(pauli_records)
        per = results_cpu / f'qsvc_pauli_k_{k}_folds_per_fold.csv'
        agg = results_cpu / f'qsvc_pauli_k_{k}_folds_feature_size_results.csv'
        dfp.to_csv(per, index=False)
        pd.DataFrame([{'k':k,'model':f'qsvc_pauli_k_{k}_folds','accuracy_mean':dfp['accuracy'].mean(),'accuracy_std':dfp['accuracy'].std(),'f1_mean':dfp['f1'].mean(),'f1_std':dfp['f1'].std()}]).to_csv(agg, index=False)
        try:
            import shutil
            shutil.copy2(per, summary_out)
            shutil.copy2(agg, summary_out)
        except Exception:
            pass
    log(f'Completed QSVC Pauli for k={k}')

log('All QSVC k complete. Exiting.')
