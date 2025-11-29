"""Long CV runner for SVC, QSVC (ZZ & Pauli), and Pegasos using the QML kernel environment.
Saves per-fold CSVs into results_cpu and copies summaries to a timestamped results_summary_auto_* folder.
Logs progress to run_long_cv_qml.log
"""
import os, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.feature_selection import SelectKBest, f_classif

# Quantum
try:
    from qiskit import Aer
    from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap
    from qiskit_machine_learning.kernels import QuantumKernel
    QISKIT_AVAILABLE = True
except Exception as e:
    QISKIT_AVAILABLE = False

# Pegasos (SGD fallback)
try:
    from sklearn.linear_model import SGDClassifier
    PEGASOS_APPROX_AVAILABLE = True
except Exception:
    PEGASOS_APPROX_AVAILABLE = False

root = Path(__file__).resolve().parent
results_cpu = root / 'results_cpu'
results_cpu.mkdir(exist_ok=True)
summary_out = root / ('results_summary_auto_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
summary_out.mkdir(exist_ok=True)
logf = summary_out / 'run_long_cv_qml.log'

def log(msg):
    ts = datetime.now().isoformat()
    print(f'[{ts}] {msg}')
    with open(logf, 'a', encoding='utf-8') as fh:
        fh.write(f'[{ts}] {msg}\n')

log('Starting long CV run (QML env)')
log('Qiskit available: %s' % QISKIT_AVAILABLE)
log('Pegasos (SGD) available: %s' % PEGASOS_APPROX_AVAILABLE)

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
    log('ERROR: dataset not found'); raise SystemExit(1)
log(f'Loading dataset {data_path}')
if data_path.suffix.lower() in ('.xlsx','.xls'):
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
    log(f'Beginning k={k}')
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

    # helper to save
    def save_per_fold(prefix, records):
        df = pd.DataFrame(records)
        per = results_cpu / f"{prefix}_per_fold.csv"
        agg = results_cpu / f"{prefix}_feature_size_results.csv"
        df.to_csv(per, index=False)
        agg_map = {
            'k': k,
            'model': prefix,
            'accuracy_mean': df['accuracy'].mean(), 'accuracy_std': df['accuracy'].std(),
            'f1_mean': df['f1'].mean(), 'f1_std': df['f1'].std()
        }
        pd.DataFrame([agg_map]).to_csv(agg, index=False)
        # copy to summary
        try:
            import shutil
            shutil.copy2(per, summary_out)
            shutil.copy2(agg, summary_out)
        except Exception:
            pass

    # SVC
    svc_records = []
    for fold,(ti,tei) in enumerate(skf.split(Xk,y), start=1):
        Xtr = Xk.iloc[ti].copy(); Xte = Xk.iloc[tei].copy()
        ytr = y.iloc[ti].copy(); yte = y.iloc[tei].copy()
        imp = SimpleImputer(strategy='median'); Xtr_imp = pd.DataFrame(imp.fit_transform(Xtr), columns=Xtr.columns); Xte_imp = pd.DataFrame(imp.transform(Xte), columns=Xte.columns)
        sc = StandardScaler(); Xtrs = pd.DataFrame(sc.fit_transform(Xtr_imp), columns=Xtr_imp.columns); Xtes = pd.DataFrame(sc.transform(Xte_imp), columns=Xte_imp.columns)
        try:
            Xtr_res, ytr_res = SMOTE(random_state=RANDOM_STATE).fit_resample(Xtrs, ytr)
        except Exception:
            Xtr_res, ytr_res = RandomOverSampler(random_state=RANDOM_STATE).fit_resample(Xtrs, ytr)
        clf = SVC(kernel='rbf', C=1.0, probability=True, class_weight='balanced', random_state=RANDOM_STATE)
        clf.fit(Xtr_res, ytr_res)
        ypred = clf.predict(Xtes)
        acc = accuracy_score(yte, ypred); prec = precision_score(yte, ypred, zero_division=0); rec = recall_score(yte, ypred, zero_division=0); f1 = f1_score(yte, ypred, zero_division=0)
        cm = confusion_matrix(yte, ypred, labels=[0,1])
        svc_records.append({'k':k,'fold':fold,'accuracy':acc,'precision':prec,'recall':rec,'f1':f1,'tp':int(cm[1,1]),'tn':int(cm[0,0]),'fp':int(cm[0,1]),'fn':int(cm[1,0])})
    save_per_fold(f'svc_k_{k}_folds', svc_records)
    log(f'Completed SVC for k={k}')

    # QSVC (ZZ & Pauli) if qiskit available
    if QISKIT_AVAILABLE:
        try:
            num_qubits = min(len(feats), 12)
            # ZZ
            zz_records = []
            feature_map = ZZFeatureMap(feature_dimension=num_qubits, reps=1)
            qkernel = QuantumKernel(feature_map=feature_map, quantum_instance=Aer.get_backend('statevector_simulator'))
            for fold,(ti,tei) in enumerate(skf.split(Xk,y), start=1):
                Xtr = Xk.iloc[ti].copy(); Xte = Xk.iloc[tei].copy()
                ytr = y.iloc[ti].copy(); yte = y.iloc[tei].copy()
                imp = SimpleImputer(strategy='median'); Xtr_imp = pd.DataFrame(imp.fit_transform(Xtr), columns=Xtr.columns); Xte_imp = pd.DataFrame(imp.transform(Xte), columns=Xte.columns)
                sc = StandardScaler(); Xtrs = pd.DataFrame(sc.fit_transform(Xtr_imp), columns=Xtr_imp.columns); Xtes = pd.DataFrame(sc.transform(Xte_imp), columns=Xte_imp.columns)
                try:
                    Xtr_res, ytr_res = SMOTE(random_state=RANDOM_STATE).fit_resample(Xtrs, ytr)
                except Exception:
                    Xtr_res, ytr_res = RandomOverSampler(random_state=RANDOM_STATE).fit_resample(Xtrs, ytr)
                Ktrain = qkernel.evaluate(x_vec=Xtrs.iloc[:,:num_qubits].values)
                Ktest = qkernel.evaluate(x_vec=Xtes.iloc[:,:num_qubits].values, y_vec=Xtrs.iloc[:,:num_qubits].values)
                svc_k = SVC(kernel='precomputed', class_weight='balanced', random_state=RANDOM_STATE)
                svc_k.fit(Ktrain, ytr_res)
                ypred = svc_k.predict(Ktest)
                acc = accuracy_score(yte, ypred); prec = precision_score(yte, ypred, zero_division=0); rec = recall_score(yte, ypred, zero_division=0); f1 = f1_score(yte, ypred, zero_division=0)
                cm = confusion_matrix(yte, ypred, labels=[0,1])
                zz_records.append({'k':k,'fold':fold,'accuracy':acc,'precision':prec,'recall':rec,'f1':f1,'tp':int(cm[1,1]),'tn':int(cm[0,0]),'fp':int(cm[0,1]),'fn':int(cm[1,0])})
            save_per_fold(f'qsvc_zz_k_{k}_folds', zz_records)
            log(f'Completed QSVC ZZ for k={k}')
        except Exception as e:
            log(f'QSVC ZZ error k={k}: {e}')
        try:
            # Pauli
            pauli_records = []
            num_qubits = min(len(feats), 12)
            feat_map = PauliFeatureMap(feature_dimension=num_qubits, reps=1)
            qkernel = QuantumKernel(feature_map=feat_map, quantum_instance=Aer.get_backend('statevector_simulator'))
            for fold,(ti,tei) in enumerate(skf.split(Xk,y), start=1):
                Xtr = Xk.iloc[ti].copy(); Xte = Xk.iloc[tei].copy()
                ytr = y.iloc[ti].copy(); yte = y.iloc[tei].copy()
                imp = SimpleImputer(strategy='median'); Xtr_imp = pd.DataFrame(imp.fit_transform(Xtr), columns=Xtr.columns); Xte_imp = pd.DataFrame(imp.transform(Xte), columns=Xte.columns)
                sc = StandardScaler(); Xtrs = pd.DataFrame(sc.fit_transform(Xtr_imp), columns=Xtr_imp.columns); Xtes = pd.DataFrame(sc.transform(Xte_imp), columns=Xte_imp.columns)
                try:
                    Xtr_res, ytr_res = SMOTE(random_state=RANDOM_STATE).fit_resample(Xtrs, ytr)
                except Exception:
                    Xtr_res, ytr_res = RandomOverSampler(random_state=RANDOM_STATE).fit_resample(Xtrs, ytr)
                Ktrain = qkernel.evaluate(x_vec=Xtrs.iloc[:,:num_qubits].values)
                Ktest = qkernel.evaluate(x_vec=Xtes.iloc[:,:num_qubits].values, y_vec=Xtrs.iloc[:,:num_qubits].values)
                svc_k = SVC(kernel='precomputed', class_weight='balanced', random_state=RANDOM_STATE)
                svc_k.fit(Ktrain, ytr_res)
                ypred = svc_k.predict(Ktest)
                acc = accuracy_score(yte, ypred); prec = precision_score(yte, ypred, zero_division=0); rec = recall_score(yte, ypred, zero_division=0); f1 = f1_score(yte, ypred, zero_division=0)
                cm = confusion_matrix(yte, ypred, labels=[0,1])
                pauli_records.append({'k':k,'fold':fold,'accuracy':acc,'precision':prec,'recall':rec,'f1':f1,'tp':int(cm[1,1]),'tn':int(cm[0,0]),'fp':int(cm[0,1]),'fn':int(cm[1,0])})
            save_per_fold(f'qsvc_pauli_k_{k}_folds', pauli_records)
            log(f'Completed QSVC Pauli for k={k}')
        except Exception as e:
            log(f'QSVC Pauli error k={k}: {e}')

    else:
        log('Skipping QSVC (qiskit not available)')

    # Pegasos (SGD)
    peg_records = []
    for fold,(ti,tei) in enumerate(skf.split(Xk,y), start=1):
        Xtr = Xk.iloc[ti].copy(); Xte = Xk.iloc[tei].copy()
        ytr = y.iloc[ti].copy(); yte = y.iloc[tei].copy()
        imp = SimpleImputer(strategy='median'); Xtr_imp = pd.DataFrame(imp.fit_transform(Xtr), columns=Xtr.columns); Xte_imp = pd.DataFrame(imp.transform(Xte), columns=Xte.columns)
        sc = StandardScaler(); Xtrs = pd.DataFrame(sc.fit_transform(Xtr_imp), columns=Xtr_imp.columns); Xtes = pd.DataFrame(sc.transform(Xte_imp), columns=Xte_imp.columns)
        try:
            Xtr_res, ytr_res = SMOTE(random_state=RANDOM_STATE).fit_resample(Xtrs, ytr)
        except Exception:
            Xtr_res, ytr_res = RandomOverSampler(random_state=RANDOM_STATE).fit_resample(Xtrs, ytr)
        if PEGASOS_APPROX_AVAILABLE:
            clf = SGDClassifier(loss='hinge', penalty='l2', max_iter=1000, tol=1e-3, random_state=RANDOM_STATE)
            clf.fit(Xtr_res, ytr_res)
            ypred = clf.predict(Xtes)
        else:
            clf = SVC(kernel='linear', class_weight='balanced', random_state=RANDOM_STATE)
            clf.fit(Xtr_res, ytr_res)
            ypred = clf.predict(Xtes)
        acc = accuracy_score(yte, ypred); prec = precision_score(yte, ypred, zero_division=0); rec = recall_score(yte, ypred, zero_division=0); f1 = f1_score(yte, ypred, zero_division=0)
        cm = confusion_matrix(yte, ypred, labels=[0,1])
        peg_records.append({'k':k,'fold':fold,'accuracy':acc,'precision':prec,'recall':rec,'f1':f1,'tp':int(cm[1,1]),'tn':int(cm[0,0]),'fp':int(cm[0,1]),'fn':int(cm[1,0])})
    save_per_fold(f'pegasos_k_{k}_folds', peg_records)
    log(f'Completed Pegasos for k={k}')

    log(f'Finished k={k}')

log('All k complete. Exiting.')
