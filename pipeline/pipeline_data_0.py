"""
================================================================================
EIS COATING CLASSIFICATION — data_0 — FEATURE-COMBINATION SEARCH PIPELINE
================================================================================

WHAT THIS SCRIPT DOES
--------------------------------------------------------------------------------
This script implements the full feature-combination search pipeline for the
"data_0" dataset in the EIS coating-degradation classification study
(binary target: Intact vs Defective coating at t = 96h).

End-to-end flow (raw CSV -> final ranked results):
    1. Load the raw concatenated EIS CSV and sanitize decimal separators.
    2. Build the data_0 feature set (24h-period aggregates over the
       0-24h and 24-48h windows only, no future/type-leaking features).
    3. Prescreen candidate features via MI + ANOVA (top-30) combined with
       the union of non-zero L1-Lasso-selected features.
    4. Run an exhaustive LOOCV search over all 2-feature and 3-feature
       combinations of the prescreened pool, for 4 linear classifiers
       (Ridge, Logistic L2, Linear SVM, Lasso/L1-Logistic).
    5. Extend to 4- and 5-feature combinations via beam search (beam
       width = BEAM_WIDTH) seeded from the best 3-feature combinations.
    6. Export the full ranked results (all steps, all models) to CSV and
       to a multi-sheet Excel workbook (one sheet per step), plus a
       timestamped text log of the entire run.

This is the "search" script — the one that produces the *_results_*.xlsx
report consumed downstream by the validation script (permutation test and
nested cross-validation), which is not part of this script.

SPECIFICATIONS / DESIGN NOTES
--------------------------------------------------------------------------------
- Target: target_Type_t96 (binary: coating type at hour 96, derived from
  Type_t96 in the raw data).
- Temporal scope: only the 0h -> 48h portion of the experiment is used
  (0_to_24 and 24_to_48 windows), simulating the information available
  at an early stage of the EIS experiment.
- Feature granularity: 24h-period aggregates (average + standard
  deviation) rather than raw per-timestamp readings, to keep the
  feature count manageable relative to the very small sample size
  (n = 23).
- No "Type" columns are used as features (they would leak the label
  that is only known once the full experiment has completed).
- Feature count breakdown (45 features total before prescreening):
    1  target-adjacent tuple placeholder (Type over the 4 96h periods,
       excluded from the feature matrix itself)
    --- 24h periods (x2: 0-24, 24-48) ---
    + 1 * 2   (NaCl: average only, since NaCl concentration is held
               constant within a given 24h period)
    + 8 * 2 * 2 (Rs, CPEc_T, CPEc_P, Rc, CPE_ct_T, CPE_ct_P, Rct,
               R_0.1_EIS: average + std, for each of the 2 windows)
    + 2 * 2   (Tau: average + std, for each of the 2 windows)
    + 3       (Rc: delta_intra x2 + delta_inter x1)
    + 3       (Tau: delta_intra x2 + delta_inter x1)
    = 1 + 2 + 32 + 4 + 3 + 3 = 45 features total

IMPORTANT (Windows): if you parallelize this script with joblib, wrap the
heavy code in `if __name__ == "__main__":` (already done here).

How to run:
    python pipeline_data_0.py > run_log.txt 2>&1
  (or just `python pipeline_data_0.py`; the script also writes its
  own timestamped log file under OUTPUT_DIR regardless of shell redirection)

Everything you are likely to need to change (paths, dataset tag, run
parameters) is in the CONFIGURATION block right below.
================================================================================
"""

import os

# ------------------------------------------------------------------------------
# Single-thread BLAS/OpenMP: avoids oversubscription when scikit-learn's
# internal linear algebra calls would otherwise spawn their own thread pools
# on top of the model-level loop already parallelized (or parallelizable)
# elsewhere in the pipeline.
# ------------------------------------------------------------------------------
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import re
import sys
import time
import warnings
from pathlib import Path
from datetime import datetime
from itertools import combinations
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

warnings.filterwarnings("ignore")


# ==============================================================================
# CONFIGURATION — EDIT PATHS AND PARAMETERS HERE
# ==============================================================================

# Anchor all relative paths to the location of THIS file rather than to the
# process cwd (VS Code "Run Python File", terminal, notebook... can all have
# a different cwd, which breaks classic "../..." relative paths).
SCRIPT_DIR = Path(__file__).resolve().parent

# ---- INPUT ----
INPUT_CSV_PATH = str(SCRIPT_DIR / "../data/EIS_metal_concatenated_data.csv")   # raw concatenated dataset

# ---- Dataset identity ----
DATASET_TAG = "data_0"
TARGET_COL  = "target_Type_t96"

# ---- Search parameters ----
TOP_K               = 100
PRESCREENING_TOP_N  = 30
LASSO_PRESCREENING  = True
BEAM_WIDTH          = 40
N_MAX               = 5

# Set to True to stop right after data-prep + prescreening, without running
# the (long) exhaustive/beam search steps 2-4. Set to False for the full run.
STOP_BEFORE_SEARCH = False

# ---- Where to write results (txt log, csv, xlsx) ----
OUTPUT_DIR   = str(SCRIPT_DIR / "../results/metal_only")         # base results dir
OUTPUT_NAME  = "data_0_results"              # base file name (no extension)
DATASET_NAME = "data_0"      # dataset id used inside the results table

# ==============================================================================
# END OF CONFIGURATION — you shouldn't need to edit below this line
# ==============================================================================


def fmt_time(ts):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


# ==============================================================================
# FEATURE ENGINEERING — data_0 specific
#   Aggregates the raw per-timestamp readings into two 24h-period windows
#   (0_to_24, 24_to_48):
#     - The 24_to_48 window runs from t24_1 up to and including t48_0.
#     - No feature family is excluded: Rc, Rct, CPE_ct_T, CPE_ct_P, R_0.1_EIS,
#       etc. are all kept, since the charge-transfer branch carries useful
#       information about the coating/metal interface.
#     - Tau = Rc * CPEc_T (coating branch).
#     - Delta features (intra-period and inter-period) are computed only for
#       Rc and Tau, since these two variables are the direct drivers of the
#       coating-type classification rule described in the report.
#     - Non-temporal passthrough columns: any column that doesn't match the
#       timestamped-feature naming pattern and doesn't contain "Type" is kept
#       as-is (e.g. Sample_nb).
# ==============================================================================

def build_data_0_features(df_working, target_col):
    """Feature engineering specific to data_0 (t0-t48 aggregates, 0_to_24 / 24_to_48 windows only)."""
    column_pattern = re.compile(r"^(.*)_t(\d+)(?:_(\d+))?$")

    # --- Tau computation (coating branch: Rc x CPEc_T) ---
    Rc_cols = [c for c in df_working.columns if c.startswith("Rc_t")]
    for col_rc in Rc_cols:
        match = column_pattern.search(col_rc)
        if match:
            time_id = match.group(0).replace("Rc", "")
            col_cpe = f"CPEc_T{time_id}"
            if col_cpe in df_working.columns:
                tau_name = f"Tau{time_id}"
                df_working[tau_name] = df_working[col_rc] * df_working[col_cpe]

    TIME_SLICES = ["0_to_24", "24_to_48"]

    def get_time_slice(hour, index):
        if hour < 24 or (hour == 24 and index == 0):
            return "0_to_24"
        elif (hour == 24 and index == 1) or (24 < hour <= 48):
            return "24_to_48"
        return None

    grouped_columns = defaultdict(list)
    ordered_columns = defaultdict(list)

    for col in df_working.columns:
        if col == "Sample_nb":
            continue
        match = column_pattern.search(col)
        if match:
            base_name = match.group(1)
            if "Type" in base_name:
                continue
            hour = int(match.group(2))
            index = int(match.group(3)) if match.group(3) else 0
            ts = get_time_slice(hour, index)
            if ts is None:
                continue
            grouped_columns[(base_name, ts)].append(col)
            ordered_columns[(base_name, ts)].append((hour, index, col))

    for key in ordered_columns:
        ordered_columns[key].sort(key=lambda x: (x[0], x[1]))

    aggregated_features = {}
    for (base_name, time_slice), cols in grouped_columns.items():
        subset = df_working[cols]
        if "NaCl" in base_name:
            aggregated_features[f"{base_name}_avg_{time_slice}"] = subset.iloc[:, 0]
        else:
            numeric_subset = subset.apply(pd.to_numeric, errors="coerce")
            aggregated_features[f"{base_name}_avg_{time_slice}"] = numeric_subset.mean(axis=1)
            aggregated_features[f"{base_name}_std_{time_slice}"] = numeric_subset.std(axis=1)

    DELTA_BASES = {"Rc", "Tau"}

    def get_first_col(base_name, ts):
        entries = ordered_columns.get((base_name, ts))
        return entries[0][2] if entries else None

    def get_last_col(base_name, ts):
        entries = ordered_columns.get((base_name, ts))
        return entries[-1][2] if entries else None

    eligible_bases = {base_name for (base_name, _) in grouped_columns if base_name in DELTA_BASES}

    for base_name in eligible_bases:
        for i, ts in enumerate(TIME_SLICES):
            if (base_name, ts) not in grouped_columns:
                continue
            first_col = get_first_col(base_name, ts)
            last_col = get_last_col(base_name, ts)
            if first_col and last_col and first_col != last_col:
                aggregated_features[f"{base_name}_delta_intra_{ts}"] = (
                    df_working[last_col] - df_working[first_col]
                )
            if i + 1 < len(TIME_SLICES):
                next_ts = TIME_SLICES[i + 1]
                if (base_name, next_ts) in grouped_columns:
                    last_col_current = get_last_col(base_name, ts)
                    first_col_next = get_first_col(base_name, next_ts)
                    if last_col_current and first_col_next:
                        aggregated_features[f"{base_name}_delta_inter_{ts}_to_{next_ts}"] = (
                            df_working[last_col_current] - df_working[first_col_next]
                        )

    aggregated_df = pd.DataFrame(aggregated_features, index=df_working.index)
    non_temporal_cols = [c for c in df_working.columns if not column_pattern.search(c) and "Type" not in c]
    df_final = pd.concat([df_working[non_temporal_cols], aggregated_df], axis=1)
    data_0 = df_final.copy()

    # --- Target extraction: Type_t96 -> target_Type_t96 ---
    _raw_target_col = "Type_t96"
    if _raw_target_col in df_working.columns:
        data_0[target_col] = df_working[_raw_target_col].astype("category")
    else:
        raise RuntimeError(f"[ERROR] Target column '{_raw_target_col}' not found in df_working.")

    return data_0


# ==============================================================================
# MAIN — everything with side effects (I/O, printing) lives here
# ==============================================================================

def main():
    # --------------------------------------------------------------------
    # OUTPUT PATHS + LOG REDIRECTION (Tee)
    # --------------------------------------------------------------------
    os.makedirs(f"{OUTPUT_DIR}/{OUTPUT_NAME}", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/excel", exist_ok=True)
    _timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _txt_path  = os.path.join(f"{OUTPUT_DIR}/{OUTPUT_NAME}", f"{OUTPUT_NAME}_{_timestamp}.txt")
    _csv_path  = os.path.join(f"{OUTPUT_DIR}/{OUTPUT_NAME}", f"{OUTPUT_NAME}_{_timestamp}.csv")
    _xlsx_path = os.path.join(f"{OUTPUT_DIR}/excel", f"{OUTPUT_NAME}_{_timestamp}.xlsx")

    class _Tee:
        """Duplicates everything that is written (print, etc.) to multiple streams."""
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()
        def flush(self):
            for s in self.streams:
                s.flush()

    _log_file    = open(_txt_path, "w", encoding="utf-8")
    _stdout_orig = sys.stdout
    sys.stdout   = _Tee(_stdout_orig, _log_file)

    def _clean_stop(reason):
        """Restores stdout and closes the log file cleanly before stopping."""
        print(f"\n[INFO] {reason}")
        print("[INFO] Set STOP_BEFORE_SEARCH = False and re-run this script to launch the full search.")
        sys.stdout = _stdout_orig
        _log_file.close()
        raise SystemExit(reason)

    # --------------------------------------------------------------------
    # PROGRESS BAR HELPERS
    # --------------------------------------------------------------------
    def progress_bar(current, total, start_time, bar_len=35, prefix=""):
        elapsed   = time.time() - start_time
        pct       = current / total if total > 0 else 0
        eta       = (elapsed / current * (total - current)) if current > 0 else 0
        filled    = int(bar_len * pct)
        bar       = "█" * filled + "░" * (bar_len - filled)
        eta_str   = time.strftime("%H:%M:%S", time.gmtime(eta))
        elapsed_s = time.strftime("%H:%M:%S", time.gmtime(elapsed))
        line      = f"\r{prefix}[{bar}] {current}/{total} ({pct*100:.1f}%)  elapsed={elapsed_s}  ETA={eta_str}"
        sys.stdout.write(line)
        sys.stdout.flush()
        if current == total:
            sys.stdout.write("\n")
            sys.stdout.flush()

    try:
        # ----------------------------------------------------------------
        # STEP A — LOAD RAW DATA
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP A — Loading raw dataset")
        print("=" * 70)

        data = pd.read_csv(INPUT_CSV_PATH, sep=";", header=0)
        print(f"[INFO] Raw shape: {data.shape}")

        print("[INFO] Standardizing decimal separators across the entire dataset...")
        for col in data.columns:
            if col == "Sample_nb" or "Type" in col:
                continue
            if data[col].dtype in ["object", "string"]:
                data[col] = pd.to_numeric(
                    data[col].astype(str).str.replace(",", "."), errors="coerce"
                )
        print("[INFO] Sanitization complete.")

        # ----------------------------------------------------------------
        # STEP B — FEATURE ENGINEERING (data_0 specific)
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP B — Feature engineering (data_0)")
        print("=" * 70)

        data_0 = data.copy()
        type_vars = [col for col in data.columns if "Type" in col]
        data_0[type_vars] = data_0[type_vars].astype("category")

        df_working = data_0.copy()
        for col in df_working.columns:
            if col == "Sample_nb" or "Type" in col:
                continue
            if df_working[col].dtype in ["object", "string"]:
                df_working[col] = pd.to_numeric(
                    df_working[col].astype(str).str.replace(",", "."), errors="coerce"
                )

        data_0 = build_data_0_features(df_working, TARGET_COL)
        print(f"[INFO] Feature engineering complete. Shape: {data_0.shape}")
        print(f"[INFO] Variables : {data_0.columns.tolist()}")

        # ----------------------------------------------------------------
        # STEP C — BUILD X / y / FEATURE MATRIX
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP C — Building feature matrix and target")
        print("=" * 70)

        target_col = TARGET_COL
        y          = data_0[target_col].values
        sample_ids = data_0["Sample_nb"].values

        # Binary encoding of the target, used for all evaluation metrics below
        # (sensitivity/specificity/MCC/AUC-ROC/AUC-PR all need a numeric 0/1
        # target with a well-defined "positive" class = label 1).
        le_target = LabelEncoder()
        y_encoded = le_target.fit_transform(y)
        _pos_class_name = le_target.classes_[-1] if len(le_target.classes_) > 1 else le_target.classes_[0]
        print(f"[INFO] Target classes : {list(le_target.classes_)}  "
              f"(encoded as {list(range(len(le_target.classes_)))})")
        print(f"[INFO] Positive class (label=1) used for sensitivity/specificity/AUC-ROC/AUC-PR : "
              f"'{_pos_class_name}'")

        # Categorical columns to encode: combined "Type" + "setup"
        # (target_col is also excluded from the features)
        cols_to_onehot = [col for col in data_0.columns
                          if ("Type" in col and col != target_col)]
        if "setup" in data_0.columns:
            cols_to_onehot.append("setup")

        df_features = data_0.drop(columns=[target_col]).copy()
        if "Sample_nb" in df_features.columns:
            df_features = df_features.drop(columns=["Sample_nb"])

        cat_cols = [col for col in cols_to_onehot if col in df_features.columns]
        df_num = df_features.drop(columns=cat_cols).copy()

        for col in df_num.columns:
            df_num[col] = pd.to_numeric(
                df_num[col].astype(str).str.replace(",", "."), errors="coerce"
            )

        df_all = df_num  # 100% numeric starting base

        if cat_cols:
            df_cat = df_features[cat_cols].astype(str)
            df_cat_encoded = pd.get_dummies(df_cat, drop_first=False, dtype=float)
            df_all = pd.concat([df_num, df_cat_encoded], axis=1)

        all_features = df_all.columns.tolist()
        X_full       = df_all.values

        X_imputed = pd.DataFrame(X_full, columns=all_features).fillna(
            pd.DataFrame(X_full, columns=all_features).median()
        ).values

        print(f"[INFO] Dataset : {DATASET_TAG}  |  {len(y)} samples  |  {len(all_features)} features")

        # ----------------------------------------------------------------
        # MODELS — four linear classifiers, evaluated identically via LOOCV.
        # liblinear is used for the L1 (Lasso) solver: it handles small,
        # low-dimensional problems like this one reliably and deterministically.
        # ----------------------------------------------------------------
        models = {
            "Ridge Classifier"        : RidgeClassifier(alpha=1.0),
            "Logistic Regression (L2)": LogisticRegression(penalty="l2", solver="lbfgs", max_iter=1000),
            "Linear SVM"              : LinearSVC(C=1.0, max_iter=2000, dual=False),
            "Lasso Equivalent (L1)"   : LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000),
        }

        loo = LeaveOneOut()

        # ----------------------------------------------------------------
        # HELPERS
        # ----------------------------------------------------------------
        def compute_metrics(y_true, y_pred, y_score):
            """Computes the full evaluation metrics suite for one LOOCV run
            (pooled predictions across all folds).

            Ranking metric = MCC (Matthews Correlation Coefficient): the single
            most robust summary statistic for imbalanced binary classification,
            since it accounts for all four confusion-matrix cells (TP/TN/FP/FN)
            simultaneously and is not inflated by majority-class predictions
            the way plain accuracy can be.
            """
            y_true  = np.asarray(y_true)
            y_pred  = np.asarray(y_pred)
            y_score = np.asarray(y_score, dtype=float)

            acc     = accuracy_score(y_true, y_pred) * 100
            bal_acc = balanced_accuracy_score(y_true, y_pred) * 100
            mcc     = matthews_corrcoef(y_true, y_pred)

            # Confusion matrix forced to labels=[0, 1] so tn/fp/fn/tp are always
            # well-defined even if one class is absent from y_pred for this combo.
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan  # recall, positive class (1)
            specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan  # recall, negative class (0)

            # AUC-ROC / AUC-PR needs both classes represented in y_true, which is
            # guaranteed here since y_true pools every LOOCV fold (both classes
            # are present in the full dataset). Guarded anyway for robustness.
            try:
                auc_roc = roc_auc_score(y_true, y_score)
            except ValueError:
                auc_roc = np.nan
            try:
                auc_pr = average_precision_score(y_true, y_score)
            except ValueError:
                auc_pr = np.nan

            return {
                "accuracy"          : acc,
                "balanced_accuracy" : bal_acc,
                "sensitivity"       : sensitivity,
                "specificity"       : specificity,
                "mcc"               : mcc,
                "auc_roc"           : auc_roc,
                "auc_pr"            : auc_pr,
            }

        def run_loocv(feature_indices, model):
            X = X_full[:, feature_indices]
            y_true_all, y_pred_all, y_score_all, misclassified = [], [], [], []
            for train_idx, test_idx in loo.split(X):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
                scaler    = StandardScaler()
                X_train_s = scaler.fit_transform(X_train)
                X_test_s  = scaler.transform(X_test)
                m         = clone(model)
                m.fit(X_train_s, y_train)
                pred      = m.predict(X_test_s)[0]

                # Continuous score for AUC-ROC / AUC-PR (higher = more "positive",
                # i.e. class 1). Ridge/SVM/LogReg all expose decision_function;
                # predict_proba is used as a fallback for any other model type.
                if hasattr(m, "decision_function"):
                    score = m.decision_function(X_test_s)[0]
                elif hasattr(m, "predict_proba"):
                    score = m.predict_proba(X_test_s)[0, 1]
                else:
                    score = float(pred)

                y_true_all.append(y_test[0])
                y_pred_all.append(pred)
                y_score_all.append(score)
                if pred != y_test[0]:
                    misclassified.append(str(sample_ids[test_idx[0]]))

            metrics = compute_metrics(y_true_all, y_pred_all, y_score_all)
            return metrics, misclassified

        def fmt_metrics(row):
            """Compact one-line rendering of the metrics suite for log printing."""
            def s(v, spec):
                return "NA" if (isinstance(v, float) and np.isnan(v)) else format(v, spec)
            return (f"MCC={s(row['mcc'], '.3f')}  "
                    f"BalAcc={s(row['balanced_accuracy'], '.1f')}%  "
                    f"Sens={s(row['sensitivity'], '.2f')}  "
                    f"Spec={s(row['specificity'], '.2f')}  "
                    f"AUC-ROC={s(row['auc_roc'], '.3f')}  "
                    f"AUC-PR={s(row['auc_pr'], '.3f')}  "
                    f"Acc={s(row['accuracy'], '.1f')}%")

        def run_loocv_with_progress(combo_list, model, model_name, step_label):
            total     = len(combo_list)
            results   = []
            t_start   = time.time()
            t_start_s = fmt_time(t_start)
            print(f"  Start : {t_start_s}  |  {total} combinations to evaluate")

            for k, combo in enumerate(combo_list, 1):
                metrics, missed = run_loocv(list(combo), model)
                row = {
                    "model"        : model_name,
                    "indices"      : combo,
                    "misclassified": missed,
                }
                row.update(metrics)
                results.append(row)
                progress_bar(k, total, t_start, prefix=f"  {model_name[:12]:<12} ")

            t_end     = time.time()
            t_end_s   = fmt_time(t_end)
            duration  = time.strftime("%H:%M:%S", time.gmtime(t_end - t_start))
            print(f"  End   : {t_end_s}  |  Total duration : {duration}")
            return results

        def print_top(results, model_name, top_k):
            # Ranking = MCC (most robust single summary for imbalanced binary
            # classification). Ties broken by balanced accuracy, then accuracy.
            top = sorted([r for r in results if r["model"] == model_name],
                         key=lambda x: (x["mcc"], x["balanced_accuracy"], x["accuracy"]),
                         reverse=True)[:top_k]
            print(f"\n--- {model_name} ---")
            for i, row in enumerate(top):
                failed = f"failed: {', '.join(row['misclassified'])}" if row["misclassified"] else "PERFECT"
                names  = [all_features[i] for i in row["indices"]]
                print(f"  #{i+1:02d}  {fmt_metrics(row)}  {names}  [{failed}]")

        def print_consensus(results, top_k, label):
            print(f"\n{'=' * 65}")
            print(f"CONSENSUS {label} - most frequent in top {top_k} across all models (ranked by MCC)")
            print("=" * 65)
            top_all = []
            for model_name in models:
                top = sorted([r for r in results if r["model"] == model_name],
                             key=lambda x: (x["mcc"], x["balanced_accuracy"], x["accuracy"]),
                             reverse=True)[:top_k]
                top_all.extend(top)
            counter = Counter(idx for r in top_all for idx in r["indices"])
            for idx, count in counter.most_common():
                print(f"  {count:3d}/{top_k * len(models)}  {all_features[idx]}")

        # ----------------------------------------------------------------
        # STEP 1 — PRESCREENING
        # ----------------------------------------------------------------
        print("\n" + "=" * 65)
        print("STEP 1 - PRESCREENING (MI + ANOVA + Lasso)")
        print("=" * 65)

        mi_scores   = mutual_info_classif(X_imputed, y_encoded, random_state=42)
        f_scores, _ = f_classif(X_imputed, y_encoded)
        f_scores    = np.nan_to_num(f_scores)

        mi_norm  = mi_scores / (mi_scores.max() + 1e-10)
        f_norm   = f_scores  / (f_scores.max()  + 1e-10)
        combined = mi_norm + f_norm

        ranked_indices = np.argsort(combined)[::-1]
        mi_anova_idx   = ranked_indices[:PRESCREENING_TOP_N].tolist()

        print(f"\nTop {PRESCREENING_TOP_N} features - MI + ANOVA combined score:")
        for rank, idx in enumerate(mi_anova_idx):
            print(f"  #{rank+1:02d}  score={combined[idx]:.4f}  {all_features[idx]}")

        lasso_idx = []
        if LASSO_PRESCREENING:
            print(f"\nLasso prescreening...")
            scaler_pre   = StandardScaler()
            X_imp_scaled = scaler_pre.fit_transform(X_imputed)
            lasso_pre    = LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000, C=1.0)
            lasso_pre.fit(X_imp_scaled, y_encoded)
            coefs     = np.abs(lasso_pre.coef_).sum(axis=0)
            lasso_idx = [i for i, c in enumerate(coefs) if c > 0]
            print(f"  -> {len(lasso_idx)} non-zero Lasso features: {[all_features[i] for i in lasso_idx]}")

        selected_idx   = list(dict.fromkeys(mi_anova_idx + [i for i in lasso_idx if i not in mi_anova_idx]))
        selected_names = [all_features[i] for i in selected_idx]

        print(f"\nFinal pool - {len(selected_idx)} features (MI+ANOVA U Lasso):")
        for rank, idx in enumerate(selected_idx):
            source = []
            if idx in mi_anova_idx: source.append("MI+ANOVA")
            if idx in lasso_idx:    source.append("Lasso")
            print(f"  #{rank+1:02d}  [{' + '.join(source)}]  {all_features[idx]}")

        if STOP_BEFORE_SEARCH:
            _clean_stop(
                "STOP_BEFORE_SEARCH=True - data prep + prescreening done. "
                "Stopping before STEP 2 (exhaustive/beam search)."
            )

        # ----------------------------------------------------------------
        # STEP 2 — EXHAUSTIVE N=2
        # ----------------------------------------------------------------
        combos_2 = list(combinations(selected_idx, 2))
        print(f"\n{'=' * 65}")
        print(f"STEP 2 - Exhaustive N=2  -  {len(combos_2)} combinations")
        print("=" * 65)

        results_2 = []
        for model_name, model in models.items():
            print(f"\n[{model_name}]")
            res = run_loocv_with_progress(combos_2, model, model_name, step_label="N=2")
            results_2.extend(res)

        print(f"\nTOP {TOP_K} - N=2")
        for model_name in models:
            print_top(results_2, model_name, TOP_K)
        print_consensus(results_2, TOP_K, "N=2")

        # ----------------------------------------------------------------
        # STEP 3 — EXHAUSTIVE N=3
        # ----------------------------------------------------------------
        combos_3 = list(combinations(selected_idx, 3))
        print(f"\n{'=' * 65}")
        print(f"STEP 3 - Exhaustive N=3  -  {len(combos_3)} combinations")
        print("=" * 65)

        results_3 = []
        for model_name, model in models.items():
            print(f"\n[{model_name}]")
            res = run_loocv_with_progress(combos_3, model, model_name, step_label="N=3")
            results_3.extend(res)

        print(f"\nTOP {TOP_K} - N=3")
        for model_name in models:
            print_top(results_3, model_name, TOP_K)
        print_consensus(results_3, TOP_K, "N=3")

        # ----------------------------------------------------------------
        # STEP 4 — BEAM SEARCH N=4 to N_MAX
        # ----------------------------------------------------------------
        print(f"\n{'=' * 65}")
        print(f"STEP 4 - Beam Search N=4 to N={N_MAX}  (beam width={BEAM_WIDTH})")
        print("=" * 65)

        all_beam_results = {}

        for model_name, model in models.items():
            print(f"\n[{model_name}]")

            beam = sorted([r for r in results_3 if r["model"] == model_name],
                          key=lambda x: (x["mcc"], x["balanced_accuracy"], x["accuracy"]),
                          reverse=True)[:BEAM_WIDTH]
            beam = [set(r["indices"]) for r in beam]

            model_beam_results = {}

            for n in range(4, N_MAX + 1):
                candidate_keys = {}
                for current_set in beam:
                    for idx in selected_idx:
                        if idx not in current_set:
                            key = frozenset(current_set | {idx})
                            if key not in candidate_keys:
                                candidate_keys[key] = tuple(sorted(key))

                combo_list_beam = list(candidate_keys.values())
                print(f"\n  N={n} - {len(beam)} beams -> {len(combo_list_beam)} unique candidates")

                res = run_loocv_with_progress(combo_list_beam, model, model_name, step_label=f"N={n}")

                sorted_candidates     = sorted(res, key=lambda x: (x["mcc"], x["balanced_accuracy"], x["accuracy"]),
                                                reverse=True)
                model_beam_results[n] = sorted_candidates
                beam                  = [set(r["indices"]) for r in sorted_candidates[:BEAM_WIDTH]]

                best       = sorted_candidates[0]
                best_names = [all_features[i] for i in best["indices"]]
                failed     = f"failed: {', '.join(best['misclassified'])}" if best["misclassified"] else "PERFECT"
                print(f"    Best N={n}: {fmt_metrics(best)}  {best_names}  [{failed}]")

            all_beam_results[model_name] = model_beam_results

        for n in range(4, N_MAX + 1):
            print(f"\nTOP {TOP_K} - N={n} (Beam Search)")
            beam_results_n = []
            for model_name in models:
                top = all_beam_results[model_name][n][:TOP_K]
                beam_results_n.extend(top)
                print(f"\n--- {model_name} ---")
                for i, row in enumerate(top):
                    failed = f"failed: {', '.join(row['misclassified'])}" if row["misclassified"] else "PERFECT"
                    names  = [all_features[j] for j in row["indices"]]
                    print(f"  #{i+1:02d}  {fmt_metrics(row)}  {names}  [{failed}]")

            print(f"\n{'=' * 65}")
            print(f"CONSENSUS N={n}")
            print("=" * 65)
            counter = Counter(idx for r in beam_results_n for idx in r["indices"])
            for idx, count in counter.most_common():
                print(f"  {count:3d}/{TOP_K * len(models)}  {all_features[idx]}")

        print(f"\n{'=' * 65}")
        print("[INFO] Pipeline complete.")
        print("=" * 65)

        # ----------------------------------------------------------------
        # SAVING RESULTS (CSV + Excel)
        # ----------------------------------------------------------------
        def build_results_table(dataset_name):
            rows = []
            def add_rows(results, step_label):
                for r in results:
                    names = [all_features[i] for i in r["indices"]]
                    rows.append({
                        "dataset"           : dataset_name,
                        "step"              : step_label,
                        "model"             : r["model"],
                        "n_features"        : len(r["indices"]),
                        # Ranking metric (see fmt_metrics/print_top): MCC is the
                        # single most robust summary for imbalanced binary
                        # classification, so it is listed first among metrics.
                        "mcc"               : r["mcc"],
                        "balanced_accuracy" : r["balanced_accuracy"],
                        "sensitivity"       : r["sensitivity"],
                        "specificity"       : r["specificity"],
                        "auc_roc"           : r["auc_roc"],
                        "auc_pr"            : r["auc_pr"],
                        "accuracy"          : r["accuracy"],
                        "features"          : " | ".join(names),
                        "misclassified"     : ", ".join(r["misclassified"]) if r["misclassified"] else "",
                    })
            add_rows(results_2, "N=2")
            add_rows(results_3, "N=3")
            for n in range(4, N_MAX + 1):
                for model_name in models:
                    add_rows(all_beam_results[model_name][n], f"N={n}")
            # Final ranking: MCC first (reference metric for imbalanced binary
            # classification), then balanced accuracy and accuracy as tie-breakers.
            return pd.DataFrame(rows).sort_values(
                ["step", "mcc", "balanced_accuracy", "accuracy"],
                ascending=[True, False, False, False],
            )

        results_df = build_results_table(DATASET_NAME)
        results_df.to_csv(_csv_path, index=False, encoding="utf-8-sig")

        try:
            with pd.ExcelWriter(_xlsx_path, engine="openpyxl") as writer:
                step_order = sorted(results_df["step"].unique(), key=lambda s: int(s.split("=")[1]))
                for step in step_order:
                    sheet_df = (
                        results_df[results_df["step"] == step]
                        .drop(columns=["step"])
                        .sort_values(["mcc", "balanced_accuracy", "accuracy"], ascending=False)
                    )
                    sheet_df.to_excel(writer, sheet_name=step, index=False)
            print(f"[INFO] Excel results ({len(step_order)} sheets, one per step) : {_xlsx_path}")
        except Exception as e:
            print(f"[WARN] Excel export failed ({e}) - only the CSV was generated.")

        print(f"[INFO] Full text log     : {_txt_path}")
        print(f"[INFO] CSV results       : {_csv_path}")

    finally:
        sys.stdout = _stdout_orig
        _log_file.close()


if __name__ == "__main__":
    main()