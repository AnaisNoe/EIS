"""
================================================================================
EIS COATING CLASSIFICATION — data_1 — FEATURE-COMBINATION SEARCH PIPELINE
================================================================================

WHAT THIS SCRIPT DOES
--------------------------------------------------------------------------------
This script implements the full feature-combination search pipeline for the
"data_1" dataset in the EIS coating-degradation classification study
(ordinal target: nb_I, the number of 24h periods the coating stayed intact).

Target construction: target_nb_I (ordinal, 0..4), built from the vector
(Type_t24, Type_t48, Type_t72, Type_t96), where each coordinate is either
"I" (intact) or "D" (degraded), under the physical constraint that once a
"D" appears the coating can never revert to "I". The only valid sequences
are therefore of the form I...I D...D:
    IIII -> nb_I=4   IIID -> nb_I=3   IIDD -> nb_I=2
    IDDD -> nb_I=1   DDDD -> nb_I=0
nb_I = "how many periods the coating remained intact" -> an ordinal staging
variable, equivalent to a discretized time-to-degradation.

- Feature window: 0h -> 48h, 24h periods.
- No raw Type_* columns are used as features (they are excluded from the
  feature set; only the target depends on them).

End-to-end flow (raw CSV -> final ranked results):
    1. Load the raw concatenated EIS CSV and sanitize decimal separators.
    2. Build the data_1 feature set (24h-period aggregates over the
       0-24h and 24-48h windows) and derive the ordinal target nb_I from
       the raw Type_* columns, dropping (or flagging) any sample whose
       sequence violates the I...I D...D monotonicity constraint.
    3. Prescreen candidate features via MI + ANOVA (top-30) combined with
       the union of non-zero L1-Lasso-selected features.
    4. Run an exhaustive LOOCV search over all 2-feature and 3-feature
       combinations of the prescreened pool, for 4 linear classifiers
       (Ridge, Logistic L2, Linear SVM, Lasso/L1-Logistic), each wrapped
       in an OrdinalClassifier (cumulative binary decomposition, Frank &
       Hall, 2001) to handle the 5-class ordinal target.
    5. Extend to 4- and 5-feature combinations via beam search (beam
       width = BEAM_WIDTH) seeded from the best 3-feature combinations,
       ranked by Quadratic Weighted Kappa (QWK).
    6. Export the full ranked results (all steps, all models) to CSV and
       to a multi-sheet Excel workbook (one sheet per step), plus a
       timestamped text log of the entire run.

This is the "search" script — the one that produces the *_results_*.xlsx
report. It is NOT the validation script: the permutation test and nested
cross-validation logic are not part of this script.

IMPORTANT (Windows): if you parallelize this script with joblib, wrap the
heavy code in `if __name__ == "__main__":` (already done here). Avoid
running the script from a cloud-synced folder (e.g. OneDrive) — move the
working directory to a simple local path instead, to prevent file-locking
issues during the long search steps.

How to run:
    python pipeline_data_1.py > run_log.txt 2>&1
  (or just `python pipeline_data_1.py`; the script also writes its own
  timestamped log file under OUTPUT_DIR regardless of shell redirection)

SPECIFICATIONS / DESIGN NOTES
--------------------------------------------------------------------------------
- Feature count breakdown (45 features total before prescreening), built
  with the same feature engineering as data_0:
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

Everything you are likely to need to change (paths, dataset tag, run
parameters, raw Type column names) is in the CONFIGURATION block right
below.
================================================================================
"""

import os

# ------------------------------------------------------------------------------
# Single-thread BLAS/OpenMP: avoids oversubscription when scikit-learn's
# internal linear algebra calls would otherwise spawn their own thread pools.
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
from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.metrics import cohen_kappa_score

warnings.filterwarnings("ignore")


# ==============================================================================
# CONFIGURATION - EDIT PATHS AND PARAMETERS HERE
# ==============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# ---- INPUT ----
INPUT_CSV_PATH = str(SCRIPT_DIR / "../data/EIS_metal_concatenated_data.csv")   # raw concatenated dataset

# ---- Dataset identity ----
DATASET_TAG = "data_1"
TARGET_COL  = "target_nb_I"        # ordinal target: number of "I" periods (0..4)

# ---- Raw Type columns used to build the ordinal target ----
# WARNING: make sure these names match your CSV columns exactly.
RAW_TYPE_COLS = ["Type_t24_0", "Type_t48_0", "Type_t72_0", "Type_t96"]
N_CLASSES     = len(RAW_TYPE_COLS) + 1     # nb_I in {0,1,2,3,4} -> 5 classes

# What to do with samples whose Type_t24..t96 sequence violates the
# monotonicity constraint (I...I D...D)? True -> drop them (with a
# warning listing the affected Sample_nb). False -> keep them anyway
# (nb_I = raw count of "I", potentially inconsistent).
DROP_INVALID_SEQUENCES = True

# ---- Search parameters ----
TOP_K               = 100
PRESCREENING_TOP_N  = 30
LASSO_PRESCREENING  = True
BEAM_WIDTH          = 40
N_MAX               = 5

STOP_BEFORE_SEARCH = False

# ---- Where to write results (txt log, csv, xlsx) ----
OUTPUT_DIR   = str(SCRIPT_DIR / "../results/metal_only")
OUTPUT_NAME  = "data_1_results"
DATASET_NAME = "data_1"

# ==============================================================================
# END OF CONFIGURATION - you shouldn't need to edit below this line
# ==============================================================================


def fmt_time(ts):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


# ==============================================================================
# ORDINAL MODEL - cumulative binary decomposition (Frank & Hall, 2001)
#   For nb_I in {0,...,N_CLASSES-1}, trains N_CLASSES-1 binary classifiers
#   "nb_I >= k" (k=1..N_CLASSES-1) with the same base estimator, and
#   predicts the sum of the binary outputs (integer value in
#   {0,...,N_CLASSES-1}). Directly compatible with clone()/GridSearch
#   since it inherits from BaseEstimator/ClassifierMixin.
# ==============================================================================

class OrdinalClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, base_estimator=None, n_classes=5):
        self.base_estimator = base_estimator
        self.n_classes = n_classes

    def fit(self, X, y):
        y = np.asarray(y)
        self.classifiers_ = []
        for k in range(1, self.n_classes):
            y_bin = (y >= k).astype(int)
            if len(np.unique(y_bin)) < 2:
                # Degenerate fold (all values on the same side of threshold k):
                # fall back to a constant classifier instead of crashing.
                clf = DummyClassifier(strategy="constant", constant=int(y_bin[0]))
            else:
                clf = clone(self.base_estimator)
            clf.fit(X, y_bin)
            self.classifiers_.append(clf)
        return self

    def predict(self, X):
        preds = np.column_stack([clf.predict(X) for clf in self.classifiers_])
        return preds.sum(axis=1)


def decode_nb_I(nb_I, n_periods=4):
    """nb_I -> 'IIDD'-style string, for readability in logs/exports."""
    nb_I = int(nb_I)
    return "I" * nb_I + "D" * (n_periods - nb_I)


# ==============================================================================
# FEATURE ENGINEERING - data_1 specific
#   Aggregates the raw per-timestamp readings into two 24h-period windows
#   (0_to_24, 24_to_48), keeping every feature family (Rc, Rct, CPE_ct_T,
#   CPE_ct_P, R_0.1_EIS, etc.) and deriving Tau = Rc x CPEc_T. This mirrors
#   the feature set used for the binary target in data_0; only the target
#   construction differs here (see build_nb_I_target).
# ==============================================================================

def build_data_1_features(df_working, target_col):
    """Builds the 24h-period aggregate feature set for data_1 and attaches
    the ordinal target nb_I."""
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
        elif (hour == 24 and index == 1) or (24 < hour < 48):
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
    data_1 = df_final.copy()

    # --- Target extraction: (Type_t24, Type_t48, Type_t72, Type_t96) -> nb_I ---
    data_1[target_col], seq_str = build_nb_I_target(df_working)
    data_1["_sequence_str"] = seq_str  # purely informational, never used as a feature

    return data_1


def build_nb_I_target(df_working, raw_type_cols=None, drop_invalid=None):
    """
    Builds the ordinal target nb_I from the Type_t24/t48/t72/t96 columns.

    - Checks that every value is either "I" or "D".
    - Checks the monotonicity constraint: once "D" appears, never "I" again.
    - nb_I = number of "I" values in the sequence (0..4).
    - Invalid rows are either dropped (drop_invalid=True, default) or kept
      with a warning.

    Returns (nb_I: pd.Series, seq_str: pd.Series) aligned on the index of
    df_working (dropped invalid rows are set to NaN in both Series if
    drop_invalid=True -> to be dropna()'d downstream, see STEP B in main()).
    """
    raw_type_cols = raw_type_cols or RAW_TYPE_COLS
    drop_invalid  = DROP_INVALID_SEQUENCES if drop_invalid is None else drop_invalid

    missing = [c for c in raw_type_cols if c not in df_working.columns]
    if missing:
        raise RuntimeError(
            f"[ERROR] Missing target columns in the raw data: {missing}. "
            f"Check RAW_TYPE_COLS in the CONFIGURATION."
        )

    type_matrix = df_working[raw_type_cols].astype(str).apply(lambda s: s.str.strip().str.upper())

    invalid_values = set(type_matrix.values.ravel()) - {"I", "D"}
    if invalid_values:
        raise RuntimeError(
            f"[ERROR] Unexpected values in the Type columns (expected 'I'/'D'): {invalid_values}"
        )

    is_I = (type_matrix == "I").astype(int)          # shape (n_samples, 4)
    nb_I = is_I.sum(axis=1)

    # Monotonicity: the 0/1 sequence (is_I) must be non-increasing
    # (a prefix of I followed by a suffix of D). diff <= 0 everywhere <=> valid.
    diffs      = np.diff(is_I.values, axis=1)
    valid_mask = np.all(diffs <= 0, axis=1)

    seq_str = type_matrix.apply(lambda row: "".join(row.values), axis=1)

    n_invalid = (~valid_mask).sum()
    if n_invalid > 0:
        sample_col = "Sample_nb" if "Sample_nb" in df_working.columns else None
        print(f"\n[WARN] {n_invalid} sample(s) violate the I...I D...D monotonicity constraint:")
        for idx in np.where(~valid_mask)[0]:
            sid = df_working[sample_col].iloc[idx] if sample_col else idx
            print(f"    Sample_nb={sid}  sequence={seq_str.iloc[idx]}  (expected: prefix of I then suffix of D)")
        if drop_invalid:
            print("[WARN] -> these samples will be removed from the dataset (DROP_INVALID_SEQUENCES=True).")
            nb_I = nb_I.where(valid_mask)   # NaN on invalid rows -> dropna() downstream
        else:
            print("[WARN] -> these samples are kept as-is (DROP_INVALID_SEQUENCES=False).")

    return nb_I, seq_str


# ==============================================================================
# MAIN - everything with side effects (I/O, printing) lives here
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
        print(f"\n[INFO] {reason}")
        print("[INFO] Set STOP_BEFORE_SEARCH = False and re-run this script to launch the full search.")
        sys.stdout = _stdout_orig
        _log_file.close()
        raise SystemExit(reason)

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
        # STEP A - LOAD RAW DATA
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP A - Loading raw dataset")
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
        # STEP B - FEATURE ENGINEERING (data_1 specific)
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP B - Feature engineering (data_1)")
        print("=" * 70)

        data_1 = data.copy()
        type_vars = [col for col in data.columns if "Type" in col]
        data_1[type_vars] = data_1[type_vars].astype("category")

        df_working = data_1.copy()
        for col in df_working.columns:
            if col == "Sample_nb" or "Type" in col:
                continue
            if df_working[col].dtype in ["object", "string"]:
                df_working[col] = pd.to_numeric(
                    df_working[col].astype(str).str.replace(",", "."), errors="coerce"
                )

        data_1 = build_data_1_features(df_working, TARGET_COL)

        # Remove samples with an invalid sequence (nb_I = NaN), see build_nb_I_target
        n_before = len(data_1)
        data_1 = data_1.dropna(subset=[TARGET_COL]).copy()
        data_1[TARGET_COL] = data_1[TARGET_COL].astype(int)
        n_after = len(data_1)
        if n_after < n_before:
            print(f"[INFO] {n_before - n_after} sample(s) removed (invalid Type sequence).")

        print(f"[INFO] Feature engineering complete. Shape: {data_1.shape}")
        print(f"[INFO] Distribution of the ordinal target ({TARGET_COL}):")
        dist = data_1[TARGET_COL].value_counts().sort_index()
        for k, count in dist.items():
            print(f"    nb_I={k}  ({decode_nb_I(k)})  ->  {count} sample(s)")
        print(f"[INFO] Variables : {data_1.columns.tolist()}")

        # ----------------------------------------------------------------
        # STEP C - BUILD X / y / FEATURE MATRIX
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP C - Building feature matrix and target")
        print("=" * 70)

        target_col = TARGET_COL
        y          = data_1[target_col].values.astype(int)
        sample_ids = data_1["Sample_nb"].values

        cols_to_onehot = [col for col in data_1.columns
                          if ("Type" in col and col != target_col)]
        if "setup" in data_1.columns:
            cols_to_onehot.append("setup")

        df_features = data_1.drop(columns=[target_col]).copy()
        for extra_col in ["Sample_nb", "_sequence_str"]:
            if extra_col in df_features.columns:
                df_features = df_features.drop(columns=[extra_col])

        cat_cols = [col for col in cols_to_onehot if col in df_features.columns]
        df_num = df_features.drop(columns=cat_cols).copy()

        for col in df_num.columns:
            df_num[col] = pd.to_numeric(
                df_num[col].astype(str).str.replace(",", "."), errors="coerce"
            )

        df_all = df_num

        if cat_cols:
            df_cat = df_features[cat_cols].astype(str)
            df_cat_encoded = pd.get_dummies(df_cat, drop_first=False, dtype=float)
            df_all = pd.concat([df_num, df_cat_encoded], axis=1)

        all_features = df_all.columns.tolist()
        X_full       = df_all.values

        X_imputed = pd.DataFrame(X_full, columns=all_features).fillna(
            pd.DataFrame(X_full, columns=all_features).median()
        ).values

        print(f"[INFO] Dataset : {DATASET_TAG}  |  {len(y)} samples  |  {len(all_features)} features  |  {N_CLASSES} ordinal classes")

        # ----------------------------------------------------------------
        # MODELS - each base model is wrapped in an OrdinalClassifier
        # (cumulative binary decomposition) so the four linear classifiers
        # can be applied to the 5-class ordinal target. liblinear is used
        # for the L1 (Lasso) solver: it handles small, low-dimensional
        # problems like this one reliably and deterministically.
        # ----------------------------------------------------------------
        base_models = {
            "Ridge Classifier"        : RidgeClassifier(alpha=1.0),
            "Logistic Regression (L2)": LogisticRegression(penalty="l2", solver="lbfgs", max_iter=1000),
            "Linear SVM"              : LinearSVC(C=1.0, max_iter=2000, dual=False),
            "Lasso Equivalent (L1)"   : LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000),
        }
        models = {
            name: OrdinalClassifier(base_estimator=est, n_classes=N_CLASSES)
            for name, est in base_models.items()
        }

        loo = LeaveOneOut()

        # ----------------------------------------------------------------
        # HELPERS
        # ----------------------------------------------------------------
        def run_loocv(feature_indices, model):
            X = X_full[:, feature_indices]
            y_true_all, y_pred_all, misclassified = [], [], []
            for train_idx, test_idx in loo.split(X):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                scaler    = StandardScaler()
                X_train_s = scaler.fit_transform(X_train)
                X_test_s  = scaler.transform(X_test)
                m         = clone(model)
                m.fit(X_train_s, y_train)
                pred      = m.predict(X_test_s)[0]
                y_true_all.append(y_test[0])
                y_pred_all.append(pred)
                if pred != y_test[0]:
                    misclassified.append(str(sample_ids[test_idx[0]]))

            y_true_all = np.array(y_true_all)
            y_pred_all = np.array(y_pred_all)

            accuracy = (y_pred_all == y_true_all).mean() * 100
            mae      = float(np.abs(y_pred_all - y_true_all).mean())
            acc_pm1  = (np.abs(y_pred_all - y_true_all) <= 1).mean() * 100
            try:
                qwk = cohen_kappa_score(y_true_all, y_pred_all, weights="quadratic")
            except Exception:
                qwk = float("nan")

            return {
                "accuracy"     : accuracy,
                "mae"          : mae,
                "acc_pm1"      : acc_pm1,
                "qwk"          : qwk,
                "misclassified": misclassified,
            }

        def run_loocv_with_progress(combo_list, model, model_name, step_label):
            total     = len(combo_list)
            results   = []
            t_start   = time.time()
            t_start_s = fmt_time(t_start)
            print(f"  Start : {t_start_s}  |  {total} combinations to evaluate")

            for k, combo in enumerate(combo_list, 1):
                metrics = run_loocv(list(combo), model)
                results.append({
                    "model"  : model_name,
                    "indices": combo,
                    **metrics,
                })
                progress_bar(k, total, t_start, prefix=f"  {model_name[:12]:<12} ")

            t_end     = time.time()
            t_end_s   = fmt_time(t_end)
            duration  = time.strftime("%H:%M:%S", time.gmtime(t_end - t_start))
            print(f"  End   : {t_end_s}  |  Total duration : {duration}")
            return results

        # NOTE: ranking (TOP_K, consensus, beam search) is done on QWK
        # (quadratic weighted kappa), not on raw accuracy, because QWK
        # penalizes a "far off" error more than a "1 class away" error -
        # which makes sense for an ordinal target (degradation staging).
        def print_top(results, model_name, top_k):
            top = sorted([r for r in results if r["model"] == model_name],
                         key=lambda x: x["qwk"], reverse=True)[:top_k]
            print(f"\n--- {model_name} ---")
            for i, row in enumerate(top):
                failed = f"failed: {', '.join(row['misclassified'])}" if row["misclassified"] else "PERFECT"
                names  = [all_features[i] for i in row["indices"]]
                print(f"  #{i+1:02d}  QWK={row['qwk']:.3f}  acc={row['accuracy']:.1f}%  "
                      f"acc±1={row['acc_pm1']:.1f}%  MAE={row['mae']:.2f}  {names}  [{failed}]")

        def print_consensus(results, top_k, label):
            print(f"\n{'=' * 65}")
            print(f"CONSENSUS {label} - most frequent in top {top_k} across all models (ranked by QWK)")
            print("=" * 65)
            top_all = []
            for model_name in models:
                top = sorted([r for r in results if r["model"] == model_name],
                             key=lambda x: x["qwk"], reverse=True)[:top_k]
                top_all.extend(top)
            counter = Counter(idx for r in top_all for idx in r["indices"])
            for idx, count in counter.most_common():
                print(f"  {count:3d}/{top_k * len(models)}  {all_features[idx]}")

        # ----------------------------------------------------------------
        # STEP 1 - PRESCREENING (MI + ANOVA + Lasso, unchanged: works
        # as-is with an integer 0..4 multiclass target)
        # ----------------------------------------------------------------
        print("\n" + "=" * 65)
        print("STEP 1 - PRESCREENING (MI + ANOVA + Lasso)")
        print("=" * 65)

        le        = LabelEncoder()
        y_encoded = le.fit_transform(y)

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
            lasso = LogisticRegression(solver="saga", l1_ratio=1, max_iter=3000, C=1.0, tol=1e-3)
            lasso.fit(X_imp_scaled, y_encoded)
            coefs     = np.abs(lasso.coef_).sum(axis=0)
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
        # STEP 2 - EXHAUSTIVE N=2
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
        # STEP 3 - EXHAUSTIVE N=3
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
        # STEP 4 - BEAM SEARCH N=4 to N_MAX
        # ----------------------------------------------------------------
        print(f"\n{'=' * 65}")
        print(f"STEP 4 - Beam Search N=4 to N={N_MAX}  (beam width={BEAM_WIDTH})")
        print("=" * 65)

        all_beam_results = {}

        for model_name, model in models.items():
            print(f"\n[{model_name}]")

            beam = sorted([r for r in results_3 if r["model"] == model_name],
                          key=lambda x: x["qwk"], reverse=True)[:BEAM_WIDTH]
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

                sorted_candidates     = sorted(res, key=lambda x: x["qwk"], reverse=True)
                model_beam_results[n] = sorted_candidates
                beam                  = [set(r["indices"]) for r in sorted_candidates[:BEAM_WIDTH]]

                best       = sorted_candidates[0]
                best_names = [all_features[i] for i in best["indices"]]
                failed     = f"failed: {', '.join(best['misclassified'])}" if best["misclassified"] else "PERFECT"
                print(f"    Best N={n}: QWK={best['qwk']:.3f}  acc={best['accuracy']:.1f}%  "
                      f"acc±1={best['acc_pm1']:.1f}%  MAE={best['mae']:.2f}  {best_names}  [{failed}]")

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
                    print(f"  #{i+1:02d}  QWK={row['qwk']:.3f}  acc={row['accuracy']:.1f}%  "
                          f"acc±1={row['acc_pm1']:.1f}%  MAE={row['mae']:.2f}  {names}  [{failed}]")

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
                        "dataset"      : dataset_name,
                        "step"         : step_label,
                        "model"        : r["model"],
                        "n_features"   : len(r["indices"]),
                        "qwk"          : r["qwk"],
                        "accuracy"     : r["accuracy"],
                        "acc_pm1"      : r["acc_pm1"],
                        "mae"          : r["mae"],
                        "features"     : " | ".join(names),
                        "misclassified": ", ".join(r["misclassified"]) if r["misclassified"] else "",
                    })
            add_rows(results_2, "N=2")
            add_rows(results_3, "N=3")
            for n in range(4, N_MAX + 1):
                for model_name in models:
                    add_rows(all_beam_results[model_name][n], f"N={n}")
            return pd.DataFrame(rows).sort_values(["step", "qwk"], ascending=[True, False])

        results_df = build_results_table(DATASET_NAME)
        results_df.to_csv(_csv_path, index=False, encoding="utf-8-sig")

        try:
            with pd.ExcelWriter(_xlsx_path, engine="openpyxl") as writer:
                step_order = sorted(results_df["step"].unique(), key=lambda s: int(s.split("=")[1]))
                for step in step_order:
                    sheet_df = (
                        results_df[results_df["step"] == step]
                        .drop(columns=["step"])
                        .sort_values("qwk", ascending=False)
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