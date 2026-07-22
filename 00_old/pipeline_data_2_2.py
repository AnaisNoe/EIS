"""
================================================================================
CLAUDE STRATEGY — data_2_2 (target: target_Type_t96) — FULL PIPELINE
Standalone script: raw CSV -> feature engineering (data_2_2) -> prescreening
-> exhaustive search (N=2, N=3) -> beam search (N=4, N=5) -> CSV/Excel export.

This is the "search" script (the one that produces the *_results_*.xlsx
report later read by validate_data_2_2.py as the reference `real_best_acc`).
It is NOT the validation script (no permutation test, no nested CV here —
that lives in validate_data_2_2.py).

--------------------------------------------------------------------------------
SOLVER HARMONIZATION (matches the fix already applied to the data_3_1 family)
--------------------------------------------------------------------------------
The original data_2_2 CLAUDE_STRATEGY cell used:
    "Lasso Equivalent (L1)" : LogisticRegression(penalty="l1", solver="saga", ...)
    lasso_pre (prescreening): LogisticRegression(penalty="l1", solver="saga", ...)

validate_data_2_2.py (your validation script) already uses solver="liblinear"
everywhere instead. This script applies the SAME fix here, so that the
search script and the validation script for data_2_2 finally use the exact
same solver everywhere too — mirroring what was done for data_3_1:
  - This search script and validate_data_2_2.py now use the exact same
    solver everywhere -> the real_best_accuracy this script produces and the
    nested_cv_accuracy / permutation p-value produced by validate_data_2_2.py
    are comparable (no more solver mismatch confounding the selection-bias
    gap).
  - liblinear (coordinate descent, deterministic) is generally more stable
    than saga (stochastic gradient) on small samples like n=23, where saga
    can fail to fully converge even with max_iter=2000.
  - This makes all 6 pipelines in the family (data_0, data_0_1, data_1,
    data_2, data_2_1, data_2_2, data_3, data_3_1, ...) consistent with the
    same solver choice end to end.

Why a standalone script (vs. the original Jupyter cell):
  Long runs (beam search over PRESCREENING_TOP_N=30 features, BEAM_WIDTH=40,
  N_MAX=5) can take a long time and very verbose cell output in VS Code/
  Jupyter can crash the notebook webview even though the computation itself
  succeeds. Running this as a plain .py script from a terminal removes that
  risk entirely.

IMPORTANT (Windows): if you ever parallelize this script with joblib, wrap
the heavy code in `if __name__ == "__main__":` per the multiprocessing
guard used in validate_data_2_2.py. As shipped, this script is a direct,
sequential port of your original CLAUDE_STRATEGY cell (no joblib), so this
guard is not strictly required, but the __main__ guard is kept anyway for
safety and consistency with the rest of your pipeline family.

How to run:
    python claude_strategy_data_2_2.py > run_log.txt 2>&1
  (or just `python claude_strategy_data_2_2.py`; the script also writes its
  own timestamped log file under OUTPUT_DIR regardless of shell redirection)

Everything you are likely to need to change (paths, dataset tag, run
parameters) is in the CONFIGURATION block right below.
================================================================================
"""

import os

# ------------------------------------------------------------------------------
# Single-thread BLAS/OpenMP, consistent with the rest of your pipeline family
# (harmless here since this script is sequential, but keeps behavior uniform
# if you later add joblib parallelization to this script too).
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

warnings.filterwarnings("ignore")


# ==============================================================================
# CONFIGURATION — EDIT PATHS AND PARAMETERS HERE
# ==============================================================================

# ---- INPUT ----
INPUT_CSV_PATH = "../data/EIS_metal_concatenated_data.csv"   # raw concatenated dataset

# ---- Dataset identity ----
DATASET_TAG = "data_2_2"
TARGET_COL  = "target_Type_t96"

# ---- Search parameters (same as your original CLAUDE_STRATEGY cell) ----
TOP_K               = 100
PRESCREENING_TOP_N  = 30
LASSO_PRESCREENING  = True
BEAM_WIDTH          = 40
N_MAX               = 5

# Set to True to stop right after data-prep + prescreening, without running
# the (long) exhaustive/beam search steps 2-4. Set to False for the full run.
STOP_BEFORE_SEARCH = False

# ---- Where to write results (txt log, csv, xlsx) ----
OUTPUT_DIR   = "../results/metal_only"         # base results dir
OUTPUT_NAME  = "data_2_2_results"              # base file name (no extension)
DATASET_NAME = "data_2_2"                      # dataset id used inside the results table

# ==============================================================================
# END OF CONFIGURATION — you shouldn't need to edit below this line
# ==============================================================================


def fmt_time(ts):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


# ==============================================================================
# FEATURE ENGINEERING — data_2_2 specific
#   Reproduces exactly the pipeline from validate_data_2_2.py:
#     - t0-t45 aggregates, 2 windows (0_to_24, 24_to_48) — SAME as data_3_1.
#     - PLUS an extra 48h-window block (0_to_48) that data_3_1 does NOT have,
#       excluding NaCl/Type/Rs from that block.
#     - NO charge-transfer exclusion here: Rct, CPE_ct_T, CPE_ct_P are kept
#       (unlike data_3_1, which drops the charge-transfer branch entirely).
#     - Tau = Rc * CPEc_T (coating branch), same as data_3_1.
#     - Delta features (intra + inter period) only for Rc and Tau.
#     - Non-temporal passthrough columns: anything not matching the temporal
#       pattern and not containing "Type" (broader than data_3_1, which only
#       keeps Sample_nb).
# ==============================================================================

def build_data_2_2_features(df_working, target_col):
    """Feature engineering specific to data_2_2 (t0-t45 aggregates + 48h aggregates)."""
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
    data_2_2 = df_final.copy()

    # --- Features over 48h period (t0-t45) — extra block, NOT present in data_3_1 ---
    TIME_SLICES_48H = ["0_to_48"]
    EXCLUDED_BASES_48H = {"NaCl", "Type", "Rs"}

    def get_time_slice_48h(hour, index):
        if hour < 48:
            return "0_to_48"
        return None

    grouped_columns_48h = defaultdict(list)
    ordered_columns_48h = defaultdict(list)

    for col in df_working.columns:
        if col == "Sample_nb":
            continue
        match = column_pattern.search(col)
        if match:
            base_name = match.group(1)
            if base_name in EXCLUDED_BASES_48H or "Type" in base_name:
                continue
            hour = int(match.group(2))
            index = int(match.group(3)) if match.group(3) else 0
            ts = get_time_slice_48h(hour, index)
            if ts is None:
                continue
            grouped_columns_48h[(base_name, ts)].append(col)
            ordered_columns_48h[(base_name, ts)].append((hour, index, col))

    for key in ordered_columns_48h:
        ordered_columns_48h[key].sort(key=lambda x: (x[0], x[1]))

    aggregated_features_48h = {}
    for (base_name, time_slice), cols in grouped_columns_48h.items():
        numeric_subset = df_working[cols].apply(pd.to_numeric, errors="coerce")
        aggregated_features_48h[f"{base_name}_avg_{time_slice}"] = numeric_subset.mean(axis=1)
        aggregated_features_48h[f"{base_name}_std_{time_slice}"] = numeric_subset.std(axis=1)

    def get_first_col_48h(base_name, ts):
        entries = ordered_columns_48h.get((base_name, ts))
        return entries[0][2] if entries else None

    def get_last_col_48h(base_name, ts):
        entries = ordered_columns_48h.get((base_name, ts))
        return entries[-1][2] if entries else None

    eligible_bases_48h = {base_name for (base_name, _) in grouped_columns_48h if base_name in DELTA_BASES}

    for base_name in eligible_bases_48h:
        for i, ts in enumerate(TIME_SLICES_48H):
            if (base_name, ts) not in grouped_columns_48h:
                continue
            first_col = get_first_col_48h(base_name, ts)
            last_col = get_last_col_48h(base_name, ts)
            if first_col and last_col and first_col != last_col:
                aggregated_features_48h[f"{base_name}_delta_intra_{ts}"] = (
                    df_working[last_col] - df_working[first_col]
                )

    data_2_2 = pd.concat([data_2_2, pd.DataFrame(aggregated_features_48h, index=data_2_2.index)], axis=1)

    # --- Target extraction: Type_t96 -> target_Type_t96 ---
    _raw_target_col = "Type_t96"
    if _raw_target_col in df_working.columns:
        data_2_2[target_col] = df_working[_raw_target_col].astype("category")
    else:
        raise RuntimeError(f"[ERROR] Target column '{_raw_target_col}' not found in df_working.")

    return data_2_2


# ==============================================================================
# MAIN — everything with side effects (I/O, printing) lives here
# ==============================================================================

def main():
    # --------------------------------------------------------------------
    # OUTPUT PATHS + LOG REDIRECTION (Tee) — same layout as your original cell
    # --------------------------------------------------------------------
    os.makedirs(f"{OUTPUT_DIR}/{OUTPUT_NAME}", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/excel", exist_ok=True)
    _timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _txt_path  = os.path.join(f"{OUTPUT_DIR}/{OUTPUT_NAME}", f"{OUTPUT_NAME}_{_timestamp}.txt")
    _csv_path  = os.path.join(f"{OUTPUT_DIR}/{OUTPUT_NAME}", f"{OUTPUT_NAME}_{_timestamp}.csv")
    _xlsx_path = os.path.join(f"{OUTPUT_DIR}/excel", f"{OUTPUT_NAME}_{_timestamp}.xlsx")

    class _Tee:
        """Duplique tout ce qui est ecrit (print, etc.) vers plusieurs flux."""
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
        # STEP B — FEATURE ENGINEERING (data_2_2 specific)
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP B — Feature engineering (data_2_2)")
        print("=" * 70)

        data_2_2 = data.copy()
        type_vars = [col for col in data.columns if "Type" in col]
        data_2_2[type_vars] = data_2_2[type_vars].astype("category")

        df_working = data_2_2.copy()
        for col in df_working.columns:
            if col == "Sample_nb" or "Type" in col:
                continue
            if df_working[col].dtype in ["object", "string"]:
                df_working[col] = pd.to_numeric(
                    df_working[col].astype(str).str.replace(",", "."), errors="coerce"
                )

        data_2_2 = build_data_2_2_features(df_working, TARGET_COL)
        print(f"[INFO] Feature engineering complete. Shape: {data_2_2.shape}")
        print(f"[INFO] Variables : {data_2_2.columns.tolist()}")

        # ----------------------------------------------------------------
        # STEP C — BUILD X / y / FEATURE MATRIX
        #          (identical structure to your original CLAUDE_STRATEGY cell)
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP C — Building feature matrix and target")
        print("=" * 70)

        target_col = TARGET_COL
        y          = data_2_2[target_col].values
        sample_ids = data_2_2["Sample_nb"].values

        # Colonnes categorielles a encoder : "Type" combine + "setup"
        # (on exclut aussi target_col des features)
        cols_to_onehot = [col for col in data_2_2.columns
                          if ("Type" in col and col != target_col)]
        if "setup" in data_2_2.columns:
            cols_to_onehot.append("setup")

        df_features = data_2_2.drop(columns=[target_col]).copy()
        if "Sample_nb" in df_features.columns:
            df_features = df_features.drop(columns=["Sample_nb"])

        cat_cols = [col for col in cols_to_onehot if col in df_features.columns]
        df_num = df_features.drop(columns=cat_cols).copy()

        for col in df_num.columns:
            df_num[col] = pd.to_numeric(
                df_num[col].astype(str).str.replace(",", "."), errors="coerce"
            )

        df_all = df_num  # Base de depart 100% numerique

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
        # MODELS — solver harmonization applied here (saga -> liblinear),
        # matching what validate_data_2_2.py and the data_3_1 family already use.
        # ----------------------------------------------------------------
        models = {
            "Ridge Classifier"        : RidgeClassifier(alpha=1.0),
            "Logistic Regression (L2)": LogisticRegression(penalty="l2", solver="lbfgs", max_iter=1000),
            "Linear SVM"              : LinearSVC(C=1.0, max_iter=2000, dual=False),
            # FIX: solver="saga" -> solver="liblinear", to match
            # validate_data_2_2.py and the data_3_1 family. liblinear is
            # deterministic coordinate descent and converges more reliably
            # than saga's stochastic gradient on a small sample (n=23).
            "Lasso Equivalent (L1)"   : LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000),
        }

        loo = LeaveOneOut()

        # ----------------------------------------------------------------
        # HELPERS (identical logic to your original cell)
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
            acc = sum(p == a for p, a in zip(y_pred_all, y_true_all)) / len(y) * 100
            return acc, misclassified

        def run_loocv_with_progress(combo_list, model, model_name, step_label):
            total     = len(combo_list)
            results   = []
            t_start   = time.time()
            t_start_s = fmt_time(t_start)
            print(f"  Debut : {t_start_s}  |  {total} combinaisons a evaluer")

            for k, combo in enumerate(combo_list, 1):
                acc, missed = run_loocv(list(combo), model)
                results.append({
                    "model"        : model_name,
                    "indices"      : combo,
                    "accuracy"     : acc,
                    "misclassified": missed,
                })
                progress_bar(k, total, t_start, prefix=f"  {model_name[:12]:<12} ")

            t_end     = time.time()
            t_end_s   = fmt_time(t_end)
            duration  = time.strftime("%H:%M:%S", time.gmtime(t_end - t_start))
            print(f"  Fin   : {t_end_s}  |  Duree totale : {duration}")
            return results

        def print_top(results, model_name, top_k):
            top = sorted([r for r in results if r["model"] == model_name],
                         key=lambda x: x["accuracy"], reverse=True)[:top_k]
            print(f"\n--- {model_name} ---")
            for i, row in enumerate(top):
                failed = f"failed: {', '.join(row['misclassified'])}" if row["misclassified"] else "PERFECT"
                names  = [all_features[i] for i in row["indices"]]
                print(f"  #{i+1:02d}  {row['accuracy']:.1f}%  {names}  [{failed}]")

        def print_consensus(results, top_k, label):
            print(f"\n{'=' * 65}")
            print(f"CONSENSUS {label} - most frequent in top {top_k} across all models")
            print("=" * 65)
            top_all = []
            for model_name in models:
                top = sorted([r for r in results if r["model"] == model_name],
                             key=lambda x: x["accuracy"], reverse=True)[:top_k]
                top_all.extend(top)
            counter = Counter(idx for r in top_all for idx in r["indices"])
            for idx, count in counter.most_common():
                print(f"  {count:3d}/{top_k * len(models)}  {all_features[idx]}")

        # ----------------------------------------------------------------
        # STEP 1 — PRESCREENING (solver harmonization applied here too)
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
            # FIX: solver="saga" -> solver="liblinear"
            lasso_pre    = LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000, C=1.0)
            lasso_pre.fit(X_imp_scaled, y_encoded)
            coefs     = np.abs(lasso_pre.coef_).sum(axis=0)
            lasso_idx = [i for i, c in enumerate(coefs) if c > 0]
            print(f"  -> {len(lasso_idx)} non-zero Lasso features: {[all_features[i] for i in lasso_idx]}")

        selected_idx   = list(dict.fromkeys(mi_anova_idx + [i for i in lasso_idx if i not in mi_anova_idx]))
        selected_names = [all_features[i] for i in selected_idx]

        print(f"\nPool final - {len(selected_idx)} features (MI+ANOVA U Lasso):")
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
        print(f"STEP 2 - Exhaustive N=2  -  {len(combos_2)} combinaisons")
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
        print(f"STEP 3 - Exhaustive N=3  -  {len(combos_3)} combinaisons")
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
        print(f"STEP 4 - Beam Search N=4 a N={N_MAX}  (beam width={BEAM_WIDTH})")
        print("=" * 65)

        all_beam_results = {}

        for model_name, model in models.items():
            print(f"\n[{model_name}]")

            beam = sorted([r for r in results_3 if r["model"] == model_name],
                          key=lambda x: x["accuracy"], reverse=True)[:BEAM_WIDTH]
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
                print(f"\n  N={n} - {len(beam)} beams -> {len(combo_list_beam)} candidats uniques")

                res = run_loocv_with_progress(combo_list_beam, model, model_name, step_label=f"N={n}")

                sorted_candidates     = sorted(res, key=lambda x: x["accuracy"], reverse=True)
                model_beam_results[n] = sorted_candidates
                beam                  = [set(r["indices"]) for r in sorted_candidates[:BEAM_WIDTH]]

                best       = sorted_candidates[0]
                best_names = [all_features[i] for i in best["indices"]]
                failed     = f"failed: {', '.join(best['misclassified'])}" if best["misclassified"] else "PERFECT"
                print(f"    Best N={n}: {best['accuracy']:.1f}%  {best_names}  [{failed}]")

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
                    print(f"  #{i+1:02d}  {row['accuracy']:.1f}%  {names}  [{failed}]")

            print(f"\n{'=' * 65}")
            print(f"CONSENSUS N={n}")
            print("=" * 65)
            counter = Counter(idx for r in beam_results_n for idx in r["indices"])
            for idx, count in counter.most_common():
                print(f"  {count:3d}/{TOP_K * len(models)}  {all_features[idx]}")

        print(f"\n{'=' * 65}")
        print("[INFO] Pipeline complet.")
        print("=" * 65)

        # ----------------------------------------------------------------
        # SAUVEGARDE DES RESULTATS (CSV + Excel, pour comparaison entre pipelines)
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
                        "accuracy"     : r["accuracy"],
                        "features"     : " | ".join(names),
                        "misclassified": ", ".join(r["misclassified"]) if r["misclassified"] else "",
                    })
            add_rows(results_2, "N=2")
            add_rows(results_3, "N=3")
            for n in range(4, N_MAX + 1):
                for model_name in models:
                    add_rows(all_beam_results[model_name][n], f"N={n}")
            return pd.DataFrame(rows).sort_values(["step", "accuracy"], ascending=[True, False])

        results_df = build_results_table(DATASET_NAME)
        results_df.to_csv(_csv_path, index=False, encoding="utf-8-sig")

        try:
            with pd.ExcelWriter(_xlsx_path, engine="openpyxl") as writer:
                step_order = sorted(results_df["step"].unique(), key=lambda s: int(s.split("=")[1]))
                for step in step_order:
                    sheet_df = (
                        results_df[results_df["step"] == step]
                        .drop(columns=["step"])
                        .sort_values("accuracy", ascending=False)
                    )
                    sheet_df.to_excel(writer, sheet_name=step, index=False)
            print(f"[INFO] Resultats Excel ({len(step_order)} feuilles, une par etape) : {_xlsx_path}")
        except Exception as e:
            print(f"[WARN] Export Excel impossible ({e}) - seul le CSV a ete genere.")

        print(f"[INFO] Log texte complet : {_txt_path}")
        print(f"[INFO] Resultats CSV     : {_csv_path}")

    finally:
        sys.stdout = _stdout_orig
        _log_file.close()


if __name__ == "__main__":
    main()