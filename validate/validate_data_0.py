"""
================================================================================
EIS COATING CLASSIFICATION — data_0 — VALIDATION PIPELINE
================================================================================

WHAT THIS SCRIPT DOES
--------------------------------------------------------------------------------
This script validates the best feature combination found for "data_0" by the
search pipeline (pipeline_data_0.py), using two independent checks:

    1. Permutation test: the sample labels are randomly shuffled N_PERMUTATIONS
       times, and for each shuffle a full feature-search (reduced prescreening
       + beam search) is re-run to find the best achievable score by chance
       alone. Comparing the real best MCC against this null distribution
       gives a p-value: how likely is it that a result this good could arise
       from a dataset with no real signal?
    2. Nested cross-validation: for each of the 23 samples, that sample is
       held out, the entire feature-search is re-run on the remaining 22
       samples, and the resulting best model/combination is used to predict
       the held-out sample. Pooling the predictions across all folds gives
       an unbiased ("nested") estimate of out-of-sample MCC/accuracy — one
       that is not inflated by having chosen the best combination on the
       same data used to score it.

Both procedures are computationally heavy (each permutation or fold re-runs
an exhaustive/beam search), so this script parallelizes them across CPU
cores with joblib and checkpoints progress to disk, so a run can be safely
interrupted and resumed without losing completed work.

Target: target_Type_t96 (binary: coating type at hour 96).

End-to-end flow:
    1. Load the raw EIS CSV and rebuild the data_0 feature set (same feature
       engineering as pipeline_data_0.py).
    2. Load the reference "real" best MCC/accuracy from the most recent
       *_results_*.xlsx report produced by pipeline_data_0.py.
    3. Run the permutation test (if enabled) and the nested cross-validation,
       both checkpointed and parallelized.
    4. Save a summary, the permutation null distribution, and the per-fold
       nested CV results to CSV and to a multi-sheet Excel report, plus a
       timestamped text log of the entire run.

IMPORTANT (Windows): all execution happens inside main(), guarded by
`if __name__ == "__main__":`. This is required on Windows because joblib/
multiprocessing spawns worker processes that re-import this module from
scratch — without the guard, every worker would re-run the entire script
(including launching its own Parallel(...) call), causing a runaway process
explosion that crashes natively. Do not move the heavy code back to module
level.

How to run:
    python validate_data_0.py > run_log.txt 2>&1
  (or just `python validate_data_0.py`, the script also writes its own
  timestamped log file under OUTPUT_DIR regardless of shell redirection)

Everything you are likely to need to change (paths, dataset tag, run
parameters) is in the CONFIGURATION block right below.
================================================================================
"""

import os

# ------------------------------------------------------------------------------
# Force every BLAS/OpenMP library (used internally by numpy/scikit-learn) to
# use a single thread per process. Without this, each joblib worker process
# ALSO tries to spawn its own thread pool for linear algebra ops; with
# N_JOBS=-2 (11 worker processes on a 12-core machine) that oversubscribes
# threads massively and can crash natively on Windows (e.g. "forrtl: error
# (200): program aborting"). This must be set before numpy is imported.
# ------------------------------------------------------------------------------
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import glob
import re
import sys
import time
import pickle
import warnings
from pathlib import Path
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import matthews_corrcoef
from sklearn.svm import LinearSVC

# Silence everything, including the noisy sklearn>=1.8 FutureWarning about the
# deprecated `penalty` argument in LogisticRegression (harmless here, but with
# many parallel workers it can flood the console and obscure real errors).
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

# ---- Where to find the already-saved *_results_*.xlsx report ----
# (used to read the "real" best accuracy from the full exhaustive/beam search,
#  which the permutation test / nested CV compare against)
RESULTS_SEARCH_DIR = str(SCRIPT_DIR / "../results/metal_only/excel")     # folder containing the search-pipeline's *_results_*.xlsx reports

# ---- Where to write validation outputs (txt log, csv, xlsx) ----
OUTPUT_DIR = str(SCRIPT_DIR / "../validation_results/data_0")

# ---- Where to write/read checkpoint files (resume after crash/interrupt) ----
CHECKPOINT_DIR = str(SCRIPT_DIR / "../validation_results/checkpoints")

# ---- Prescreening / search parameters (reduced versions used for validation) ----
PERM_PRESCREENING_TOP_N = 10
PERM_BEAM_WIDTH         = 10
N_MAX                   = 5                 # same N_MAX as the full pipeline
PERM_N_MAX              = min(4, N_MAX)      # reduced N_MAX used inside permutations/folds
LASSO_PRESCREENING      = True

# ---- Permutation test ----
RUN_PERMUTATIONS      = True
N_PERMUTATIONS        = 100
RANDOM_STATE          = 42
CHECKPOINT_BATCH_SIZE = 10          # save partial null-distribution every N permutations

# ---- Parallelization ----
N_JOBS = -2   # -1 = all cores | -2 = all cores minus one

# ==============================================================================
# END OF CONFIGURATION — you shouldn't need to edit below this line
# ==============================================================================


def fmt_time(ts):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def effective_n_jobs(n_jobs):
    cpu = os.cpu_count() or 1
    if n_jobs is None or n_jobs == 0:
        return 1
    if n_jobs > 0:
        return min(n_jobs, cpu)
    return max(cpu + 1 + n_jobs, 1)


# These are pure path constructions (no I/O), so they are safe to evaluate at
# import time in every worker process. Directory creation (mkdir) happens
# inside main() instead, since that IS an I/O side effect.
_checkpoint_dir = Path(CHECKPOINT_DIR)
_perm_checkpoint_path = _checkpoint_dir / f"{DATASET_TAG}_permutation_checkpoint.pkl"
_nested_checkpoint_path = _checkpoint_dir / f"{DATASET_TAG}_nested_cv_checkpoint.pkl"


# ==============================================================================
# PRESCREENING / LOOCV / SEARCH HELPERS (module level: must be importable/
# picklable so joblib workers can call them)
# ==============================================================================

def prescreen_features(X_imp, y_arr, task, top_n, use_lasso, random_state=42):
    y_enc = LabelEncoder().fit_transform(y_arr) if task == "classification" else y_arr
    if task == "classification":
        mi = mutual_info_classif(X_imp, y_enc, random_state=random_state)
        f_sc, _ = f_classif(X_imp, y_enc)
    else:
        from sklearn.feature_selection import mutual_info_regression
        mi = mutual_info_regression(X_imp, y_arr, random_state=random_state)
        f_sc, _ = f_classif(X_imp, y_arr)

    f_sc = np.nan_to_num(f_sc)
    mi_norm = mi / (mi.max() + 1e-10)
    f_norm = f_sc / (f_sc.max() + 1e-10)
    combined = mi_norm + f_norm
    ranked = np.argsort(combined)[::-1]
    mi_anova_idx = ranked[:top_n].tolist()

    lasso_idx = []
    if use_lasso:
        X_scaled = StandardScaler().fit_transform(X_imp)
        if task == "classification":
            lasso = LogisticRegression(solver="liblinear", max_iter=2000, C=1.0, l1_ratio=1)            
            lasso.fit(X_scaled, y_enc)
            coefs = np.abs(lasso.coef_).sum(axis=0)
        else:
            from sklearn.linear_model import Lasso
            lasso = Lasso(alpha=0.01, max_iter=2000)
            lasso.fit(X_scaled, y_arr)
            coefs = np.abs(lasso.coef_)
        lasso_idx = [i for i, c in enumerate(coefs) if c > 0]

    return list(dict.fromkeys(mi_anova_idx + [i for i in lasso_idx if i not in mi_anova_idx]))


def loocv_metrics(X_imp, y_arr, feature_idx, model, task, valid_vals=None):
    """Runs LOOCV for one feature combo and returns both MCC and accuracy.

    MCC (Matthews Correlation Coefficient) is the ranking criterion used
    everywhere below (see _score_key) — it's the most robust single summary
    for imbalanced binary classification, since it uses all four confusion-
    matrix cells at once instead of just the diagonal like accuracy does.
    Accuracy is still computed and reported alongside for interpretability,
    but it never drives any selection decision.
    """
    X = X_imp[:, feature_idx]
    y_true_all, y_pred_all = [], []
    for train_idx, test_idx in LeaveOneOut().split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y_arr[train_idx], y_arr[test_idx]
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        m = clone(model)
        m.fit(X_tr_s, y_tr)
        pred = m.predict(X_te_s)[0]
        if task == "ordinal_regression":
            pred = min(valid_vals, key=lambda v: abs(v - pred))
        y_true_all.append(y_te[0])
        y_pred_all.append(pred)

    accuracy = sum(p == t for p, t in zip(y_pred_all, y_true_all)) / len(y_arr) * 100
    if task == "classification":
        mcc = matthews_corrcoef(y_true_all, y_pred_all)
    else:
        # MCC is not defined for regression targets; ordinal_regression combos
        # fall back to accuracy as their ranking criterion (see _score_key).
        mcc = np.nan
    return {"mcc": mcc, "accuracy": accuracy}


def _score_key(metrics, task):
    """Single ranking value used for every 'best combo' comparison below.
    Classification -> MCC. Ordinal regression -> accuracy (MCC undefined)."""
    return metrics["accuracy"] if task == "ordinal_regression" else metrics["mcc"]


def full_search_best_metrics(X_imp, y_arr, models_dict, task, valid_vals,
                              presc_top_n, use_lasso, beam_width, n_max, random_state=42):
    selected_idx = prescreen_features(X_imp, y_arr, task, presc_top_n, use_lasso, random_state)
    if len(selected_idx) < 2:
        return {"mcc": 0.0, "accuracy": 0.0}

    best = {"mcc": -np.inf, "accuracy": 0.0}
    n3_by_model = {}

    for model in models_dict.values():
        for combo in combinations(selected_idx, 2):
            m = loocv_metrics(X_imp, y_arr, list(combo), model, task, valid_vals)
            if _score_key(m, task) > _score_key(best, task):
                best = m

    if len(selected_idx) >= 3:
        for name, model in models_dict.items():
            scored = [(loocv_metrics(X_imp, y_arr, list(c), model, task, valid_vals), set(c))
                      for c in combinations(selected_idx, 3)]
            scored.sort(key=lambda x: _score_key(x[0], task), reverse=True)
            n3_by_model[name] = scored
            if scored and _score_key(scored[0][0], task) > _score_key(best, task):
                best = scored[0][0]

    if n_max >= 4 and len(selected_idx) >= 3:
        for name, model in models_dict.items():
            beam = [s for _, s in n3_by_model.get(name, [])[:beam_width]]
            for n in range(4, n_max + 1):
                candidates = {}
                for cur in beam:
                    for idx in selected_idx:
                        if idx not in cur:
                            key = frozenset(cur | {idx})
                            candidates.setdefault(key, tuple(sorted(key)))
                scored = [(loocv_metrics(X_imp, y_arr, list(c), model, task, valid_vals), set(c))
                          for c in candidates.values()]
                if scored:
                    scored.sort(key=lambda x: _score_key(x[0], task), reverse=True)
                    if _score_key(scored[0][0], task) > _score_key(best, task):
                        best = scored[0][0]
                    beam = [s for _, s in scored[:beam_width]]
    return best


def _permutation_job(i, X_imp, y_arr, models_dict, task, valid_vals,
                      presc_top_n, use_lasso, beam_width, n_max, random_state):
    rng = np.random.default_rng(random_state + i)
    y_perm = rng.permutation(y_arr)
    return full_search_best_metrics(
        X_imp, y_perm, models_dict, task, valid_vals,
        presc_top_n, use_lasso, beam_width, n_max, random_state=random_state + i,
    )


def _fold_job(fold_num, train_idx, test_idx, X_imp, y_arr, models_dict, task, valid_vals,
              presc_top_n, use_lasso, beam_width, n_max, random_state):
    X_train, X_test = X_imp[train_idx], X_imp[test_idx]
    y_train, y_test = y_arr[train_idx], y_arr[test_idx]

    selected_idx = prescreen_features(X_train, y_train, task, presc_top_n, use_lasso, random_state)
    if len(selected_idx) < 2:
        return {"fold": fold_num, "y_true": y_test[0], "y_pred": None,
                "model": None, "combo": None, "inner_mcc": None, "inner_accuracy": None}

    best = {"mcc": -np.inf, "accuracy": 0.0}
    best_combo, best_model_name = None, None
    n3_by_model = {}

    for size in (2, 3):
        if len(selected_idx) < size:
            continue
        for name, model in models_dict.items():
            scored = []
            for combo in combinations(selected_idx, size):
                m = loocv_metrics(X_train, y_train, list(combo), model, task, valid_vals)
                scored.append((m, combo))
                if _score_key(m, task) > _score_key(best, task):
                    best, best_combo, best_model_name = m, combo, name
            if size == 3:
                scored.sort(key=lambda x: _score_key(x[0], task), reverse=True)
                n3_by_model[name] = scored

    if n_max >= 4 and len(selected_idx) >= 3:
        for name, model in models_dict.items():
            beam = [set(c) for _, c in n3_by_model.get(name, [])[:beam_width]]
            for n in range(4, n_max + 1):
                candidates = {}
                for cur in beam:
                    for idx in selected_idx:
                        if idx not in cur:
                            key = frozenset(cur | {idx})
                            candidates.setdefault(key, tuple(sorted(key)))
                scored = []
                for combo in candidates.values():
                    m = loocv_metrics(X_train, y_train, list(combo), model, task, valid_vals)
                    scored.append((m, combo))
                    if _score_key(m, task) > _score_key(best, task):
                        best, best_combo, best_model_name = m, combo, name
                scored.sort(key=lambda x: _score_key(x[0], task), reverse=True)
                beam = [set(c) for _, c in scored[:beam_width]]

    model_final = clone(models_dict[best_model_name])
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train[:, list(best_combo)])
    X_te_s = scaler.transform(X_test[:, list(best_combo)])
    model_final.fit(X_tr_s, y_train)
    pred = model_final.predict(X_te_s)[0]
    if task == "ordinal_regression":
        pred = min(valid_vals, key=lambda v: abs(v - pred))

    return {"fold": fold_num, "y_true": y_test[0], "y_pred": pred,
            "model": best_model_name, "combo": best_combo,
            "inner_mcc": best["mcc"], "inner_accuracy": best["accuracy"]}


SOURCE_RE = re.compile(r"^(data_\d+(?:_\d+)?)(_ordinal)?_results")


def load_real_best_metrics(dataset_tag, search_dir):
    candidates = glob.glob(str(Path(search_dir) / "**" / "*_results_*.xlsx"), recursive=True)
    matches = []
    for path in candidates:
        m = SOURCE_RE.match(Path(path).name)
        if m and m.group(1) == dataset_tag:
            matches.append(path)
    if not matches:
        raise FileNotFoundError(
            f"No saved results file found for '{dataset_tag}' under '{Path(search_dir).resolve()}'. "
            f"Set RESULTS_SEARCH_DIR to the folder containing your *_results_*.xlsx files."
        )
    latest = max(matches, key=lambda p: Path(p).stat().st_mtime)
    print(f"[INFO] Reading real best metrics from: {latest}")
    xls = pd.ExcelFile(latest)
    best_row = None
    for sheet in xls.sheet_names:
        if re.fullmatch(r"N=\d+", sheet):
            df = pd.read_excel(xls, sheet_name=sheet)
            if not len(df):
                continue
            if "mcc" not in df.columns:
                raise KeyError(
                    f"Sheet '{sheet}' in '{latest}' has no 'mcc' column. This results file is "
                    f"not compatible with this validation script — "
                    f"rerun pipeline_data_0.py to regenerate it before validating."
                )
            row = df.loc[df["mcc"].idxmax()]
            if best_row is None or row["mcc"] > best_row["mcc"]:
                best_row = row
    if best_row is None:
        raise ValueError(f"No 'N=k' sheet with data found in '{latest}'.")
    return {"mcc": float(best_row["mcc"]), "accuracy": float(best_row["accuracy"])}


# ==============================================================================
# CHECKPOINTED PERMUTATION TEST
# ==============================================================================

def _load_perm_checkpoint():
    if _perm_checkpoint_path.exists():
        with open(_perm_checkpoint_path, "rb") as f:
            done = pickle.load(f)
        print(f"[INFO] Resuming permutation test from checkpoint: {len(done)} permutations already done.")
        return done
    return {}


def _save_perm_checkpoint(done_dict):
    with open(_perm_checkpoint_path, "wb") as f:
        pickle.dump(done_dict, f)


def permutation_test_checkpointed(X_imp, y_arr, models_dict, task, valid_vals, real_best_mcc,
                                   n_permutations, presc_top_n, use_lasso, beam_width, n_max,
                                   random_state=42, n_jobs=N_JOBS, batch_size=CHECKPOINT_BATCH_SIZE):
    done = _load_perm_checkpoint()  # {perm_index: {"mcc": ..., "accuracy": ...}}
    remaining = [i for i in range(n_permutations) if i not in done]

    n_workers = effective_n_jobs(n_jobs)
    print(f"  Effective n_jobs = {n_workers} (out of {os.cpu_count()} cores available)")
    print(f"  {len(done)} permutations already computed, {len(remaining)} remaining.")

    t_start = time.time()
    t_start_s = fmt_time(t_start)
    print(f"  Start : {t_start_s}  |  batch_size={batch_size}  |  n_jobs={n_jobs}")

    for batch_start in range(0, len(remaining), batch_size):
        batch_indices = remaining[batch_start:batch_start + batch_size]
        t_batch = time.time()
        batch_results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            delayed(_permutation_job)(
                i, X_imp, y_arr, models_dict, task, valid_vals,
                presc_top_n, use_lasso, beam_width, n_max, random_state
            )
            for i in batch_indices
        )
        for i, metrics in zip(batch_indices, batch_results):
            done[i] = metrics
        _save_perm_checkpoint(done)

        dt_batch = time.time() - t_batch
        n_done_total = len(done)
        elapsed_total = time.time() - t_start
        eta = (elapsed_total / n_done_total) * (n_permutations - n_done_total) if n_done_total else 0
        print(f"  [Checkpoint] {n_done_total}/{n_permutations} permutations saved "
              f"(batch of {len(batch_indices)} in {dt_batch:.1f}s)  |  "
              f"remaining ETA ~ {time.strftime('%H:%M:%S', time.gmtime(eta))}")

    t_end = time.time()
    duration = time.strftime("%H:%M:%S", time.gmtime(t_end - t_start))
    print(f"  End   : {fmt_time(t_end)}  |  Total duration (this run) : {duration}")

    null_mccs = np.array([done[i]["mcc"] for i in range(n_permutations)])
    null_accs = np.array([done[i]["accuracy"] for i in range(n_permutations)])
    # Ranking criterion = MCC (see loocv_metrics / _score_key): the p-value tests
    # whether the real best MCC beats what label-shuffling alone can achieve.
    p_value = (np.sum(null_mccs >= real_best_mcc) + 1) / (n_permutations + 1)

    print(f"\nReal MCC (from saved report)                     : {real_best_mcc:.3f}")
    print(f"Null MCC - mean +/- std                          : {null_mccs.mean():.3f} +/- {null_mccs.std():.3f}")
    print(f"Null MCC - max over {n_permutations} permutations           : {null_mccs.max():.3f}")
    print(f"p-value                                          : {p_value:.4f}")
    print(f"(secondary) Null accuracy - mean +/- std         : {null_accs.mean():.2f}% +/- {null_accs.std():.2f}%")
    return null_mccs, null_accs, p_value


# ==============================================================================
# CHECKPOINTED NESTED CROSS-VALIDATION
# ==============================================================================

def _load_nested_checkpoint():
    if _nested_checkpoint_path.exists():
        with open(_nested_checkpoint_path, "rb") as f:
            done = pickle.load(f)
        print(f"[INFO] Resuming nested CV from checkpoint: {len(done)} folds already done.")
        return done
    return {}


def _save_nested_checkpoint(done_dict):
    with open(_nested_checkpoint_path, "wb") as f:
        pickle.dump(done_dict, f)


def nested_cv_checkpointed(X_imp, y_arr, sample_ids_arr, models_dict, task, valid_vals,
                            presc_top_n, use_lasso, beam_width, n_max, random_state=42,
                            n_jobs=N_JOBS, batch_size=CHECKPOINT_BATCH_SIZE):
    n_folds = len(y_arr)
    loo_splits = list(LeaveOneOut().split(X_imp))

    done = _load_nested_checkpoint()  # {fold_num: result_dict}
    remaining = [f for f in range(1, n_folds + 1) if f not in done]

    n_workers = effective_n_jobs(n_jobs)
    print(f"  Effective n_jobs = {n_workers}  |  {len(done)} folds already computed, {len(remaining)} remaining.")

    t_start = time.time()
    print(f"  Start : {fmt_time(t_start)}  |  {n_folds} folds (LOOCV) total")

    for batch_start in range(0, len(remaining), batch_size):
        batch_fold_nums = remaining[batch_start:batch_start + batch_size]
        t_batch = time.time()
        batch_results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            delayed(_fold_job)(
                fold_num, loo_splits[fold_num - 1][0], loo_splits[fold_num - 1][1],
                X_imp, y_arr, models_dict, task, valid_vals,
                presc_top_n, use_lasso, beam_width, n_max, random_state
            )
            for fold_num in batch_fold_nums
        )
        for fold_num, r in zip(batch_fold_nums, batch_results):
            done[fold_num] = r
        _save_nested_checkpoint(done)

        dt_batch = time.time() - t_batch
        print(f"  [Checkpoint] {len(done)}/{n_folds} folds saved "
              f"(batch of {len(batch_fold_nums)} in {dt_batch:.1f}s)")
        for fold_num in batch_fold_nums:
            r = done[fold_num]
            if r["y_pred"] is None:
                print(f"    Fold {fold_num:02d}/{n_folds}  sample={sample_ids_arr[fold_num-1]}  [SKIPPED]")
            else:
                status = "OK" if r["y_pred"] == r["y_true"] else "FAIL"
                print(f"    Fold {fold_num:02d}/{n_folds}  sample={sample_ids_arr[fold_num-1]}  "
                      f"y_true={r['y_true']}  y_pred={r['y_pred']}  [{status}]  model={r['model']}  "
                      f"inner_mcc={r['inner_mcc']:.3f}  inner_acc={r['inner_accuracy']:.1f}%")

    t_end = time.time()
    duration = time.strftime("%H:%M:%S", time.gmtime(t_end - t_start))
    print(f"  End   : {fmt_time(t_end)}  |  Total duration (this run) : {duration}")

    y_true_all, y_pred_all, chosen = [], [], []
    for fold_num in range(1, n_folds + 1):
        r = done[fold_num]
        y_true_all.append(r["y_true"])
        y_pred_all.append(r["y_pred"])
        if r["y_pred"] is not None:
            chosen.append((r["model"], r["combo"], r["inner_mcc"], r["inner_accuracy"]))

    valid = [(p, t) for p, t in zip(y_pred_all, y_true_all) if p is not None]
    valid_preds = [p for p, t in valid]
    valid_trues = [t for p, t in valid]
    nested_acc = sum(p == t for p, t in valid) / len(valid) * 100
    nested_mcc = matthews_corrcoef(valid_trues, valid_preds) if task == "classification" else np.nan
    print(f"\n=== Nested CV (unbiased estimate) — MCC: {nested_mcc:.3f}  |  Accuracy: {nested_acc:.2f}% ===")
    return nested_mcc, nested_acc, y_true_all, y_pred_all, chosen


def build_fold_table(y_true_all, y_pred_all, sample_ids_arr, chosen, all_features):
    rows = []
    fold = 0
    for y_true, y_pred in zip(y_true_all, y_pred_all):
        model_name, combo, inner_mcc, inner_acc = (None, None, None, None)
        if y_pred is not None and fold < len(chosen):
            model_name, combo, inner_mcc, inner_acc = chosen[fold]
        rows.append({
            "fold": fold + 1,
            "sample_id": sample_ids_arr[fold] if fold < len(sample_ids_arr) else None,
            "y_true": y_true,
            "y_pred": y_pred,
            "correct": (y_true == y_pred) if y_pred is not None else False,
            "model": model_name,
            "n_features": len(combo) if combo else None,
            "features": " | ".join(all_features[i] for i in combo) if combo else None,
            "inner_loocv_mcc": inner_mcc,
            "inner_loocv_accuracy": inner_acc,
        })
        fold += 1
    return pd.DataFrame(rows)


def build_data_0_features(df_working, target_col):
    """Feature engineering specific to data_0 (t0-t48 aggregates, 0_to_24 / 24_to_48 windows only).
    The 24_to_48 window runs from t24_1 up to and including t48_0."""
    column_pattern = re.compile(r"^(.*)_t(\d+)(?:_(\d+))?$")

    # --- Tau computation ---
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

    from collections import defaultdict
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
# MAIN — everything with side effects (I/O, printing, Parallel(...)) lives here
# ==============================================================================

def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    _checkpoint_dir.mkdir(parents=True, exist_ok=True)

    _timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _base_name = f"{DATASET_TAG}_validation_{_timestamp}"
    _txt_path = out_dir / f"{_base_name}.txt"
    _csv_null_path = out_dir / f"{_base_name}_permutation_null.csv"
    _csv_folds_path = out_dir / f"{_base_name}_nested_folds.csv"
    _xlsx_path = out_dir / f"{_base_name}.xlsx"

    class _Tee:
        """Duplicates writes to console and to the log file."""
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()

        def flush(self):
            for s in self.streams:
                s.flush()

    _log_file = open(_txt_path, "w", encoding="utf-8")
    _stdout_orig = sys.stdout
    sys.stdout = _Tee(_stdout_orig, _log_file)

    try:
        print(f"[INFO] Dataset tag        : {DATASET_TAG}")
        print(f"[INFO] Input CSV          : {INPUT_CSV_PATH}")
        print(f"[INFO] Results search dir : {RESULTS_SEARCH_DIR}")
        print(f"[INFO] Output dir         : {OUTPUT_DIR}")
        print(f"[INFO] Checkpoint dir     : {CHECKPOINT_DIR}")
        print(f"[INFO] Log file           : {_txt_path}")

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

        # ----------------------------------------------------------------
        # STEP C — BUILD X / y / FEATURE MATRIX
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP C — Building feature matrix and target")
        print("=" * 70)

        y = data_0[TARGET_COL].values
        sample_ids = data_0["Sample_nb"].values

        cols_to_onehot = [col for col in data_0.columns if ("Type" in col and col != TARGET_COL)]
        if "setup" in data_0.columns:
            cols_to_onehot.append("setup")

        df_features = data_0.drop(columns=[TARGET_COL]).copy()
        if "Sample_nb" in df_features.columns:
            df_features = df_features.drop(columns=["Sample_nb"])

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
        X_full = df_all.values

        X_imputed = pd.DataFrame(X_full, columns=all_features).fillna(
            pd.DataFrame(X_full, columns=all_features).median()
        ).values

        print(f"[INFO] Dataset : {DATASET_TAG}  |  {len(y)} samples  |  {len(all_features)} features")

        models = {
            "Ridge Classifier": RidgeClassifier(alpha=1.0),
            "Logistic Regression (L2)": LogisticRegression(solver="lbfgs", max_iter=1000, l1_ratio=0),
            "Linear SVM": LinearSVC(C=1.0, max_iter=2000, dual=False),
            "Lasso Equivalent (L1)": LogisticRegression(solver="saga", max_iter=2000, l1_ratio=1),
        }

        TASK = "classification"
        VALID_VALS = None

        # ----------------------------------------------------------------
        # STEP D — RUN VALIDATION
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print(f"STEP D — Running validation for {DATASET_TAG}")
        print("=" * 70)
        print(f"[INFO] CPU cores available: {os.cpu_count()}  |  N_JOBS configured: {N_JOBS}")

        real_best = load_real_best_metrics(DATASET_TAG, RESULTS_SEARCH_DIR)
        print(f"[INFO] Best real MCC (reference, from saved report)      : {real_best['mcc']:.3f}")
        print(f"[INFO] (secondary) accuracy of that same combo           : {real_best['accuracy']:.2f}%")

        if RUN_PERMUTATIONS:
            print(f"\n--- PERMUTATION TEST ({DATASET_TAG}) ---")
            null_mccs, null_accs, p_value = permutation_test_checkpointed(
                X_imputed, y, models, TASK, VALID_VALS, real_best["mcc"],
                n_permutations=N_PERMUTATIONS,
                presc_top_n=PERM_PRESCREENING_TOP_N, use_lasso=LASSO_PRESCREENING,
                beam_width=PERM_BEAM_WIDTH, n_max=PERM_N_MAX, random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
            )
        else:
            print(f"\n--- PERMUTATION TEST ({DATASET_TAG}) --- [DISABLED]")
            null_mccs = np.array([])
            null_accs = np.array([])
            p_value = np.nan

        print(f"\n--- NESTED CROSS-VALIDATION ({DATASET_TAG}) ---")
        nested_mcc, nested_acc, y_true_all, y_pred_all, chosen = nested_cv_checkpointed(
            X_imputed, y, sample_ids, models, TASK, VALID_VALS,
            presc_top_n=PERM_PRESCREENING_TOP_N, use_lasso=LASSO_PRESCREENING,
            beam_width=PERM_BEAM_WIDTH, n_max=PERM_N_MAX, random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        )

        print(f"\n{'=' * 60}\nSUMMARY - {DATASET_TAG}\n{'=' * 60}")
        print(f"Real MCC (from saved report)                       : {real_best['mcc']:.3f}")
        if len(null_mccs) > 0:
            print(f"Null MCC mean (label shuffling)                    : {null_mccs.mean():.3f}  (p={p_value:.4f})")
        else:
            print(f"Null MCC mean (label shuffling)                    : [not computed]")
        print(f"Nested CV MCC (unbiased estimate)                  : {nested_mcc:.3f}")
        print(f"Gap real vs nested CV (estimated selection bias)   : {real_best['mcc'] - nested_mcc:.3f} MCC points")
        print(f"(secondary) Real accuracy                          : {real_best['accuracy']:.2f}%")
        print(f"(secondary) Nested CV accuracy                     : {nested_acc:.2f}%")
        print(f"(secondary) Gap real vs nested CV (accuracy)       : {real_best['accuracy'] - nested_acc:.2f} points")

        # ----------------------------------------------------------------
        # STEP E — BUILD TABLES AND SAVE CSV / EXCEL
        # ----------------------------------------------------------------
        folds_df = build_fold_table(y_true_all, y_pred_all, sample_ids, chosen, all_features)
        null_df = pd.DataFrame({
            "permutation_index": range(1, len(null_mccs) + 1),
            "null_mcc": null_mccs,
            "null_accuracy": null_accs,
        })

        summary_df = pd.DataFrame([{
            "dataset": DATASET_TAG,
            "task": TASK,
            "n_samples": len(y),
            "real_best_mcc": real_best["mcc"],
            "real_best_accuracy": real_best["accuracy"],
            "null_mcc_mean": null_mccs.mean() if len(null_mccs) > 0 else np.nan,
            "null_mcc_std": null_mccs.std() if len(null_mccs) > 0 else np.nan,
            "null_mcc_max": null_mccs.max() if len(null_mccs) > 0 else np.nan,
            "p_value": p_value,
            "nested_cv_mcc": nested_mcc,
            "nested_cv_accuracy": nested_acc,
            "selection_bias_gap_mcc": real_best["mcc"] - nested_mcc,
            "selection_bias_gap_accuracy": real_best["accuracy"] - nested_acc,
            "n_permutations": N_PERMUTATIONS if RUN_PERMUTATIONS else 0,
        }])

        config_df = pd.DataFrame([
            {"parameter": "input_csv_path", "value": str(Path(INPUT_CSV_PATH).resolve())},
            {"parameter": "prescreening_top_n", "value": PERM_PRESCREENING_TOP_N},
            {"parameter": "beam_width", "value": PERM_BEAM_WIDTH},
            {"parameter": "n_max", "value": PERM_N_MAX},
            {"parameter": "lasso_prescreening", "value": LASSO_PRESCREENING},
            {"parameter": "n_permutations", "value": N_PERMUTATIONS},
            {"parameter": "random_state", "value": RANDOM_STATE},
            {"parameter": "n_jobs", "value": N_JOBS},
            {"parameter": "results_search_dir", "value": str(Path(RESULTS_SEARCH_DIR).resolve())},
        ])

        if RUN_PERMUTATIONS:
            null_df.to_csv(_csv_null_path, index=False, encoding="utf-8-sig")
            print(f"[INFO] Permutation null distribution CSV : {_csv_null_path}")

        folds_df.to_csv(_csv_folds_path, index=False, encoding="utf-8-sig")
        print(f"[INFO] Nested CV folds CSV                : {_csv_folds_path}")

        try:
            with pd.ExcelWriter(_xlsx_path, engine="openpyxl") as writer:
                summary_df.to_excel(writer, sheet_name="Summary", index=False)
                config_df.to_excel(writer, sheet_name="Config", index=False)
                folds_df.to_excel(writer, sheet_name="Nested_CV_Folds", index=False)
                if RUN_PERMUTATIONS:
                    null_df.to_excel(writer, sheet_name="Permutation_Null_Dist", index=False)

                sheets = [("Summary", summary_df), ("Config", config_df), ("Nested_CV_Folds", folds_df)]
                if RUN_PERMUTATIONS:
                    sheets.append(("Permutation_Null_Dist", null_df))

                for sheet_name, df in sheets:
                    ws = writer.sheets[sheet_name]
                    for i, col in enumerate(df.columns, 1):
                        max_len = max(df[col].astype(str).map(len).max() if len(df) else 0, len(str(col))) + 2
                        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = min(max_len, 60)
            print(f"[INFO] Excel report saved: {_xlsx_path}")
        except Exception as e:
            print(f"[WARN] Excel export failed ({e}) - CSV/txt files are still available.")

        # Cleanup: checkpoints are no longer needed once the run finished successfully.
        # Comment out these two lines if you want to keep them around for inspection.
        if _perm_checkpoint_path.exists():
            _perm_checkpoint_path.unlink()
        if _nested_checkpoint_path.exists():
            _nested_checkpoint_path.unlink()

        print(f"[INFO] Full text log saved to: {_txt_path}")

    finally:
        sys.stdout = _stdout_orig
        _log_file.close()


if __name__ == "__main__":
    main()