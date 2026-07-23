"""
================================================================================
EIS COATING CLASSIFICATION — data_1 — VALIDATION PIPELINE
================================================================================

WHAT THIS SCRIPT DOES
--------------------------------------------------------------------------------
This script validates the best feature combination found for "data_1" by the
search pipeline (pipeline_data_1.py), using two independent checks:

    1. Permutation test: the sample labels are randomly shuffled N_PERMUTATIONS
       times, and for each shuffle a full feature-search (reduced prescreening
       + beam search) is re-run to find the best achievable score by chance
       alone. Comparing the real best QWK against this null distribution
       gives a p-value: how likely is it that a result this good could arise
       from a dataset with no real signal?
    2. Nested cross-validation: for each sample, that sample is held out, the
       entire feature-search is re-run on the remaining samples, and the
       resulting best model/combination is used to predict the held-out
       sample. Pooling the predictions across all folds gives an unbiased
       ("nested") estimate of out-of-sample QWK/accuracy — one that is not
       inflated by having chosen the best combination on the same data used
       to score it.

Both procedures are computationally heavy (each permutation or fold re-runs
an exhaustive/beam search), so this script parallelizes them across CPU
cores with joblib and checkpoints progress to disk, so a run can be safely
interrupted and resumed without losing completed work.

Target: target_nb_I (ordinal, 0..4 — see pipeline_data_1.py for the full
definition of nb_I and the I...I D...D monotonicity constraint). The same
OrdinalClassifier (cumulative binary decomposition, Frank & Hall, 2001) and
the same feature engineering as the search pipeline are used here, so that
validation measures the performance of the exact model architecture that
was searched over.

End-to-end flow:
    1. Load the raw EIS CSV and rebuild the data_1 feature set and ordinal
       target (same feature engineering and target construction as
       pipeline_data_1.py).
    2. Load the reference "real" best QWK/accuracy/MAE from the most recent
       *_results_*.xlsx report produced by pipeline_data_1.py.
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
    python validate_data_1.py > run_log.txt 2>&1
  (or just `python validate_data_1.py`, the script also writes its own
  timestamped log file under OUTPUT_DIR regardless of shell redirection)

Everything you are likely to need to change (paths, dataset tag, run
parameters) is in the CONFIGURATION block right below.
================================================================================
"""

import os

# ------------------------------------------------------------------------------
# Force every BLAS/OpenMP library (used internally by numpy/scikit-learn) to
# use a single thread per process. Without this, each joblib worker process
# ALSO tries to spawn its own thread pool for linear algebra ops, which
# oversubscribes threads massively once several workers run in parallel.
# This must be set before numpy is imported.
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
from scipy.stats import spearmanr
from joblib import Parallel, delayed
from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import cohen_kappa_score
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier

warnings.filterwarnings("ignore")


# ==============================================================================
# CONFIGURATION — EDIT PATHS AND PARAMETERS HERE
# ==============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# ---- INPUT ----
INPUT_CSV_PATH = str(SCRIPT_DIR / "../data/EIS_metal_concatenated_data.csv")   # raw concatenated dataset

# ---- Dataset identity ----
DATASET_TAG = "data_1"
TARGET_COL  = "target_nb_I"        # ordinal target: number of "I" periods (0..4)

# ---- Raw Type columns used to build the ordinal target ----
# Must match RAW_TYPE_COLS in pipeline_data_1.py.
RAW_TYPE_COLS = ["Type_t24_0", "Type_t48_0", "Type_t72_0", "Type_t96"]
N_CLASSES     = len(RAW_TYPE_COLS) + 1     # nb_I in {0,1,2,3,4} -> 5 classes

# Same policy as pipeline_data_1.py for non-monotonic sequences.
DROP_INVALID_SEQUENCES = True

# ---- Where to find the already-saved *_results_*.xlsx report ----
# (used to read the "real" best QWK from the full exhaustive/beam search,
#  which the permutation test / nested CV compare against)
RESULTS_SEARCH_DIR = str(SCRIPT_DIR / "../results/metal_only/excel")

# ---- Where to write validation outputs (txt log, csv, xlsx) ----
OUTPUT_DIR = str(SCRIPT_DIR / "../validation_results/data_1")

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


_checkpoint_dir = Path(CHECKPOINT_DIR)
_perm_checkpoint_path = _checkpoint_dir / f"{DATASET_TAG}_permutation_checkpoint.pkl"
_nested_checkpoint_path = _checkpoint_dir / f"{DATASET_TAG}_nested_cv_checkpoint.pkl"


# ==============================================================================
# ORDINAL MODEL — cumulative binary decomposition (Frank & Hall, 2001)
#   This mirrors the OrdinalClassifier used by the search pipeline
#   (pipeline_data_1.py) exactly, so that validation measures the
#   performance of the same model architecture that was searched over.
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
    nb_I = int(nb_I)
    return "I" * nb_I + "D" * (n_periods - nb_I)


# ==============================================================================
# PRESCREENING / LOOCV / SEARCH HELPERS (module level: must be importable/
# picklable so joblib workers can call them)
# ==============================================================================

def prescreen_features(X_imp, y_arr, top_n, use_lasso, random_state=42):
    y_enc = LabelEncoder().fit_transform(y_arr)
    mi = mutual_info_classif(X_imp, y_enc, random_state=random_state)
    f_sc, _ = f_classif(X_imp, y_enc)

    f_sc = np.nan_to_num(f_sc)
    mi_norm = mi / (mi.max() + 1e-10)
    f_norm = f_sc / (f_sc.max() + 1e-10)
    combined = mi_norm + f_norm
    ranked = np.argsort(combined)[::-1]
    mi_anova_idx = ranked[:top_n].tolist()

    lasso_idx = []
    if use_lasso:
        X_scaled = StandardScaler().fit_transform(X_imp)
        # liblinear only supports binary/implicit OvR; recent scikit-learn
        # (>=1.8) explicitly rejects multiclass targets (nb_I has 5 classes)
        # with a ValueError. saga natively supports multinomial + L1 penalty.
        lasso = LogisticRegression(solver="saga", l1_ratio=1, max_iter=3000, C=1.0, tol=1e-3)
        lasso.fit(X_scaled, y_enc)
        coefs = np.abs(lasso.coef_).sum(axis=0)
        lasso_idx = [i for i, c in enumerate(coefs) if c > 0]

    return list(dict.fromkeys(mi_anova_idx + [i for i in lasso_idx if i not in mi_anova_idx]))


def loocv_metrics(X_imp, y_arr, feature_idx, model):
    """Runs LOOCV for one feature combo and returns the full ordinal metrics
    suite (QWK, accuracy, MAE, accuracy +/-1 class, Spearman rho).

    QWK (quadratic weighted kappa) is the ranking criterion used everywhere
    below (see _score_key) — see the module docstring for why. All other
    metrics are computed and reported alongside but never drive a selection
    decision.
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
        y_true_all.append(y_te[0])
        y_pred_all.append(pred)

    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)

    accuracy = float((y_pred_all == y_true_all).mean() * 100)
    mae      = float(np.abs(y_pred_all - y_true_all).mean())
    acc_pm1  = float((np.abs(y_pred_all - y_true_all) <= 1).mean() * 100)
    try:
        qwk = float(cohen_kappa_score(y_true_all, y_pred_all, weights="quadratic"))
    except Exception:
        qwk = float("nan")
    try:
        spearman = float(spearmanr(y_true_all, y_pred_all).correlation)
    except Exception:
        spearman = float("nan")

    return {"qwk": qwk, "accuracy": accuracy, "mae": mae, "acc_pm1": acc_pm1, "spearman": spearman}


def _score_key(metrics):
    """Ranking value for every 'best combo' comparison below: QWK, with NaN
    (degenerate fold) treated as worse than any real value so it never wins."""
    q = metrics["qwk"]
    return -np.inf if (isinstance(q, float) and np.isnan(q)) else q


def full_search_best_metrics(X_imp, y_arr, models_dict, presc_top_n, use_lasso,
                              beam_width, n_max, random_state=42):
    selected_idx = prescreen_features(X_imp, y_arr, presc_top_n, use_lasso, random_state)
    if len(selected_idx) < 2:
        return {"qwk": 0.0, "accuracy": 0.0, "mae": np.nan, "acc_pm1": 0.0, "spearman": np.nan}

    best = {"qwk": -np.inf, "accuracy": 0.0, "mae": np.nan, "acc_pm1": 0.0, "spearman": np.nan}
    n3_by_model = {}

    for model in models_dict.values():
        for combo in combinations(selected_idx, 2):
            m = loocv_metrics(X_imp, y_arr, list(combo), model)
            if _score_key(m) > _score_key(best):
                best = m

    if len(selected_idx) >= 3:
        for name, model in models_dict.items():
            scored = [(loocv_metrics(X_imp, y_arr, list(c), model), set(c))
                      for c in combinations(selected_idx, 3)]
            scored.sort(key=lambda x: _score_key(x[0]), reverse=True)
            n3_by_model[name] = scored
            if scored and _score_key(scored[0][0]) > _score_key(best):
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
                scored = [(loocv_metrics(X_imp, y_arr, list(c), model), set(c))
                          for c in candidates.values()]
                if scored:
                    scored.sort(key=lambda x: _score_key(x[0]), reverse=True)
                    if _score_key(scored[0][0]) > _score_key(best):
                        best = scored[0][0]
                    beam = [s for _, s in scored[:beam_width]]
    return best


def _permutation_job(i, X_imp, y_arr, models_dict, presc_top_n, use_lasso,
                      beam_width, n_max, random_state):
    rng = np.random.default_rng(random_state + i)
    y_perm = rng.permutation(y_arr)
    return full_search_best_metrics(
        X_imp, y_perm, models_dict, presc_top_n, use_lasso, beam_width, n_max,
        random_state=random_state + i,
    )


def _fold_job(fold_num, train_idx, test_idx, X_imp, y_arr, models_dict,
              presc_top_n, use_lasso, beam_width, n_max, random_state):
    X_train, X_test = X_imp[train_idx], X_imp[test_idx]
    y_train, y_test = y_arr[train_idx], y_arr[test_idx]

    selected_idx = prescreen_features(X_train, y_train, presc_top_n, use_lasso, random_state)
    if len(selected_idx) < 2:
        return {"fold": fold_num, "y_true": y_test[0], "y_pred": None, "model": None, "combo": None,
                "inner_qwk": None, "inner_accuracy": None, "inner_mae": None, "inner_acc_pm1": None}

    best = {"qwk": -np.inf, "accuracy": 0.0, "mae": np.nan, "acc_pm1": 0.0, "spearman": np.nan}
    best_combo, best_model_name = None, None
    n3_by_model = {}

    for size in (2, 3):
        if len(selected_idx) < size:
            continue
        for name, model in models_dict.items():
            scored = []
            for combo in combinations(selected_idx, size):
                m = loocv_metrics(X_train, y_train, list(combo), model)
                scored.append((m, combo))
                if _score_key(m) > _score_key(best):
                    best, best_combo, best_model_name = m, combo, name
            if size == 3:
                scored.sort(key=lambda x: _score_key(x[0]), reverse=True)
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
                    m = loocv_metrics(X_train, y_train, list(combo), model)
                    scored.append((m, combo))
                    if _score_key(m) > _score_key(best):
                        best, best_combo, best_model_name = m, combo, name
                scored.sort(key=lambda x: _score_key(x[0]), reverse=True)
                beam = [set(c) for _, c in scored[:beam_width]]

    model_final = clone(models_dict[best_model_name])
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train[:, list(best_combo)])
    X_te_s = scaler.transform(X_test[:, list(best_combo)])
    model_final.fit(X_tr_s, y_train)
    pred = model_final.predict(X_te_s)[0]

    return {"fold": fold_num, "y_true": y_test[0], "y_pred": pred,
            "model": best_model_name, "combo": best_combo,
            "inner_qwk": best["qwk"], "inner_accuracy": best["accuracy"],
            "inner_mae": best["mae"], "inner_acc_pm1": best["acc_pm1"]}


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
            if "qwk" not in df.columns:
                raise KeyError(
                    f"Sheet '{sheet}' in '{latest}' has no 'qwk' column. Rerun pipeline_data_1.py "
                    f"to regenerate this results file before validating."
                )
            row = df.loc[df["qwk"].idxmax()]
            if best_row is None or row["qwk"] > best_row["qwk"]:
                best_row = row
    if best_row is None:
        raise ValueError(f"No 'N=k' sheet with data found in '{latest}'.")
    return {
        "qwk": float(best_row["qwk"]),
        "accuracy": float(best_row["accuracy"]),
        "mae": float(best_row["mae"]),
        "acc_pm1": float(best_row["acc_pm1"]),
    }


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


def permutation_test_checkpointed(X_imp, y_arr, models_dict, real_best_qwk,
                                   n_permutations, presc_top_n, use_lasso, beam_width, n_max,
                                   random_state=42, n_jobs=N_JOBS, batch_size=CHECKPOINT_BATCH_SIZE):
    done = _load_perm_checkpoint()  # {perm_index: {"qwk":..., "accuracy":..., "mae":..., "acc_pm1":..., "spearman":...}}
    remaining = [i for i in range(n_permutations) if i not in done]

    n_workers = effective_n_jobs(n_jobs)
    print(f"  Effective n_jobs = {n_workers} (out of {os.cpu_count()} cores available)")
    print(f"  {len(done)} permutations already computed, {len(remaining)} remaining.")

    t_start = time.time()
    print(f"  Start : {fmt_time(t_start)}  |  batch_size={batch_size}  |  n_jobs={n_jobs}")

    for batch_start in range(0, len(remaining), batch_size):
        batch_indices = remaining[batch_start:batch_start + batch_size]
        t_batch = time.time()
        batch_results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            delayed(_permutation_job)(
                i, X_imp, y_arr, models_dict, presc_top_n, use_lasso, beam_width, n_max, random_state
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

    null_qwks     = np.array([done[i]["qwk"] for i in range(n_permutations)])
    null_accs     = np.array([done[i]["accuracy"] for i in range(n_permutations)])
    null_maes     = np.array([done[i]["mae"] for i in range(n_permutations)])
    null_acc_pm1s = np.array([done[i]["acc_pm1"] for i in range(n_permutations)])
    null_spearmans = np.array([done[i]["spearman"] for i in range(n_permutations)])

    # Ranking criterion = QWK: the p-value tests whether the real best QWK
    # beats what label-shuffling alone can achieve.
    p_value = (np.sum(null_qwks >= real_best_qwk) + 1) / (n_permutations + 1)

    print(f"\nReal QWK (from saved report)                     : {real_best_qwk:.3f}")
    print(f"Null QWK - mean +/- std                          : {null_qwks.mean():.3f} +/- {null_qwks.std():.3f}")
    print(f"Null QWK - max over {n_permutations} permutations           : {null_qwks.max():.3f}")
    print(f"p-value                                          : {p_value:.4f}")
    print(f"(secondary) Null accuracy - mean +/- std         : {null_accs.mean():.2f}% +/- {null_accs.std():.2f}%")
    print(f"(secondary) Null MAE - mean +/- std              : {null_maes.mean():.2f} +/- {null_maes.std():.2f}")
    print(f"(secondary) Null Spearman rho - mean +/- std     : {null_spearmans.mean():.3f} +/- {null_spearmans.std():.3f}")
    return null_qwks, null_accs, null_maes, null_acc_pm1s, null_spearmans, p_value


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


def nested_cv_checkpointed(X_imp, y_arr, sample_ids_arr, models_dict,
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
                X_imp, y_arr, models_dict, presc_top_n, use_lasso, beam_width, n_max, random_state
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
                abs_err = abs(r["y_pred"] - r["y_true"])
                status = "OK" if abs_err == 0 else ("~OK(±1)" if abs_err == 1 else "FAIL")
                print(f"    Fold {fold_num:02d}/{n_folds}  sample={sample_ids_arr[fold_num-1]}  "
                      f"y_true={r['y_true']}  y_pred={r['y_pred']}  [{status}]  model={r['model']}  "
                      f"inner_qwk={r['inner_qwk']:.3f}  inner_acc={r['inner_accuracy']:.1f}%")

    t_end = time.time()
    duration = time.strftime("%H:%M:%S", time.gmtime(t_end - t_start))
    print(f"  End   : {fmt_time(t_end)}  |  Total duration (this run) : {duration}")

    y_true_all, y_pred_all, chosen = [], [], []
    for fold_num in range(1, n_folds + 1):
        r = done[fold_num]
        y_true_all.append(r["y_true"])
        y_pred_all.append(r["y_pred"])
        if r["y_pred"] is not None:
            chosen.append((r["model"], r["combo"], r["inner_qwk"], r["inner_accuracy"],
                           r["inner_mae"], r["inner_acc_pm1"]))

    valid = [(p, t) for p, t in zip(y_pred_all, y_true_all) if p is not None]
    valid_preds = np.array([p for p, t in valid])
    valid_trues = np.array([t for p, t in valid])

    nested_accuracy = float((valid_preds == valid_trues).mean() * 100)
    nested_mae      = float(np.abs(valid_preds - valid_trues).mean())
    nested_acc_pm1  = float((np.abs(valid_preds - valid_trues) <= 1).mean() * 100)
    try:
        nested_qwk = float(cohen_kappa_score(valid_trues, valid_preds, weights="quadratic"))
    except Exception:
        nested_qwk = float("nan")
    try:
        nested_spearman = float(spearmanr(valid_trues, valid_preds).correlation)
    except Exception:
        nested_spearman = float("nan")

    print(f"\n=== Nested CV (unbiased estimate) — QWK: {nested_qwk:.3f}  |  Accuracy: {nested_accuracy:.2f}%  "
          f"|  MAE: {nested_mae:.2f}  |  Acc±1: {nested_acc_pm1:.1f}% ===")
    return (nested_qwk, nested_accuracy, nested_mae, nested_acc_pm1, nested_spearman,
            y_true_all, y_pred_all, chosen)


def build_fold_table(y_true_all, y_pred_all, sample_ids_arr, chosen, all_features):
    rows = []
    fold = 0
    for y_true, y_pred in zip(y_true_all, y_pred_all):
        model_name, combo, inner_qwk, inner_acc, inner_mae, inner_acc_pm1 = (None,) * 6
        if y_pred is not None and fold < len(chosen):
            model_name, combo, inner_qwk, inner_acc, inner_mae, inner_acc_pm1 = chosen[fold]
        abs_error = abs(y_true - y_pred) if y_pred is not None else None
        rows.append({
            "fold": fold + 1,
            "sample_id": sample_ids_arr[fold] if fold < len(sample_ids_arr) else None,
            "y_true": y_true,
            "y_pred": y_pred,
            "abs_error": abs_error,
            "correct": (y_true == y_pred) if y_pred is not None else False,
            "within_pm1": (abs_error is not None and abs_error <= 1),
            "model": model_name,
            "n_features": len(combo) if combo else None,
            "features": " | ".join(all_features[i] for i in combo) if combo else None,
            "inner_loocv_qwk": inner_qwk,
            "inner_loocv_accuracy": inner_acc,
            "inner_loocv_mae": inner_mae,
            "inner_loocv_acc_pm1": inner_acc_pm1,
        })
        fold += 1
    return pd.DataFrame(rows)


# ==============================================================================
# FEATURE ENGINEERING — data_1 specific. Mirrors pipeline_data_1.py exactly,
# including the 24_to_48 window extending up to and including t48_0.
# ==============================================================================

def build_data_1_features(df_working, target_col):
    """Builds the 24h-period aggregate feature set for data_1 and attaches
    the ordinal target nb_I. Mirrors pipeline_data_1.py."""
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
    data_1 = df_final.copy()

    data_1[target_col], seq_str = build_nb_I_target(df_working)
    data_1["_sequence_str"] = seq_str  # purely informational, never used as a feature

    return data_1


def build_nb_I_target(df_working, raw_type_cols=None, drop_invalid=None):
    """Builds the ordinal target nb_I from the Type_t24/t48/t72/t96 columns.
    Mirrors pipeline_data_1.py — see that file for the full documentation
    of the monotonicity constraint and target construction."""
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

    is_I = (type_matrix == "I").astype(int)
    nb_I = is_I.sum(axis=1)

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
            nb_I = nb_I.where(valid_mask)
        else:
            print("[WARN] -> these samples are kept as-is (DROP_INVALID_SEQUENCES=False).")

    return nb_I, seq_str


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
        # STEP B — FEATURE ENGINEERING (data_1 specific)
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP B — Feature engineering (data_1)")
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

        # ----------------------------------------------------------------
        # STEP C — BUILD X / y / FEATURE MATRIX
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print("STEP C — Building feature matrix and target")
        print("=" * 70)

        y = data_1[TARGET_COL].values.astype(int)
        sample_ids = data_1["Sample_nb"].values

        cols_to_onehot = [col for col in data_1.columns if ("Type" in col and col != TARGET_COL)]
        if "setup" in data_1.columns:
            cols_to_onehot.append("setup")

        df_features = data_1.drop(columns=[TARGET_COL]).copy()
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
        X_full = df_all.values

        X_imputed = pd.DataFrame(X_full, columns=all_features).fillna(
            pd.DataFrame(X_full, columns=all_features).median()
        ).values

        print(f"[INFO] Dataset : {DATASET_TAG}  |  {len(y)} samples  |  {len(all_features)} features  "
              f"|  {N_CLASSES} ordinal classes")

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

        # ----------------------------------------------------------------
        # STEP D — RUN VALIDATION
        # ----------------------------------------------------------------
        print("\n" + "=" * 70)
        print(f"STEP D — Running validation for {DATASET_TAG}")
        print("=" * 70)
        print(f"[INFO] CPU cores available: {os.cpu_count()}  |  N_JOBS configured: {N_JOBS}")

        real_best = load_real_best_metrics(DATASET_TAG, RESULTS_SEARCH_DIR)
        print(f"[INFO] Best real QWK (reference, from saved report)      : {real_best['qwk']:.3f}")
        print(f"[INFO] (secondary) accuracy/MAE/acc±1 of that same combo : "
              f"{real_best['accuracy']:.2f}%  |  {real_best['mae']:.2f}  |  {real_best['acc_pm1']:.1f}%")

        if RUN_PERMUTATIONS:
            print(f"\n--- PERMUTATION TEST ({DATASET_TAG}) ---")
            null_qwks, null_accs, null_maes, null_acc_pm1s, null_spearmans, p_value = permutation_test_checkpointed(
                X_imputed, y, models, real_best["qwk"],
                n_permutations=N_PERMUTATIONS,
                presc_top_n=PERM_PRESCREENING_TOP_N, use_lasso=LASSO_PRESCREENING,
                beam_width=PERM_BEAM_WIDTH, n_max=PERM_N_MAX, random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
            )
        else:
            print(f"\n--- PERMUTATION TEST ({DATASET_TAG}) --- [DISABLED]")
            null_qwks = np.array([])
            null_accs = np.array([])
            null_maes = np.array([])
            null_acc_pm1s = np.array([])
            null_spearmans = np.array([])
            p_value = np.nan

        print(f"\n--- NESTED CROSS-VALIDATION ({DATASET_TAG}) ---")
        (nested_qwk, nested_accuracy, nested_mae, nested_acc_pm1, nested_spearman,
         y_true_all, y_pred_all, chosen) = nested_cv_checkpointed(
            X_imputed, y, sample_ids, models,
            presc_top_n=PERM_PRESCREENING_TOP_N, use_lasso=LASSO_PRESCREENING,
            beam_width=PERM_BEAM_WIDTH, n_max=PERM_N_MAX, random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        )

        print(f"\n{'=' * 60}\nSUMMARY - {DATASET_TAG}\n{'=' * 60}")
        print(f"Real QWK (from saved report)                       : {real_best['qwk']:.3f}")
        if len(null_qwks) > 0:
            print(f"Null QWK mean (label shuffling)                    : {null_qwks.mean():.3f}  (p={p_value:.4f})")
        else:
            print(f"Null QWK mean (label shuffling)                    : [not computed]")
        print(f"Nested CV QWK (unbiased estimate)                  : {nested_qwk:.3f}")
        print(f"Gap real vs nested CV (estimated selection bias)   : {real_best['qwk'] - nested_qwk:.3f} QWK points")
        print(f"(secondary) Real accuracy / MAE / acc±1            : {real_best['accuracy']:.2f}%  |  "
              f"{real_best['mae']:.2f}  |  {real_best['acc_pm1']:.1f}%")
        print(f"(secondary) Nested CV accuracy / MAE / acc±1       : {nested_accuracy:.2f}%  |  "
              f"{nested_mae:.2f}  |  {nested_acc_pm1:.1f}%")
        print(f"(secondary) Nested CV Spearman rho                 : {nested_spearman:.3f}")

        # ----------------------------------------------------------------
        # STEP E — BUILD TABLES AND SAVE CSV / EXCEL
        # ----------------------------------------------------------------
        folds_df = build_fold_table(y_true_all, y_pred_all, sample_ids, chosen, all_features)
        null_df = pd.DataFrame({
            "permutation_index": range(1, len(null_qwks) + 1),
            "null_qwk": null_qwks,
            "null_accuracy": null_accs,
            "null_mae": null_maes,
            "null_acc_pm1": null_acc_pm1s,
            "null_spearman": null_spearmans,
        })

        summary_df = pd.DataFrame([{
            "dataset": DATASET_TAG,
            "n_samples": len(y),
            "n_classes": N_CLASSES,
            "real_best_qwk": real_best["qwk"],
            "real_best_accuracy": real_best["accuracy"],
            "real_best_mae": real_best["mae"],
            "real_best_acc_pm1": real_best["acc_pm1"],
            "null_qwk_mean": null_qwks.mean() if len(null_qwks) > 0 else np.nan,
            "null_qwk_std": null_qwks.std() if len(null_qwks) > 0 else np.nan,
            "null_qwk_max": null_qwks.max() if len(null_qwks) > 0 else np.nan,
            "p_value": p_value,
            "nested_cv_qwk": nested_qwk,
            "nested_cv_accuracy": nested_accuracy,
            "nested_cv_mae": nested_mae,
            "nested_cv_acc_pm1": nested_acc_pm1,
            "nested_cv_spearman": nested_spearman,
            "selection_bias_gap_qwk": real_best["qwk"] - nested_qwk,
            "selection_bias_gap_accuracy": real_best["accuracy"] - nested_accuracy,
            "n_permutations": N_PERMUTATIONS if RUN_PERMUTATIONS else 0,
        }])

        config_df = pd.DataFrame([
            {"parameter": "input_csv_path", "value": str(Path(INPUT_CSV_PATH).resolve())},
            {"parameter": "raw_type_cols", "value": ", ".join(RAW_TYPE_COLS)},
            {"parameter": "n_classes", "value": N_CLASSES},
            {"parameter": "drop_invalid_sequences", "value": DROP_INVALID_SEQUENCES},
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