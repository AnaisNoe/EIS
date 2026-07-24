# ML-BASED EIS COATING DEGRADATION PREDICTION

This repository focuses on predicting the degradation type of epoxy-amine metal coatings from Electrochemical Impedance Spectroscopy (EIS) data using linear machine learning models. It implements an almost-exhaustive feature selection pipeline (prescreening → exhaustive/beam search → validation) over two datasets with different prediction targets (binary and ordinal). A final validation step (permutation test + nested LOOCV) is applied to assess whether results generalize or reflect overfitting by feature selection.

## Project Structure

```plaintext
ML_EIS/
│
├── data/
│   ├── data_cleaning/                        # Scripts for cleaning raw EIS data
│   ├── raw_csv_files_full/                   # Raw EIS data – full feature set
│   ├── raw_csv_files_metal/                  # Raw EIS data – metal subset
│   ├── EIS_full_concatenated_data.csv        # Concatenated full dataset
│   ├── EIS_full_data_copy_for_work.xlsx      # Working copy of the full dataset
│   ├── EIS_full_original_data.xlsx           # Original full dataset
│   ├── EIS_metal_concatenated_data.csv       # Concatenated metal dataset
│   ├── EIS_metal_data_copy_for_work.xlsx     # Working copy of the metal dataset
│   ├── EIS_metal_original_data.xlsx          # Original metal dataset
│   ├── EIS_free_film_original_data.xlsx      # Original free film dataset
│   ├── plot_coating_type_distribution.py     # Plot class distribution across samples
│   └── plot_Rc_graph.py                      # Plot coating resistance (Rc) over time
│
├── graphes/                                  # Exploratory and unidimensional analysis plots
│   ├── graphes_Rc/                           # Rc plots – full dataset
│   ├── graphes_Rc_even/                      # Rc plots – even samples
│   ├── graphes_Rc_metal/                     # Rc plots – metal dataset
│   ├── unidimensionnal_analysis/             # Per-feature distribution and analysis plots
│   └── coating_type_distribution.png         # Class distribution overview
│
├── pipeline/                                 # Core ML pipeline scripts
│
├── results/metal_only/
│   ├── data_0_results/                       # Exhaustive + beam search results for data_0
│   ├── data_0_(50features)_results/          # Variant with 50-feature prescreening for data_0
│   ├── data_1_results/                       # Exhaustive + beam search results for data_1
│   ├── excel/                                # Summary Excel exports of pipeline results
│   ├── log_cleaning.py                       # Script to clean and filter result logs
│   ├── validate/                             # Validation runner scripts
│   └── validation_results/
│       ├── checkpoints/                      # Intermediate saves during nested CV
│       ├── data_0/                           # Permutation test + nested LOOCV outputs for data_0
│       └── data_1/                           # Permutation test + nested LOOCV outputs for data_1
│
├── rapport/                                  # Report source files
│   ├── english_ressources/
│   ├── figures/
│   ├── pdf/
│   └── writing/
│
├── ressources/                               # Reference papers and external resources
└── README.md
```

## Running the Project

### Prescreening

* The feature space (44 features) is reduced via **Mutual Information + ANOVA** (top-30 combined score) and **Lasso** (non-zero coefficients only). The prescreened pool is the union of both selections.
* Results in 31 features for data_0 and 36 features for data_1.

### Feature Combination Search

* Use the scripts in `pipeline/` to run the **almost exhaustive search pipeline**
* Results are saved to `results/metal_only/`.

### Validation

* Run the scripts in `results/metal_only/validate/` to perform the **permutation test** (100 shuffles, null distribution of MCC / QWK) and **nested LOOCV** (out-of-sample performance estimate).
* Outputs are saved to `results/metal_only/validation_results/`.

## Prediction Targets

* **data_0 (binary)**: coating type at t = 96h — Intact (I) or Defective (D). Metrics: accuracy, balanced accuracy, sensitivity, specificity, MCC, AUC-ROC, AUC-PR.
* **data_1 (ordinal)**: number of Intact periods across the full experiment (0 to 4). Metrics: accuracy, accuracy ±1, MAE, QWK.

## Notes for Reuse or Extension

* Pipeline results are stored in `results/metal_only/data_0_results/` and `data_1_results/`. A variant with 50 prescreened features is available in `data_0_(50features)_results/`.
* Validation outputs (permutation null distributions and nested LOOCV predictions) are stored in `validation_results/data_0/` and `validation_results/data_1/`.
* The pipeline sets `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and related environment variables at the top of each script to avoid thread oversubscription during parallelised exhaustive search loops.
* `log_cleaning.py` can be used to filter and reformat raw result logs before analysis.

## Dependencies

The project uses the following libraries:

* `numpy`, `pandas`, `scipy` — data manipulation and statistics (`scipy.stats.spearmanr`)
* `matplotlib` — plotting (non-interactive backend: `Agg`)
* `scikit-learn`
  * `LogisticRegression`, `RidgeClassifier`, `LinearSVC`, `DummyClassifier`
  * `mutual_info_classif`, `f_classif` for prescreening
  * `StandardScaler`, `LabelEncoder` for preprocessing
  * `LeaveOneOut` for cross-validation
  * `accuracy_score`, `balanced_accuracy_score`, `matthews_corrcoef`, `confusion_matrix`, `roc_auc_score`, `average_precision_score`, `cohen_kappa_score` for evaluation
  * `clone`, `BaseEstimator`, `ClassifierMixin` for the custom ordinal classifier wrapper
* `joblib` — parallelisation of exhaustive search loops (`Parallel`, `delayed`)
* `pytest` — unit tests for pipeline components
* `pickle`, `pathlib`, `glob`, `itertools`, `collections` — standard library utilities

## Authors

A. Noë-Achour¹, W. Intaphan², L. Mezeix³

¹ INSA de Toulouse, 135 Avenue de Rangueil, 31077 Toulouse, France  
² Department of Advanded Materials Engineering, Faculty of Engineering, Burapha University, 169 Long-Hard Bangsaen Road Chonburi 20131, Thailand
³ Faculty of Engineering, Burapha University, 169 Long-Hard Bangsaen Road, Chonburi 20131, Thailand