"""
Analyse combinée des fichiers de résultats (A MODIFIER)
(data_0_1, data_1, data_2, data_2_1, data_2_2, data_3, data_3_1)
==================================================================================================

data_0 est EXCLU volontairement de cette analyse : ce pipeline utilisait des valeurs de
Type_ti antérieures à t96, ce qui n'est plus souhaité. Les seules cibles désormais retenues
sont Type_t48, Type_t96, ou le tuple (Type_t24, Type_t48, Type_t72, Type_t96). Même si un
fichier data_0_*.xlsx traîne encore dans le dossier d'entrée, le script l'ignore explicitement.

On exclut aussi data_0_1 et data_1 car il travaille sur des les features de t0 à t96. On ne
garde que les pipelines qui utilisent des features de t0 à t48, pour que la prédiction soit
réalisable en pratique (t48 étant le dernier point de mesure disponible pour prédire Type_t96).

Chaque fichier xlsx contient :
  - Des feuilles "N=2", "N=3", "N=4", "N=5" : toutes les combinaisons de features testées
    pour ce nombre de features, avec colonnes :
        dataset, model, n_features, accuracy, features, misclassified
    (features = liste de noms séparés par " | ")
  - Des feuilles "consN=2" ... "consN=5" : récurrence des features dans les meilleures
    combinaisons pour ce N, colonnes : Récurrence ("x/total"), Feature

Description des sources (7 au total) :
  - data_0_1 : 24h period - no type (I/D) features - all features
  - data_1   : output = (Type_t24, Type_t48, Type_t72, Type_t96) + 24 et 48h period features
  - data_2   : from t0 to t48 - output = Type_t48
  - data_2_1 : data_2 + output = (Type_t24, Type_t48, Type_t72, Type_t96)
  - data_2_2 : from t0 to t48 - output = Type_t96
  - data_3   : from t0 to t48 - 24h periods, output = (Type_t24, Type_t48, Type_t72, Type_t96), sans features CPEc
  - data_3_1 : from t0 to t48 - comme data_3 mais target = Type_t96

IMPORTANT — deux familles de pipelines, pas directement comparables :
  - "classification" (data_0_1, data_2, data_2_2, data_3_1) : modèles Logistic Regression (L2),
    Ridge Classifier, Lasso Equivalent (L1), Linear SVM. La cible est une valeur Type_tXX
    unique (encodage ordinal = nombre de caractères 'I').
  - "ordinal_regression" (data_1, data_2_1, data_3, fichiers "*_ordinal_*") : modèles
    Linear SVR, Ridge Regression, Lasso Regression, entraînés sur la cible tuple
    (Type_t24, Type_t48, Type_t72, Type_t96) encodée ordinalement (séquences D/I
    monotones -> classe 1-5). "Type" est ici la CIBLE, donc les features "Type_avg_*"
    en sont naturellement absentes des prédicteurs.
  L'accuracy est donc calculée sur deux tâches différentes : les comparer telles
  quelles dans un même classement serait trompeur. Le script les distingue partout
  via la colonne 'pipeline_type', déduite automatiquement du nom de fichier.

Ce script :
  1. Charge tous les fichiers d'un dossier (peu importe le suffixe de date dans le nom),
     en excluant explicitement toute source "data_0", "data_0_1" et "data_1" (voir plus haut).
  2. Identifie la "source" (data_0_1, data_1, data_2, data_2_1, data_2_2, data_3, data_3_1)
     via le nom du fichier (plus fiable que la colonne interne 'dataset', qui peut être
     identique entre variantes d'un même pipeline), et le 'pipeline_type' (classification
     vs ordinal_regression).
  3. Combine tout en deux DataFrames maîtres : résultats bruts + récurrences consN.
  4. Calcule une série d'analyses : meilleur modèle, meilleures combinaisons de features,
     variables les plus utilisées, stabilité inter-source, accuracy vs n_features, etc.
     — globalement et séparément par pipeline_type quand c'est pertinent.
  5. Exporte tout dans un unique fichier Excel multi-feuilles + résumé imprimé en console.

Usage :
    python analyze_all_results.py /chemin/vers/dossier_avec_les_xlsx [--out rapport.xlsx]

Si aucun dossier n'est donné, le script cherche dans le dossier courant.
"""

import argparse
import glob
import os
import re
import sys
from collections import Counter

import pandas as pd

# ----------------------------------------------------------------------------
# 1. Chargement et identification des sources
# ----------------------------------------------------------------------------

# Ordre attendu des 7 pipelines retenus (sert aussi à trier les sorties de façon lisible)
EXPECTED_SOURCES = ["data_2_2", "data_3_1"]

# Sources explicitement exclues de l'analyse (cibles utilisant des Type_ti < t96 : plus voulu)
EXCLUDED_SOURCES = {"data_0", "data_0_1", "data_1", "data_2", "data_2_1", "data_3"}

# Le nom de fichier ressemble à : data_0_1_results_20260630_121928.xlsx
#                              ou : data_1_ordinal_results_20260630_131429.xlsx
# On capture le label de source (sans le "_ordinal") + un flag séparé pour la variante ordinale.
SOURCE_RE = re.compile(r"^(data_\d+(?:_\d+)?)(_ordinal)?_results")

# Modèles de classification (accuracy = % bien classé, cible = classe D/I ou binaire)
CLASSIFICATION_MODELS = {
    "Logistic Regression (L2)", "Ridge Classifier", "Lasso Equivalent (L1)", "Linear SVM",
}
# Modèles de régression sur cible ordinale encodée (D/I monotone -> classe 1-5),
# accuracy = % de prédictions arrondies tombant exactement sur la bonne classe
ORDINAL_REGRESSION_MODELS = {
    "Linear SVR", "Ridge Regression", "Lasso Regression",
}


def find_source_label(filename: str) -> str:
    base = os.path.basename(filename)
    m = SOURCE_RE.match(base)
    if m:
        return m.group(1)
    # fallback : nom du fichier sans extension
    return os.path.splitext(base)[0]


def find_pipeline_type(filename: str) -> str:
    base = os.path.basename(filename)
    m = SOURCE_RE.match(base)
    if m and m.group(2):
        return "ordinal_regression"
    return "classification"


def load_workbook_results(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lit un fichier xlsx et renvoie (résultats_bruts, récurrences) avec colonnes
    'source' et 'pipeline_type' (classification vs ordinal_regression)."""
    source = find_source_label(path)
    pipeline_type = find_pipeline_type(path)
    xls = pd.ExcelFile(path)

    raw_frames = []
    for sheet in xls.sheet_names:
        m = re.fullmatch(r"N=(\d+)", sheet)
        if not m:
            continue
        n = int(m.group(1))
        df = pd.read_excel(xls, sheet_name=sheet)
        df["N"] = n
        df["source"] = source
        df["pipeline_type"] = pipeline_type
        raw_frames.append(df)

    cons_frames = []
    for sheet in xls.sheet_names:
        m = re.fullmatch(r"consN=(\d+)", sheet)
        if not m:
            continue
        n = int(m.group(1))
        df = pd.read_excel(xls, sheet_name=sheet)
        df["N"] = n
        df["source"] = source
        df["pipeline_type"] = pipeline_type
        cons_frames.append(df)

    raw = pd.concat(raw_frames, ignore_index=True) if raw_frames else pd.DataFrame()
    cons = pd.concat(cons_frames, ignore_index=True) if cons_frames else pd.DataFrame()
    return raw, cons


def load_all(folder: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_paths = sorted(glob.glob(os.path.join(folder, "*_results_*.xlsx")))
    if not all_paths:
        # fallback: tout .xlsx du dossier
        all_paths = sorted(glob.glob(os.path.join(folder, "*.xlsx")))
    if not all_paths:
        sys.exit(f"Aucun fichier .xlsx trouvé dans {folder}")

    # On exclut explicitement toute source listée dans EXCLUDED_SOURCES (data_0),
    # même si le fichier est encore présent dans le dossier.
    paths, skipped = [], []
    for p in all_paths:
        if find_source_label(p) in EXCLUDED_SOURCES:
            skipped.append(p)
        else:
            paths.append(p)
    if not paths:
        sys.exit(f"Aucun fichier .xlsx valide trouvé dans {folder} (tout était exclu)")

    all_raw, all_cons = [], []
    found_sources = []
    for p in paths:
        raw, cons = load_workbook_results(p)
        src = find_source_label(p)
        found_sources.append(src)
        all_raw.append(raw)
        all_cons.append(cons)

    print(f"Fichiers chargés ({len(paths)}) :")
    for p, s in zip(paths, found_sources):
        print(f"  - {os.path.basename(p)}  ->  source = '{s}'")
    if skipped:
        print(f"\nFichiers ignorés volontairement (source exclue {EXCLUDED_SOURCES}) :")
        for p in skipped:
            print(f"  - {os.path.basename(p)}")
    missing = [s for s in EXPECTED_SOURCES if s not in found_sources]
    if missing:
        print(f"\n  /!\\ Sources attendues manquantes : {missing}")

    raw_df = pd.concat(all_raw, ignore_index=True)
    cons_df = pd.concat(all_cons, ignore_index=True)

    # Nettoyage : split de la colonne features en liste
    raw_df["features_list"] = raw_df["features"].astype(str).str.split(r"\s*\|\s*")

    return raw_df, cons_df


# ----------------------------------------------------------------------------
# 2. Analyses
# ----------------------------------------------------------------------------

def best_overall(raw_df: pd.DataFrame, top_k: int = 30) -> pd.DataFrame:
    """Les meilleures combinaisons, toutes sources/N confondus, triées par accuracy
    puis par nombre de features (parcimonie) en cas d'égalité."""
    cols = ["source", "N", "model", "n_features", "accuracy", "features"]
    return (
        raw_df[cols]
        .sort_values(["accuracy", "n_features"], ascending=[False, True])
        .head(top_k)
        .reset_index(drop=True)
    )


def best_by_pipeline_type(raw_df: pd.DataFrame, top_k: int = 20) -> pd.DataFrame:
    """Meilleures combinaisons séparément pour les pipelines de classification
    (Logistic/Ridge/Lasso/SVM classifiers) et les pipelines de régression ordinale
    (SVR/Ridge/Lasso Regression). Les deux familles n'ont pas la même tâche ni la
    même échelle de difficulté : les comparer directement en un seul classement
    serait trompeur, donc on les sépare ici."""
    cols = ["pipeline_type", "source", "N", "model", "n_features", "accuracy", "features"]
    frames = []
    for ptype, sub in raw_df.groupby("pipeline_type"):
        frames.append(
            sub[cols].sort_values(["accuracy", "n_features"], ascending=[False, True]).head(top_k)
        )
    return pd.concat(frames, ignore_index=True)


def best_per_source(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Meilleure combinaison (accuracy max, puis n_features min) pour chaque source."""
    idx = (
        raw_df.sort_values(["accuracy", "n_features"], ascending=[False, True])
        .groupby("source")
        .head(1)
        .sort_values("source")
    )
    return idx[["source", "N", "model", "n_features", "accuracy", "features"]].reset_index(drop=True)


def model_performance(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Statistiques d'accuracy par modèle (global + par source), pour juger de la
    robustesse d'un modèle et pas seulement de son meilleur score isolé."""
    g = raw_df.groupby("model")["accuracy"]
    summary = g.agg(
        n_combinations="count",
        accuracy_mean="mean",
        accuracy_median="median",
        accuracy_std="std",
        accuracy_max="max",
        pct_at_100=lambda s: (s == 100).mean() * 100,
    ).round(3)
    return summary.sort_values("accuracy_mean", ascending=False)


def model_performance_by_source(raw_df: pd.DataFrame) -> pd.DataFrame:
    g = raw_df.groupby(["source", "model"])["accuracy"]
    summary = g.agg(
        n_combinations="count",
        accuracy_mean="mean",
        accuracy_max="max",
        pct_at_100=lambda s: (s == 100).mean() * 100,
    ).round(3)
    return summary.reset_index()


def accuracy_vs_nfeatures(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Vérifie si accuracy augmente avec n_features (risque d'overfitting si oui de
    façon disproportionnée) — utile pour arbitrer le meilleur compromis parcimonie/perf."""
    g = raw_df.groupby(["pipeline_type", "source", "N"])["accuracy"]
    return g.agg(
        n_combinations="count", accuracy_mean="mean", accuracy_max="max", accuracy_min="min"
    ).round(3).reset_index()


def feature_frequency_from_consN(cons_df: pd.DataFrame) -> pd.DataFrame:
    """Agrège la récurrence des features (déjà calculée par le pipeline dans consN=k)
    à travers toutes les sources et tous les N, pour un classement global."""
    df = cons_df.copy()
    # Récurrence format "x/total" -> on extrait x et total
    split = df["Récurrence"].astype(str).str.split("/", expand=True)
    df["count"] = pd.to_numeric(split[0], errors="coerce")
    df["total"] = pd.to_numeric(split[1], errors="coerce")
    df["rate"] = df["count"] / df["total"]

    agg = df.groupby("Feature").agg(
        appearances_pondérées=("count", "sum"),
        rate_moyen=("rate", "mean"),
        nb_sources_N_distincts=("source", "count"),
        sources=("source", lambda s: sorted(set(s))),
        N_values=("N", lambda s: sorted(set(s))),
    ).round(4)
    return agg.sort_values("appearances_pondérées", ascending=False)


def feature_frequency_from_top_combos(raw_df: pd.DataFrame, top_pct: float = 0.05) -> pd.DataFrame:
    """Alternative indépendante du pipeline consN : prend le top X% des combinaisons
    (par accuracy, toutes sources/N confondues) et compte combien de fois chaque
    feature individuelle y apparaît. Sert de vérification croisée avec consN."""
    n = max(1, int(len(raw_df) * top_pct))
    top = raw_df.sort_values("accuracy", ascending=False).head(n)
    counter = Counter()
    for feats in top["features_list"]:
        counter.update(feats)
    out = pd.DataFrame(counter.items(), columns=["Feature", "count_in_top_combos"])
    out["pct_of_top_combos"] = (out["count_in_top_combos"] / n * 100).round(2)
    return out.sort_values("count_in_top_combos", ascending=False).reset_index(drop=True)


def feature_frequency_by_pipeline_type(cons_df: pd.DataFrame) -> pd.DataFrame:
    """Comme feature_frequency_from_consN mais séparé par pipeline_type : dans les
    pipelines de classification, les features 'Type_avg_*' sont utilisées comme
    prédicteurs ; dans les pipelines de régression ordinale, 'Type' est la cible donc
    ces features en sont naturellement absentes. Mélanger les deux fausserait le
    classement global des variables les plus utilisées."""
    df = cons_df.copy()
    split = df["Récurrence"].astype(str).str.split("/", expand=True)
    df["count"] = pd.to_numeric(split[0], errors="coerce")
    df["total"] = pd.to_numeric(split[1], errors="coerce")
    df["rate"] = df["count"] / df["total"]

    agg = df.groupby(["pipeline_type", "Feature"]).agg(
        appearances_pondérées=("count", "sum"),
        rate_moyen=("rate", "mean"),
        nb_sources_N_distincts=("source", "count"),
    ).round(4)
    return agg.sort_values(["pipeline_type", "appearances_pondérées"], ascending=[True, False])


def cross_source_feature_stability(cons_df: pd.DataFrame, min_rate: float = 0.3) -> pd.DataFrame:
    """Features qui reviennent fréquemment (rate >= min_rate) dans PLUSIEURS sources
    différentes : ce sont les variables les plus "robustes", pas juste favorisées par
    un pipeline particulier."""
    df = cons_df.copy()
    split = df["Récurrence"].astype(str).str.split("/", expand=True)
    df["count"] = pd.to_numeric(split[0], errors="coerce")
    df["total"] = pd.to_numeric(split[1], errors="coerce")
    df["rate"] = df["count"] / df["total"]

    frequent = df[df["rate"] >= min_rate]
    pivot = (
        frequent.groupby(["pipeline_type", "Feature"])
        .agg(nb_sources_ou_apparait=("source", "nunique"), sources=("source", lambda s: sorted(set(s))))
        .sort_values(["pipeline_type", "nb_sources_ou_apparait"], ascending=[True, False])
    )
    return pivot


def feature_count_distribution(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Distribution du nombre de features utilisées par les modèles les plus performants
    (top 1% en accuracy, par pipeline_type) — pour voir si le meilleur compromis se situe
    plutôt à N=2, 3, 4 ou 5, et si ça diffère entre classification et régression ordinale."""
    frames = []
    for ptype, sub in raw_df.groupby("pipeline_type"):
        n = max(1, int(len(sub) * 0.01))
        top = sub.sort_values("accuracy", ascending=False).head(n)
        dist = top["N"].value_counts().sort_index().rename_axis("N").reset_index(name="count_in_top_1pct")
        dist.insert(0, "pipeline_type", ptype)
        frames.append(dist)
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# 3. Export
# ----------------------------------------------------------------------------

def export_report(out_path: str, raw_df: pd.DataFrame, cons_df: pd.DataFrame) -> None:
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        best_overall(raw_df, top_k=50).to_excel(writer, sheet_name="Top50_combos_global", index=False)
        best_by_pipeline_type(raw_df, top_k=20).to_excel(writer, sheet_name="Top20_par_pipeline_type", index=False)
        best_per_source(raw_df).to_excel(writer, sheet_name="Meilleur_par_source", index=False)
        model_performance(raw_df).to_excel(writer, sheet_name="Perf_par_modele")
        model_performance_by_source(raw_df).to_excel(writer, sheet_name="Perf_modele_x_source", index=False)
        accuracy_vs_nfeatures(raw_df).to_excel(writer, sheet_name="Accuracy_vs_N", index=False)
        feature_frequency_from_consN(cons_df).to_excel(writer, sheet_name="Features_top_consN")
        feature_frequency_by_pipeline_type(cons_df).to_excel(writer, sheet_name="Features_top_par_pipeline")
        feature_frequency_from_top_combos(raw_df).to_excel(writer, sheet_name="Features_top_combos", index=False)
        cross_source_feature_stability(cons_df).to_excel(writer, sheet_name="Features_stables_multi_source")
        feature_count_distribution(raw_df).to_excel(writer, sheet_name="Distribution_N_top1pct", index=False)
        raw_df.drop(columns=["features_list"]).to_excel(writer, sheet_name="Donnees_brutes_combinees", index=False)
        cons_df.to_excel(writer, sheet_name="Donnees_brutes_consN", index=False)
    print(f"\nRapport exporté : {out_path}")


# ----------------------------------------------------------------------------
# 4. Résumé console
# ----------------------------------------------------------------------------

def print_summary(raw_df: pd.DataFrame, cons_df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("RÉSUMÉ RAPIDE")
    print("=" * 70)

    print(f"\nTotal combinaisons analysées : {len(raw_df)}")
    print(f"Sources : {sorted(raw_df['source'].unique())}")
    print(f"Pipeline types : {sorted(raw_df['pipeline_type'].unique())}")
    print(f"Modèles : {sorted(raw_df['model'].unique())}")
    print(f"N testés : {sorted(raw_df['N'].unique())}")

    print("\n--- Meilleure combinaison par pipeline_type ---")
    for ptype, sub in raw_df.groupby("pipeline_type"):
        best = sub.sort_values(["accuracy", "n_features"], ascending=[False, True]).iloc[0]
        print(f"  [{ptype}] Source={best['source']}  N={best['N']}  Modèle={best['model']}  "
              f"Accuracy={best['accuracy']:.2f}%  Features=[{best['features']}]")

    print("\n--- Classement des modèles (accuracy moyenne, toutes combinaisons) ---")
    print(model_performance(raw_df)[["n_combinations", "accuracy_mean", "accuracy_max", "pct_at_100"]])

    print("\n--- Top 10 features par pipeline_type (pondéré, via consN) ---")
    print(feature_frequency_by_pipeline_type(cons_df).groupby("pipeline_type").head(10))

    print("\n--- Top 10 features (vérif indépendante, top 5% combos par accuracy, toutes sources) ---")
    print(feature_frequency_from_top_combos(raw_df).head(10))


# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", default="../.", help="Dossier contenant les 6 fichiers xlsx")
    parser.add_argument("--out", default="rapport_analyse_combinee.xlsx", help="Nom du fichier de sortie")
    args = parser.parse_args()

    raw_df, cons_df = load_all(args.folder)
    print_summary(raw_df, cons_df)
    export_report(args.out, raw_df, cons_df)


if __name__ == "__main__":
    main()