"""
Script pour supprimer les lignes contenant le caractère ░ d'un fichier .txt
et créer une copie nettoyée dans un dossier de sortie choisi.

Le nom du fichier de sortie insère "_clean" juste avant le timestamp final.
Exemple :
  data_0_(50features)_results_20260707_143434.txt
  -> data_0_(50features)_results_clean_20260707_143434.txt
"""

import re
from pathlib import Path

# ===================== PARAMÈTRES À MODIFIER =====================
INPUT_FILE = "./data_1_results/data_1_results_20260709_121748.txt"  # chemin vers le fichier source
OUTPUT_DIR = "./data_1_results"
# ===================================================================

CHAR_TO_FILTER = "░"

# Motif pour repérer un timestamp final du type _YYYYMMDD_HHMMSS avant l'extension
TIMESTAMP_PATTERN = re.compile(r"_(\d{8}_\d{6})$")


def build_clean_filename(input_path: Path) -> str:
    """
    Construit le nom du fichier nettoyé en insérant '_cl' après le
    timestamp final (_YYYYMMDD_HHMMSS), s'il est présent.
    Sinon, ajoute simplement '_cl' à la fin du nom (avant l'extension).
    """
    stem = input_path.stem  # nom sans extension
    suffix = input_path.suffix  # extension (.txt)

    match = TIMESTAMP_PATTERN.search(stem)
    if match:
        # On insère "_cl" juste après le timestamp
        prefix = stem[: match.start()]
        timestamp = match.group(1)
        new_stem = f"{prefix}_{timestamp}_cl"
    else:
        # Pas de timestamp détecté -> on ajoute juste _cl à la fin
        new_stem = f"{stem}_cl"

    return f"{new_stem}{suffix}"


def clean_file(input_file: str, output_dir: str) -> Path:
    input_path = Path(input_file)
    output_dir_path = Path(output_dir)

    if not input_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {input_path}")

    output_dir_path.mkdir(parents=True, exist_ok=True)

    output_filename = build_clean_filename(input_path)
    output_path = output_dir_path / output_filename

    total_lines = 0
    kept_lines = 0

    with input_path.open("r", encoding="utf-8", errors="replace") as fin, \
         output_path.open("w", encoding="utf-8", newline="") as fout:
        for line in fin:
            total_lines += 1
            if CHAR_TO_FILTER not in line:
                fout.write(line)
                kept_lines += 1

    removed = total_lines - kept_lines
    print(f"Fichier source   : {input_path}")
    print(f"Fichier nettoyé  : {output_path}")
    print(f"Lignes totales   : {total_lines}")
    print(f"Lignes conservées: {kept_lines}")
    print(f"Lignes supprimées: {removed}")

    return output_path


if __name__ == "__main__":
    clean_file(INPUT_FILE, OUTPUT_DIR)