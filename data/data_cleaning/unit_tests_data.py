import pytest
import pandas as pd
import os

# Import the function from your main script. 
# Replace 'your_script_name' with the actual name of your Python file (without .py)
from concatenate_csv_files import process_and_concat_csvs

@pytest.fixture
def setup_dummy_csvs(tmp_path):
    """
    Crée un fichier CSV temporaire simulant toutes vos contraintes :
    - Des virgules (points-virgules) en trop à la fin des lignes
    - Des données qui dépassent 96h (à ignorer)
    - Des doublons classiques à conserver avec suffixes (ex: 24h)
    - Des doublons sur 96h dont on ne veut garder que le premier
    """
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    output_file = tmp_path / "output.csv"
    
    # Données fictives avec des valeurs exactes pour tester l'intégrité
    csv_content = """Time (h);[NaCl];Rs;CPEc T;CPEc P;Rc;CPE ct T;CPE ct P;Rct;R 0.1 EIS (Ω);Type;;;
    0;0.5;11.9;4e-10;0.97;1436;0.0;0.0;0.0;1992;D;;;
    24;0.5;10.0;5e-10;0.94;4508;5e-8;0.69;7075;1690;D;;;
    24;3.5;4.71;6e-10;0.95;6242;0.0;0.0;0.0;1219;D;;;
    96;3.5;4.71;4e-10;0.97;5186;1e-06;0.62;1160;1077;D;;;
    96;0.5;11.9;3e-10;0.98;1155;3e-06;0.74;1025;3507;D;;;
    105;0.5;11.9;2e-10;1.0;1952;4e-07;0.11;6913;2354;D;;;
    """
    
    file1 = input_dir / "sample_1.csv"
    file1.write_text(csv_content, encoding='utf-8')
    
    return input_dir, output_file


def test_data_processing_rules(setup_dummy_csvs):
    input_dir, output_file = setup_dummy_csvs
    
    # 1. Exécution de votre fonction de nettoyage
    process_and_concat_csvs(str(input_dir), str(output_file))
    
    # 2. Chargement du fichier généré pour le vérifier
    assert output_file.exists(), "Le fichier de sortie n'a pas été créé par la fonction."
    df_out = pd.read_csv(output_file, sep=';')
    
    # ---------------------------------------------------------
    # --- VÉRIFICATIONS STRUCTURELLES ET RÈGLES MÉTIER --------
    # ---------------------------------------------------------
    
    # A. Structure de base (Wide format)
    assert len(df_out) == 1, "Le fichier final doit avoir exactement une ligne par sample."
    assert df_out['Sample_nb'].iloc[0] == "sample_1", "Le nom du sample doit être extrait du nom du fichier."
    
    # B. Filtre des heures > 96
    assert 'Rs_t105' not in df_out.columns, "Toutes les données au-delà de 96h doivent être exclues."
    
    # C. Gestion stricte du doublon de 96h
    assert 'Rs_t96' in df_out.columns, "La première ligne de 96h doit être conservée sous le nom t96."
    assert 'Rs_t96_0' not in df_out.columns, "Le suffixe _0 ne doit pas être utilisé pour 96h."
    assert 'Rs_t96_1' not in df_out.columns, "La deuxième ligne de 96h doit être totalement supprimée."
    
    # D. Gestion des doublons classiques (ex: 24h)
    assert 'Rs_t24_0' in df_out.columns, "Le premier passage à 24h doit être nommé t24_0."
    assert 'Rs_t24_1' in df_out.columns, "Le deuxième passage à 24h doit être nommé t24_1."
    
    # E. Renommage propre des colonnes
    assert 'NaCl_t0' in df_out.columns, "La colonne '[NaCl]' doit être renommée en 'NaCl'."
    assert 'R_0.1_EIS_(Ω)_t0' in df_out.columns, "La colonne 'R 0.1 EIS (Ω)' doit être correctement formatée avec des underscores."

    # ---------------------------------------------------------
    # --- VÉRIFICATIONS DE L'INTÉGRITÉ DES DONNÉES EXACTES ----
    # ---------------------------------------------------------
    
    # F. Données à t0
    assert df_out['Rs_t0'].iloc[0] == pytest.approx(11.9), "Valeur altérée pour Rs_t0"
    assert df_out['CPEc_T_t0'].iloc[0] == pytest.approx(4e-10), "Valeur altérée pour CPEc_T_t0"
    assert df_out['Rc_t0'].iloc[0] == 1436.0, "Valeur altérée pour Rc_t0"
    assert df_out['Type_t0'].iloc[0] == 'D', "Valeur altérée pour Type_t0"

    # G. Données au premier passage 24h (t24_0)
    assert df_out['NaCl_t24_0'].iloc[0] == pytest.approx(0.5), "Valeur altérée pour NaCl_t24_0"
    assert df_out['Rs_t24_0'].iloc[0] == pytest.approx(10.0), "Valeur altérée pour Rs_t24_0"
    assert df_out['Rct_t24_0'].iloc[0] == 7075.0, "Valeur altérée pour Rct_t24_0"

    # H. Données au second passage 24h (t24_1)
    assert df_out['NaCl_t24_1'].iloc[0] == pytest.approx(3.5), "Valeur altérée pour NaCl_t24_1"
    assert df_out['R_0.1_EIS_(Ω)_t24_1'].iloc[0] == 1219.0, "Valeur altérée pour R_0.1_EIS_(Ω)_t24_1"

    # I. Données pour le 96h conservé (qui doit être la ligne avec NaCl = 3.5)
    assert df_out['NaCl_t96'].iloc[0] == pytest.approx(3.5), "La mauvaise ligne 96h a été conservée (NaCl devrait être 3.5)"
    assert df_out['Rct_t96'].iloc[0] == 1160.0, "Valeur altérée pour Rct_t96"
    assert df_out['CPEc_P_t96'].iloc[0] == pytest.approx(0.97), "Valeur altérée pour CPEc_P_t96"
    