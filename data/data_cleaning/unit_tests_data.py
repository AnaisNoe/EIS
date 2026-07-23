"""
================================================================================
EIS COATING CLASSIFICATION — UNIT TESTS FOR concatenate_csv_files.py (SYNTHETIC DATA)
================================================================================

WHAT THIS SCRIPT DOES
--------------------------------------------------------------------------------
Unit tests for process_and_concat_csvs() (concatenate_csv_files.py) using a
small, hand-crafted CSV with known values, so every business rule can be
checked against an exact expected output rather than real (and much larger)
data. The synthetic input file exercises:
    - Trailing empty columns (extra semicolons at the end of each line)
    - A timestamp beyond 96h (must be filtered out)
    - A duplicated timestamp that must be kept with _0 / _1 suffixes (24h)
    - A duplicated timestamp where only the first occurrence must be kept
      and must NOT receive a suffix (96h)

How to run:
    pytest unit_tests_data.py
================================================================================
"""
import pytest
import pandas as pd
import os

# Imports the function under test from concatenate_csv_files.py
from concatenate_csv_files import process_and_concat_csvs

@pytest.fixture
def setup_dummy_csvs(tmp_path):
    """
    Creates a temporary CSV file exercising every business rule under test:
    - Trailing extra semicolons at the end of each line
    - Data beyond 96h (must be filtered out)
    - Regular duplicate timestamps to keep, with suffixes (e.g. 24h)
    - Duplicate timestamps at 96h, of which only the first must be kept
    """
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    output_file = tmp_path / "output.csv"
    
    # Dummy data with exact values, used to check data integrity end-to-end
    csv_content = """Time (h);[NaCl];Rs;CPEc T;CPEc P;Rc;CPE ct T;CPE ct P;Rct;R 0.1 EIS;Type;;;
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
    
    # 1. Run the function under test
    process_and_concat_csvs(str(input_dir), str(output_file))
    
    # 2. Load the generated file to check it
    assert output_file.exists(), "The output file was not created by the function."
    df_out = pd.read_csv(output_file, sep=';')
    
    # ---------------------------------------------------------
    # --- STRUCTURAL AND BUSINESS-RULE VERIFICATIONS -----------
    # ---------------------------------------------------------
    
    # A. Basic structure (wide format)
    assert len(df_out) == 1, "The output file must have exactly one row per sample."
    assert df_out['Sample_nb'].iloc[0] == "sample_1", "The sample name must be extracted from the filename."
    
    # B. Filtering of timestamps beyond 96h
    assert 'Rs_t105' not in df_out.columns, "All data beyond 96h must be excluded."
    
    # C. Strict handling of the 96h duplicate
    assert 'Rs_t96' in df_out.columns, "The first 96h row must be kept, named t96."
    assert 'Rs_t96_0' not in df_out.columns, "The _0 suffix must not be used for the 96h timestamp."
    assert 'Rs_t96_1' not in df_out.columns, "The second 96h row must be dropped entirely."
    
    # D. Handling of regular duplicates (e.g. 24h)
    assert 'Rs_t24_0' in df_out.columns, "The first 24h occurrence must be named t24_0."
    assert 'Rs_t24_1' in df_out.columns, "The second 24h occurrence must be named t24_1."
    
    # E. Clean column renaming
    assert 'NaCl_t0' in df_out.columns, "The '[NaCl]' column must be renamed to 'NaCl'."
    assert 'R_0.1_EIS_t0' in df_out.columns, "The 'R 0.1 EIS' column must be correctly formatted with underscores."

    # ---------------------------------------------------------
    # --- EXACT DATA INTEGRITY VERIFICATIONS -------------------
    # ---------------------------------------------------------
    
    # F. Data at t0
    assert df_out['Rs_t0'].iloc[0] == pytest.approx(11.9), "Value altered for Rs_t0"
    assert df_out['CPEc_T_t0'].iloc[0] == pytest.approx(4e-10), "Value altered for CPEc_T_t0"
    assert df_out['Rc_t0'].iloc[0] == 1436.0, "Value altered for Rc_t0"
    assert df_out['Type_t0'].iloc[0] == 'D', "Value altered for Type_t0"

    # G. Data at the first 24h occurrence (t24_0)
    assert df_out['NaCl_t24_0'].iloc[0] == pytest.approx(0.5), "Value altered for NaCl_t24_0"
    assert df_out['Rs_t24_0'].iloc[0] == pytest.approx(10.0), "Value altered for Rs_t24_0"
    assert df_out['Rct_t24_0'].iloc[0] == 7075.0, "Value altered for Rct_t24_0"

    # H. Data at the second 24h occurrence (t24_1)
    assert df_out['NaCl_t24_1'].iloc[0] == pytest.approx(3.5), "Value altered for NaCl_t24_1"
    assert df_out['R_0.1_EIS_t24_1'].iloc[0] == 1219.0, "Value altered for R_0.1_EIS_t24_1"

    # I. Data for the kept 96h row (must be the row with NaCl = 3.5)
    assert df_out['NaCl_t96'].iloc[0] == pytest.approx(3.5), "The wrong 96h row was kept (NaCl should be 3.5)"
    assert df_out['Rct_t96'].iloc[0] == 1160.0, "Value altered for Rct_t96"
    assert df_out['CPEc_P_t96'].iloc[0] == pytest.approx(0.97), "Value altered for CPEc_P_t96"