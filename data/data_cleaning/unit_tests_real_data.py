"""
================================================================================
EIS COATING CLASSIFICATION — UNIT TESTS FOR concatenate_csv_files.py (TWO REAL SAMPLES)
================================================================================

WHAT THIS SCRIPT DOES
--------------------------------------------------------------------------------
Runs process_and_concat_csvs() (concatenate_csv_files.py) on the real input
folder and spot-checks two representative samples against known reference
values:
    - Sample 1 ("001_2021-11-08"): a file with trailing extra semicolons and
      a duplicated 24h measurement, used to check the delimiter cleanup and
      the tN_0/tN_1 duplicate-labeling logic.
    - Sample 2 ("002_2021-11-23"): a clean but longer file (measurements
      extend to 120h), used to check that the > 96h time filter correctly
      drops everything past the cutoff.

Edit INPUT_FOLDER, sample_1_name, and sample_2_name below if you run this
against a different dataset.

How to run:
    pytest unit_tests_real_data.py
================================================================================
"""
import pytest
import pandas as pd
import os

# Imports the function under test from concatenate_csv_files.py
from concatenate_csv_files import process_and_concat_csvs

# Paths for this test run
INPUT_FOLDER = "../raw_csv_files_full"  # Path to the folder containing the raw CSV files
OUTPUT_FILE = "../EIS_full_concatenated_data_test.csv" # A temporary file dedicated to this test

def test_real_data_processing():
    # 1. Run the function under test on the real input files
    process_and_concat_csvs(INPUT_FOLDER, OUTPUT_FILE)
    
    # 2. Load the generated file
    assert os.path.exists(OUTPUT_FILE), "The output file was not created."
    df_out = pd.read_csv(OUTPUT_FILE, sep=';')
    
    # 3. Extract the rows corresponding to the two reference samples
    sample_1_name = "001_2021-11-08" 
    sample_2_name = "002_2021-11-23"
    
    sample1_data = df_out[df_out['Sample_nb'] == sample_1_name]
    sample2_data = df_out[df_out['Sample_nb'] == sample_2_name]
    
    assert not sample1_data.empty, f"The file {sample_1_name} was not found in the output."
    assert not sample2_data.empty, f"The file {sample_2_name} was not found in the output."
    
    row_s1 = sample1_data.iloc[0]
    row_s2 = sample2_data.iloc[0]

    # --- VERIFICATIONS FOR SAMPLE 1 (The one with extra semicolons) ---
    
    # Validation of time t=0
    assert row_s1['Rs_t0'] == pytest.approx(11.9)
    assert row_s1['R_0.1_EIS_t0'] == pytest.approx(19926000.0)
    
    # Validation of duplicate 24h handling
    assert row_s1['NaCl_t24_0'] == pytest.approx(0.5)
    assert row_s1['Rct_t24_0'] == pytest.approx(70752000.0)
    assert row_s1['NaCl_t24_1'] == pytest.approx(3.5)
    assert row_s1['Rs_t24_1'] == pytest.approx(4.71)
    
    # Validation of 96h (Ensure only the FIRST row was kept)
    assert row_s1['NaCl_t96'] == pytest.approx(3.5)
    assert row_s1['R_0.1_EIS_t96'] == pytest.approx(1077500.0)

    # --- VERIFICATIONS FOR SAMPLE 2 (The clean, but long one) ---
    
    # Validation of time t=0
    assert row_s2['Rs_t0'] == pytest.approx(11.9)
    assert row_s2['R_0.1_EIS_t0'] == pytest.approx(1142600000.0)
    
    # Validation of 96h (Ensure only the FIRST row was kept here as well)
    assert row_s2['NaCl_t96'] == pytest.approx(3.5)
    assert row_s2['R_0.1_EIS_t96'] == pytest.approx(307550.0)
    
    # CRUCIAL validation of the maximum time filter
    # Sample 2 goes up to 120h. Ensure these columns were not created.
    assert 'Rs_t105' not in df_out.columns, "The <= 96h filter failed (t105 is present)."
    assert 'Rs_t120' not in df_out.columns, "The <= 96h filter failed (t120 is present)."

    # 4. Cleanup: Remove the test file to keep the directory clean
    os.remove(OUTPUT_FILE)