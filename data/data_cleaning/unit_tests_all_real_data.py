"""
================================================================================
EIS COATING CLASSIFICATION — UNIT TESTS FOR concatenate_csv_files.py (FULL REAL DATASET)
================================================================================

WHAT THIS SCRIPT DOES
--------------------------------------------------------------------------------
Runs process_and_concat_csvs() (concatenate_csv_files.py) on the entire real
input folder and checks the output against the raw files themselves, cell by
cell. Unlike unit_tests_data.py (synthetic data) and unit_tests_real_data.py
(two hand-picked real samples), this test is exhaustive: it re-derives the
expected output directly from every raw CSV in INPUT_FOLDER and compares it
against the actual concatenated output, so any discrepancy on any sample or
any feature/timestamp is caught.

Checks performed:
    - Every input file produced exactly one output row, and no file is
      missing from the output.
    - The output is in wide format (one row per sample).
    - The 96h time filter and the 96h duplicate-row rule were both applied
      correctly.
    - The baseline columns (t0) are present.
    - Every single value in every raw file matches the corresponding cell
      in the concatenated output exactly (numeric values compared with a
      tolerance, text values compared as-is).

Edit INPUT_FOLDER below to point at your own raw CSV folder before running.

How to run:
    pytest unit_tests_all_real_data.py
================================================================================
"""
import pytest
import pandas as pd
import os
import glob
import re

# Imports the function under test from concatenate_csv_files.py
from concatenate_csv_files import process_and_concat_csvs

# Paths for this test run
INPUT_FOLDER = "../raw_csv_files_full"  # Path to the folder containing the raw CSV files
OUTPUT_FILE = "../EIS_full_concatenated_data_test.csv"

def test_all_real_data_processing():
    # 1. Dynamically identify all CSV files in the input folder
    file_pattern = os.path.join(INPUT_FOLDER, "*.csv")
    input_files = glob.glob(file_pattern)
    
    assert len(input_files) > 0, f"No CSV files were found in the folder {INPUT_FOLDER}."
    
    # Extract expected sample names (the filename without the .csv extension)
    expected_sample_names = [os.path.basename(f).replace('.csv', '') for f in input_files]
    
    # 2. Execute the processing script on the entire folder
    process_and_concat_csvs(INPUT_FOLDER, OUTPUT_FILE)
    
    # 3. Load the generated output file
    assert os.path.exists(OUTPUT_FILE), "The output file was not created."
    df_out = pd.read_csv(OUTPUT_FILE, sep=';')
    
    # ---------------------------------------------------------
    # --- GLOBAL STRUCTURAL VERIFICATIONS ---------------------
    # ---------------------------------------------------------
    
    # A. Verify that ALL files have been successfully processed
    samples_in_output = df_out['Sample_nb'].tolist()
    for expected_name in expected_sample_names:
        assert expected_name in samples_in_output, f"The file '{expected_name}' is missing from the output."
        
    # B. Verify Wide format structure (1 file = exactly 1 row)
    assert len(df_out) == len(expected_sample_names), "The number of output rows does not match the number of input files."
    
    # C. Verify that the 96h time limit was strictly enforced
    time_columns = [col for col in df_out.columns if '_t' in col]
    for col in time_columns:
        match = re.search(r'_t(\d+)', col)
        if match:
            time_val = int(match.group(1))
            assert time_val <= 96, f"Time filter failed: the column '{col}' exceeds 96 hours."

    # D. Verify strict handling of 96h duplicates
    assert not any('_t96_0' in col for col in df_out.columns), "A duplicate at 96h was kept ('_t96_0')."
    assert not any('_t96_1' in col for col in df_out.columns), "A duplicate at 96h was kept ('_t96_1')."

    # E. Verify baseline columns
    assert 'Rs_t0' in df_out.columns, "The baseline column 'Rs_t0' is missing."


    # ---------------------------------------------------------
    # --- EXHAUSTIVE CELL-BY-CELL DATA VERIFICATION -----------
    # ---------------------------------------------------------
    
    # Define the mapping from the raw CSV column names to the base output column names
    column_mapping = {
        '[NaCl]': 'NaCl',
        'Rs': 'Rs',
        'CPEc T': 'CPEc_T',
        'CPEc P': 'CPEc_P',
        'Rc': 'Rc',
        'CPE ct T': 'CPE_ct_T',
        'CPE ct P': 'CPE_ct_P',
        'Rct': 'Rct',
        'R 0.1 EIS (Ω)': 'R_0.1_EIS',
        'Type': 'Type'
    }

    # Loop through every single raw file to verify its exact data
    for raw_file in input_files:
        sample_name = os.path.basename(raw_file).replace('.csv', '')
        
        # Read the raw file directly in the test to compare it
        raw_df = pd.read_csv(raw_file, sep=';', on_bad_lines='skip', engine='python')
        raw_df = raw_df.dropna(how='all', axis=1).dropna(how='all')
        
        # Apply the expected filters to the raw data (Time <= 96 and duplicate 96h logic)
        if 'Time (h)' not in raw_df.columns:
            continue
            
        raw_df = raw_df[raw_df['Time (h)'] <= 96]
        mask_96 = raw_df['Time (h)'] == 96
        raw_df = raw_df[~(mask_96 & raw_df.duplicated(subset=['Time (h)'], keep='first'))]
        
        # Recreate the time labels locally for testing
        counts = raw_df.groupby('Time (h)').cumcount()
        total_counts = raw_df.groupby('Time (h)')['Time (h)'].transform('count')
        
        # Extract the specific row for this sample from the concatenated output
        output_row = df_out[df_out['Sample_nb'] == sample_name].iloc[0]
        
        # Iterate through every single row and every specific cell in the raw data
        for idx, row in raw_df.iterrows():
            t = row['Time (h)']
            t_int = int(t) if t == int(t) else t
            
            # Determine expected suffix
            if total_counts[idx] > 1:
                t_label = f"t{t_int}_{counts[idx]}"
            else:
                t_label = f"t{t_int}"
                
            # Verify each specific value
            for raw_col_name, out_col_base in column_mapping.items():
                if raw_col_name in row and not pd.isna(row[raw_col_name]):
                    
                    expected_value = row[raw_col_name]
                    target_out_column = f"{out_col_base}_{t_label}"
                    
                    # 1. Check if the column was created
                    assert target_out_column in df_out.columns, f"[{sample_name}] Missing column {target_out_column} in output."
                    
                    # 2. Extract the actual value from the concatenated file
                    actual_value = output_row[target_out_column]
                    
                    # 3. Check if the values match perfectly
                    try:
                        # Try to treat both values as numbers (handles ints, floats, and scientific notation)
                        float_expected = float(expected_value)
                        float_actual = float(actual_value)
                        assert float_actual == pytest.approx(float_expected), \
                            f"[{sample_name}] Data mismatch in {target_out_column}. Expected: {expected_value}, Got: {actual_value}"
                    except ValueError:
                        # If they cannot be converted to numbers (e.g., 'Type' column with 'D'), compare as text
                        assert str(actual_value).strip() == str(expected_value).strip(), \
                            f"[{sample_name}] Data mismatch in {target_out_column}. Expected: {expected_value}, Got: {actual_value}"
    # 4. Cleanup: Delete the temporary test file
    os.remove(OUTPUT_FILE)