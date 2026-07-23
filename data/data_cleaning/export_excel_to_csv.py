# -*- coding: utf-8 -*-
"""
================================================================================
EIS COATING CLASSIFICATION — EXCEL-TO-CSV EXPORT
================================================================================

WHAT THIS SCRIPT DOES
--------------------------------------------------------------------------------
Takes the raw Excel workbook containing one sheet per coating sample and
exports every sheet to its own CSV file. This is the first step of the raw
data pipeline: it produces the per-sample CSV files that
concatenate_csv_files.py then combines into a single wide-format dataset.

Sheet names that start with a number are zero-padded to 3 digits (e.g. sheet
"7_2021-03-01" becomes file "007_2021-03-01.csv") so that the resulting files
sort in chronological/numeric order regardless of the operating system's
filename sorting rules.

Prerequisites:
    pip install pandas openpyxl

How to run:
    python export_excel_to_csv.py
  Edit INPUT_FILE and OUTPUT_FOLDER below to point at your own data.
================================================================================
"""

import os
import re
import pandas as pd

def extract_csv_from_excel(excel_path, output_folder=None, separator=';', encoding='utf-8-sig'):
    """
    Exports all sheets from an Excel file to CSV files.
    
    :param excel_path: Full path to the Excel file
    :param output_folder: Folder to save the CSVs (defaults to the same folder as the Excel file)
    :param separator: Separator for the CSV (',' or ';')
    :param encoding: Encoding of the CSV file ('utf-8' or 'utf-8-sig' for proper display in Excel)
    """
    try:
        # Check if the file exists
        if not os.path.exists(excel_path):
            print(f"Error: The file '{excel_path}' does not exist.")
            return

        # Determine the output folder
        if output_folder is None:
            output_folder = os.path.dirname(os.path.abspath(excel_path))
        
        # Create the output folder if it doesn't exist
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        print(f"Reading file: {excel_path}")
        
        # Load the Excel file without reading all data immediately to get sheet names
        excel_file = pd.ExcelFile(excel_path)
        sheet_names = excel_file.sheet_names
        
        print(f"Found sheets ({len(sheet_names)}): {', '.join(sheet_names)}")
        
        # Loop through each sheet and export it
        for sheet_name in sheet_names:
            print(f"Exporting sheet '{sheet_name}'...")
            
            # Read the specific sheet
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            
            # Zero-pad any leading number in the sheet name to 3 digits, so
            # filenames sort correctly (e.g. "7_..." -> "007_...").
            padded_sheet_name = re.sub(r'^(\d+)', lambda m: m.group(1).zfill(3), sheet_name)
            
            # Clean the sheet name to use as a file name (remove forbidden characters)
            clean_file_name = "".join([c for c in padded_sheet_name if c.isalpha() or c.isdigit() or c in ' _-']).rstrip()
            csv_path = os.path.join(output_folder, f"{clean_file_name}.csv")
            
            # Save as CSV
            df.to_csv(csv_path, index=False, sep=separator, encoding=encoding)
            print(f"  -> Saved: {csv_path}")
            
        print("\nExtraction completed successfully!")
        
    except Exception as e:
        print(f"\nAn error occurred during extraction: {str(e)}")


if __name__ == "__main__":
    print("--- Excel to CSV Converter (By Sheet) ---")
    INPUT_FILE = "../EIS_full_data_copy_for_work.xlsx"
    OUTPUT_FOLDER = "../raw_csv_files_full"
    extract_csv_from_excel(INPUT_FILE, output_folder=OUTPUT_FOLDER, separator=';')

    input("\nPress Enter to exit...")