# -*- coding: utf-8 -*-
"""
Script to extract Excel sheets to CSV files
This script takes an Excel file (.xlsx or .xls) and exports each sheet 
into a separate CSV file.

Prerequisites:
    pip install pandas openpyxl
"""

import os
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
            
            # Clean the sheet name to use as a file name (remove forbidden characters)
            clean_file_name = "".join([c for c in sheet_name if c.isalpha() or c.isdigit() or c in ' _-']).rstrip()
            csv_path = os.path.join(output_folder, f"{clean_file_name}.csv")
            
            # Save as CSV
            # 'utf-8-sig' is recommended so that special characters display correctly in Excel
            df.to_csv(csv_path, index=False, sep=separator, encoding=encoding)
            print(f"  -> Saved: {csv_path}")
            
        print("\nExtraction completed successfully!")
        
    except Exception as e:
        print(f"\nAn error occurred during extraction: {str(e)}")

if __name__ == "__main__":
    print("--- Excel to CSV Converter (By Sheet) ---")
    file_path = input("Enter the full path or name of the Excel file (e.g., data.xlsx): ").strip('"')
    output_folder = input("Enter the full path or name of the output folder (e.g., output/): ").strip('"')
    sep = input("Enter the desired CSV separator (; or ,) [Default: ;]: ") or ';'
    
    extract_csv_from_excel(file_path, output_folder=output_folder, separator=sep)
    input("\nPress Enter to exit...")