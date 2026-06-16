import os
import glob
import pandas as pd

def consolidate_csv_files(input_folder, output_file_path, separator=';', max_time=96):
    """
    Reads all CSV files from a folder, transposes chronological data 
    into columns, limits data to a maximum time, and merges them into a single CSV.
    """
    # Get all CSV files in the input folder
    csv_files = glob.glob(os.path.join(input_folder, "*.csv"))
    
    if not csv_files:
        print(f"Error: No CSV files found in the directory: {input_folder}")
        return

    consolidated_rows = []

    print(f"Processing {len(csv_files)} files...")

    for file_path in csv_files:
        # The file name becomes the Sample_nb
        sample_name = os.path.splitext(os.path.basename(file_path))[0]
        
        try:
            df = pd.read_csv(file_path, sep=separator)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            continue
            
        if 'Time (h)' not in df.columns:
            print(f"Column 'Time (h)' not found in {sample_name}. Skipping file.")
            continue

        # Convert 'Time (h)' to numeric in case of formatting issues
        df['Time (h)'] = pd.to_numeric(df['Time (h)'], errors='coerce')
        
        # Filter out rows where Time is greater than max_time (e.g., 96h)
        df = df[df['Time (h)'] <= max_time].copy()

        # Handle duplicate times (e.g., two measurements at t=24)
        # Convert to string and remove '.0' for cleaner column names if they are integers
        df['Time_id'] = df['Time (h)'].astype(str).apply(lambda x: x[:-2] if x.endswith('.0') else x)
        
        df['occurrence'] = df.groupby('Time (h)').cumcount()
        # If there are duplicates, append a suffix _1, _2, etc.
        df.loc[df['occurrence'] > 0, 'Time_id'] = df['Time_id'] + '_' + df['occurrence'].astype(str)
        
        # Initialize the dictionary for this sample's row
        row_data = {'Sample_nb': sample_name}
        
        # Iterate through each time row of the file
        for _, row in df.iterrows():
            t = row['Time_id']
            
            for col in df.columns:
                # Ignore the time tracking columns when generating data columns
                if col not in ['Time (h)', 'Time_id', 'occurrence']:
                    # Optional: Clean the column name (remove brackets for [NaCl] and replace spaces)
                    clean_col = col.replace('[', '').replace(']', '').replace(' ', '_')
                    
                    # Build the final column name (e.g., NaCl_t0)
                    column_name = f"{clean_col}_t{t}"
                    row_data[column_name] = row[col]
                    
        consolidated_rows.append(row_data)

    # Create the global DataFrame from the list of dictionaries
    df_final = pd.DataFrame(consolidated_rows)
    
    # Replace any missing values (NaN) with empty strings
    df_final = df_final.fillna("")
    
    # Create the output directory if it doesn't exist
    output_dir = os.path.dirname(output_file_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Save the global file
    df_final.to_csv(output_file_path, sep=separator, index=False)
    print(f"\nMerge completed successfully! Global file saved at: {output_file_path}")

if __name__ == "__main__":
    print("--- CSV Consolidator (Time to Columns) ---")
    
    # Ask the user for input and output paths
    input_dir = input("Enter the folder containing your initial CSV files (e.g., C:/MyData): ").strip('"')
    output_path = input("Enter the full path for the final CSV file (e.g., C:/Results/Summary.csv): ").strip('"')
    sep = input("Enter the CSV separator (; or ,) [Default: ;]: ") or ';'
    
    consolidate_csv_files(input_dir, output_path, separator=sep, max_time=96)
    
    input("\nPress Enter to exit...")