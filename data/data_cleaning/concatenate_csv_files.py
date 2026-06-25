import pandas as pd
import glob
import os

def process_and_concat_csvs(input_folder, output_filepath):
    """
    Reads multiple CSV files, cleans the data, filters rows, 
    and concatenates them into a single wide-format CSV.
    """
    all_samples = []
    
    # 1. Grab all CSV files in the target directory
    # Adjust the extension/pattern if necessary
    file_pattern = os.path.join(input_folder, "*.csv")
    file_list = sorted(glob.glob(file_pattern))
    
    if not file_list:
        print(f"No CSV files found in {input_folder}")
        return

    for sample_idx, file_path in enumerate(file_list, start=1):
        # 2. Read the CSV safely
        # sep=';' handles the standard delimiter.
        # on_bad_lines='skip' ignores completely malformed rows (extra rogue commas/semicolons).
        try:
            df = pd.read_csv(file_path, sep=';', on_bad_lines='skip', engine='python')
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            continue
            
        # Drop empty columns (often caused by trailing semicolons) and empty rows
        df = df.dropna(axis=1, how='all')
        df = df.dropna(how='all')
        
        if 'Time (h)' not in df.columns:
            print(f"'Time (h)' column missing in {os.path.basename(file_path)}. Skipping file.")
            continue
            
        # 3. Apply Filtering Rules
        # Keep only data up to 96 hours
        df = df[df['Time (h)'] <= 96]
        
        # User explicitly requested to keep only ONE line for Time == 96
        mask_96 = df['Time (h)'] == 96
        df = df[~(mask_96 & df.duplicated(subset=['Time (h)'], keep='first'))]
        
        # 4. Generate the Time Labels (handling duplicates dynamically)
        # e.g., if '24' appears twice, they become t24_0 and t24_1
        counts = df.groupby('Time (h)').cumcount()
        total_counts = df.groupby('Time (h)')['Time (h)'].transform('count')
        
        time_labels = []
        for t, count_idx, total in zip(df['Time (h)'], counts, total_counts):
            # Convert to integer if it's a whole number (e.g., 24.0 -> 24)
            t_int = int(t) if t == int(t) else t
            
            if total > 1:
                time_labels.append(f"t{t_int}_{count_idx}")
            else:
                time_labels.append(f"t{t_int}")
        
        df['Time_Label'] = time_labels
        
        # 5. Rename columns to match the requested output format exactly
        rename_map = {
            '[NaCl]': 'NaCl',
            'CPEc T': 'CPEc_T',
            'CPEc P': 'CPEc_P',
            'CPE ct T': 'CPE_ct_T',
            'CPE ct P': 'CPE_ct_P'
        }
        df = df.rename(columns=rename_map)

        # Dynamic identification and renaming of the EIS column 
        # (Bypasses the need for the Omega symbol)
        for col in df.columns:
            if 'EIS' in col:
                df = df.rename(columns={col: 'R_0.1_EIS'})

        # 6. Flatten the dataframe into a single row dictionary
        value_cols = ['NaCl', 'Rs', 'CPEc_T', 'CPEc_P', 'Rc', 'CPE_ct_T', 'CPE_ct_P', 'Rct', 'R_0.1_EIS', 'Type']
 
        # Start the row data with the Sample Number
        filename = os.path.basename(file_path).replace('.csv', '')
        row_dict = {'Sample_nb': filename} # Or use f"Sample_{sample_idx}" if preferred
        
        for _, row in df.iterrows():
            t_label = row['Time_Label']
            for col in value_cols:
                if col in row:
                    row_dict[f"{col}_{t_label}"] = row[col]
        
        all_samples.append(row_dict)
        
    # 7. Compile all processed samples into one final DataFrame
    if all_samples:
        final_df = pd.DataFrame(all_samples)
        
        # Save to CSV using the requested semicolon separator
        final_df.to_csv(output_filepath, sep=';', index=False)
        print(f"Success! Concatenated {len(all_samples)} files into '{output_filepath}'.")
    else:
        print("No valid data found to process.")

# --- Execute the script ---
# Define the folder containing your sample CSVs and the desired output filename

if __name__ == "__main__":
    print("--- CSV Concatenator ---")
    INPUT_FOLDER = "../raw_csv_files_full"
    OUTPUT_FILE = "../EIS_full_concatenated_data.csv"
    
    process_and_concat_csvs(INPUT_FOLDER, OUTPUT_FILE)
    input("\nPress Enter to exit...")