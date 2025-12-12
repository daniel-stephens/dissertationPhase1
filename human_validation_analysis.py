import pandas as pd

# -------------------------------------------------------------------------
# INPUT FILES:
# 1. MAIN_ANNOTATION_FILE: The original file to be updated.
# 2. CORRECTED_DATA_FILE: The file you edited with the 'NEW_CORRECTED_DOMAIN' values.
# -------------------------------------------------------------------------

MAIN_ANNOTATION_FILE = "/Users/danielstephens/Desktop/Dessertation/experiments/results/validation_cli_annotations.csv"
CORRECTED_DATA_FILE = "/Users/danielstephens/Desktop/Dessertation/experiments/results/re_annotate_debatable_papers_scripted.csv" # *** RENAME YOUR UPLOADED FILE TO THIS ***
OUTPUT_FILE = "/Users/danielstephens/Desktop/Dessertation/experiments/results/validation_cli_annotations_updated.csv"

try:
    # Load the main annotation file
    df_main = pd.read_csv(MAIN_ANNOTATION_FILE)
    
    # Load the corrected data file
    df_corrected = pd.read_csv(CORRECTED_DATA_FILE)

except FileNotFoundError as e:
    print(f"Error: Required file not found. Please ensure both '{MAIN_ANNOTATION_FILE}' and your corrected file ('{CORRECTED_DATA_FILE}') are uploaded.")
    print(f"Missing file: {e.filename}")
    exit()

# 1. Select the key columns from the corrected data
# We focus on paper_id and the column containing your new domain selection.
df_updates = df_corrected[['paper_id', 'NEW_CORRECTED_DOMAIN']].rename(
    columns={'NEW_CORRECTED_DOMAIN': 'exp_correct_domain_if_disagree'}
)

# 2. Merge the updates into the main DataFrame
# We use suffixes to differentiate the old (NaN) and new (corrected) values.
df_merged = df_main.merge(
    df_updates,
    on='paper_id',
    how='left',
    suffixes=('_original', '_new')
)

# 3. Use the new corrected domain where it exists (for the 6 updated papers)
# For all other papers, it keeps the original 'exp_correct_domain_if_disagree' value (which is likely NaN).
df_merged['exp_correct_domain_if_disagree'] = df_merged[
    'exp_correct_domain_if_disagree_new'
].fillna(df_merged['exp_correct_domain_if_disagree_original'])

# 4. Clean up the DataFrame by dropping the temporary columns
df_final = df_merged.drop(columns=[
    'exp_correct_domain_if_disagree_original',
    'exp_correct_domain_if_disagree_new'
])

# 5. Save the updated file
df_final.to_csv(OUTPUT_FILE, index=False)
print(f"\nSUCCESS: Updated file saved as {OUTPUT_FILE}")
print("You can now use this updated file for a complete bias analysis.")