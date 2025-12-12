import pandas as pd
import numpy as np

# Define file names
ANNOTATION_OUTPUT_FILE = "/Users/danielstephens/Desktop/Dessertation/experiments/results/validation_cli_annotations.csv"
EXPERIMENT_INPUT_FILE = "/Users/danielstephens/Desktop/Dessertation/experiments/results/human_validation_R3_consensus_papers.csv"
OUTPUT_FILE = "/Users/danielstephens/Desktop/Dessertation/experiments/results/re_annotate_debatable_papers_scripted.csv"

# The specific agreement level that needs re-annotation
IMPERFECT_AGREEMENT = "Agree – correct but minor room for interpretation"

# --- 1. Load the results from the first annotation round ---
try:
    df_annotations = pd.read_csv(ANNOTATION_OUTPUT_FILE)
except FileNotFoundError:
    print(f"Error: Annotation file '{ANNOTATION_OUTPUT_FILE}' not found. Please ensure it is uploaded.")
    exit()

# --- 2. Identify the papers needing re-annotation ---
df_re_annotate_ids = df_annotations[
    df_annotations['exp_agreement'] == IMPERFECT_AGREEMENT
][['paper_id', 'Agreed_Domain']].copy()

if df_re_annotate_ids.empty:
    print("No papers found with the agreement level 'Agree – correct but minor room for interpretation'.")
    exit()

print(f"Identified {len(df_re_annotate_ids)} papers for re-annotation.")

# --- 3. Load the original experiment papers to retrieve the full context ---
try:
    # This file contains the 'Title', 'Abstract', and 'paper_summary'
    df_experiment_papers = pd.read_csv(EXPERIMENT_INPUT_FILE)
except FileNotFoundError:
    print(f"Error: Original experiment file '{EXPERIMENT_INPUT_FILE}' not found. Cannot retrieve full context.")
    exit()

# Filter the experiment papers down to just the necessary IDs
# We use the 'paper_id' column to join/filter
df_content_to_reannotate = df_experiment_papers[
    df_experiment_papers['paper_id'].isin(df_re_annotate_ids['paper_id'])
].copy()

# Ensure content columns exist (Abstract column name may vary)
CONTENT_COLUMNS = ['paper_id', 'Agreed_Domain', 'Title', 'Abstract', 'paper_summary']
missing_cols = [col for col in CONTENT_COLUMNS if col not in df_content_to_reannotate.columns]

if missing_cols:
    # If columns are missing, attempt to rename 'Abstract Note' if present
    if 'Abstract Note' in df_content_to_reannotate.columns:
        df_content_to_reannotate.rename(columns={'Abstract Note': 'Abstract'}, inplace=True)
        CONTENT_COLUMNS = ['paper_id', 'Agreed_Domain', 'Title', 'Abstract', 'paper_summary']
    else:
        print(f"Critical Error: Missing content columns {missing_cols} in {EXPERIMENT_INPUT_FILE}. Cannot proceed.")
        exit()

# --- 4. Prepare the final output file for manual annotation ---
# Select and order the columns
df_final_reannotation = df_content_to_reannotate[CONTENT_COLUMNS]

# Add columns for the user to fill out
df_final_reannotation['NEW_CORRECTED_DOMAIN'] = ""
df_final_reannotation['Previous_Agreement_Level'] = IMPERFECT_AGREEMENT

# --- 5. Save the file ---
df_final_reannotation.to_csv(OUTPUT_FILE, index=False)
print(f"Successfully created file '{OUTPUT_FILE}' containing {len(df_final_reannotation)} papers for manual re-annotation.")