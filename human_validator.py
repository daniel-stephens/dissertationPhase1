import pandas as pd
import numpy as np

# --------------------------------------------------
# 0. Load dataset
# --------------------------------------------------
DATASET_FILE = "/Users/danielstephens/Desktop/Dessertation/experiments/results/re_annotate_debatable_papers_scripted.csv"
fullDataset = pd.read_csv(DATASET_FILE)

print("Original size:", len(fullDataset))

if "Agreed_Domain" not in fullDataset.columns:
    raise KeyError("fullDataset must have an 'Agreed_Domain' column.")

# --------------------------------------------------
# 1. Create experiment sample: 10 docs per agreed domain (or all if fewer)
# --------------------------------------------------
N_PER_DOMAIN = 10
RANDOM_SEED = 42

TITLE_COL    = "Title"
ABSTRACT_COL = "Abstract"
SUMMARY_COL  = "paper_summary"  # Using this as the "full text" equivalent

for col in [TITLE_COL, ABSTRACT_COL, SUMMARY_COL]:
    if col not in fullDataset.columns:
        raise KeyError(f"Column '{col}' not found in fullDataset. "
                       f"Adjust TITLE_COL / ABSTRACT_COL / SUMMARY_COL.")

agreed_domains = sorted(fullDataset["Agreed_Domain"].unique())
print("\nAgreed domains (for sampling):", agreed_domains)

print("\nTotal labeled papers per domain:")
print(fullDataset["Agreed_Domain"].value_counts())

sampled_frames = []
for dom in agreed_domains:
    dom_df = fullDataset[fullDataset["Agreed_Domain"] == dom]
    if dom_df.empty:
        print(f"[WARN] No documents available for domain '{dom}', skipping.")
        continue

    n_take = min(N_PER_DOMAIN, len(dom_df))
    sample_dom = dom_df.sample(n=n_take, random_state=RANDOM_SEED)
    sampled_frames.append(sample_dom)

if not sampled_frames:
    raise RuntimeError("No documents sampled for any domain. Check your data and labels.")

exp_df = pd.concat(sampled_frames).copy()

# Keep original index as paper_index
exp_df.reset_index(inplace=True)
exp_df.rename(columns={"index": "paper_index"}, inplace=True)

# ---- Shuffle the order in which papers are shown to the annotator ----
exp_df = exp_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

# Init experiment annotation columns
exp_df["exp_agreement"] = np.nan
exp_df["exp_correct_domain_if_disagree"] = np.nan
exp_df["exp_difficulty"] = np.nan
exp_df["exp_comment"] = np.nan

print(f"\nTotal documents in experiment sample: {len(exp_df)}")
print("Per-domain counts in experiment sample:")
print(exp_df["Agreed_Domain"].value_counts())

EXPERIMENT_SAMPLE_FILE = "validation_experiment_sample.csv"
exp_df.to_csv(EXPERIMENT_SAMPLE_FILE, index=False)
print(f"\nExperiment sample (with consensus labels) saved to '{EXPERIMENT_SAMPLE_FILE}'")

# --------------------------------------------------
# 2. Command-line "UI" for annotation (title + abstract first)
#    NOTE: consensus domain IS shown, as we are validating it.
# --------------------------------------------------

ANNOTATION_OUTPUT_FILE = "/Users/danielstephens/Desktop/Dessertation/experiments/results/validation_cli_annotations.csv"

# Agreement options based on your earlier template
agreement_options = [
    "Strongly agree – the label is clearly correct",
    "Agree – correct but minor room for interpretation",
    "Disagree – wrong, the correct label should be ...",
    "Strongly disagree – completely wrong or off-topic",
    "Not sure / text is ambiguous"
]

difficulty_options = [
    "Very easy",
    "Easy",
    "Medium",
    "Hard",
    "Very hard"
]

domain_options = agreed_domains + ["Other (specify in comment)"]

print("\nStarting command-line annotation interface.")
print("------------------------------------------------------------")
print("For each document, you will see:")
print("  - Title")
print("  - Abstract")
print("  - Consensus Label (Agreed_Domain)")
print("")
print("You can then:")
print("  - Enter an agreement index (0..N-1)")
print("  - Enter 'F' to view PAPER SUMMARY (full text equivalent) before deciding")
print("If you disagree, you will be asked for the correct domain.")
print("You will then be asked for difficulty and an optional comment.")
print("Annotations will be saved to:", ANNOTATION_OUTPUT_FILE)
print("------------------------------------------------------------")

for i in range(len(exp_df)):
    row = exp_df.iloc[i]
    print("\n" + "=" * 80)
    print(f"DOCUMENT {i+1} of {len(exp_df)}  (paper_index = {row['paper_index']}, paper_id = {row['paper_id']})")
    print("=" * 80)

    # Title
    print("\nTITLE:")
    print(row[TITLE_COL] if not pd.isna(row[TITLE_COL]) else "[No title]")

    # Abstract
    print("\nABSTRACT:")
    print(row[ABSTRACT_COL] if not pd.isna(row[ABSTRACT_COL]) else "[No abstract]")

    # Consensus Label
    print("\nCONSENSUS LABEL (Agreed_Domain):")
    print(row["Agreed_Domain"])

    # Show agreement options ONCE per document
    print("\nAvailable agreement options:")
    for j, opt in enumerate(agreement_options):
        print(f"  {j}: {opt}")
    print("\nEnter:")
    print("  - agreement index (0..N-1)")
    print("  - 'F' to view PAPER SUMMARY before deciding")

    # Loop until we get an agreement decision
    while True:
        user_input = input("Choice (index or 'F'): ").strip()

        # User wants to see paper summary
        if user_input.lower() == "f":
            print("\n" + "-" * 80)
            print("PAPER SUMMARY:")
            print(row[SUMMARY_COL] if not pd.isna(row[SUMMARY_COL]) else "[No summary]")
            print("-" * 80)
            # After showing summary, go back and ask for agreement again
            continue

        # User tries to give an index
        try:
            idx_int = int(user_input)
            if 0 <= idx_int < len(agreement_options):
                agreement = agreement_options[idx_int]
                break
            else:
                print(f"Please enter a number between 0 and {len(agreement_options) - 1}, or 'F'.")
        except ValueError:
            print("Invalid input. Please enter a valid number or 'F'.")

    # If disagree or strongly disagree, ask for correct domain
    correct_domain = np.nan
    if "Disagree" in agreement or "disagree" in agreement:
        print("\nAvailable domain options for correction:")
        for j, dom in enumerate(domain_options):
            print(f"  {j}: {dom}")
        while True:
            user_input = input("Correct domain index (0..N-1): ").strip()
            try:
                idx_int = int(user_input)
                if 0 <= idx_int < len(domain_options):
                    correct_domain = domain_options[idx_int]
                    break
                else:
                    print(f"Please enter a number between 0 and {len(domain_options) - 1}.")
            except ValueError:
                print("Invalid input. Please enter a valid number.")

    # Ask for difficulty
    print("\nAvailable difficulty options:")
    for j, opt in enumerate(difficulty_options):
        print(f"  {j}: {opt}")
    while True:
        user_input = input("Difficulty index (0..N-1): ").strip()
        try:
            idx_int = int(user_input)
            if 0 <= idx_int < len(difficulty_options):
                difficulty = difficulty_options[idx_int]
                break
            else:
                print(f"Please enter a number between 0 and {len(difficulty_options) - 1}.")
        except ValueError:
            print("Invalid input. Please enter a valid number.")

    # Read optional comment
    comment = input("Optional comment (press Enter to skip): ").strip()

    # Save into exp_df
    exp_df.at[i, "exp_agreement"] = agreement
    exp_df.at[i, "exp_correct_domain_if_disagree"] = correct_domain
    exp_df.at[i, "exp_difficulty"] = difficulty
    exp_df.at[i, "exp_comment"] = comment

    # Save to disk after each annotation to avoid losing progress
    exp_df.to_csv(ANNOTATION_OUTPUT_FILE, index=False)
    print(f"Saved annotation for document {i+1} to '{ANNOTATION_OUTPUT_FILE}'")

print("\nAll documents annotated.")
print(f"Final annotations saved to '{ANNOTATION_OUTPUT_FILE}'.")