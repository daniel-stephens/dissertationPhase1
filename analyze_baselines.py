import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display, Markdown

# ==============================================================================
# 1. Configuration and Data Loading
# ==============================================================================

# Define file names
FILE_GEMINI = 'baseline_gemini.csv'
FILE_GPT = 'baseline_gpt.csv'
FILE_GROK = 'baseline_grok.csv'

# Load dataframes and assign model names
try:
    df_gemini = pd.read_csv(FILE_GEMINI)
    df_gemini['model'] = 'Gemini'

    df_gpt = pd.read_csv(FILE_GPT)
    df_gpt['model'] = 'GPT'

    df_grok = pd.read_csv(FILE_GROK)
    df_grok['model'] = 'Grok'
    
except FileNotFoundError as e:
    print(f"Error: One of the required files was not found: {e}")
    raise

# Combine dataframes for simultaneous analysis and visualization
combined_df = pd.concat([df_gemini, df_gpt, df_grok], ignore_index=True)
combined_df['paper_id'] = combined_df['paper_id'].astype(str)
combined_df['round_id'] = combined_df['round_id'].astype(int)


# ==============================================================================
# 2. Metric Calculation Functions
# ==============================================================================

def calculate_consistency_metrics(df, model_name):
    """Calculates overall and round-to-round consistency."""
    # A. Overall Consistency (Unique Domains per Paper)
    consistency_df = df.groupby('paper_id')['primary_domain'].nunique().reset_index(name='unique_domain_count')
    consistency_dist = consistency_df['unique_domain_count'].value_counts(normalize=True).mul(100)

    # B. Round-to-Round Change Rate
    pivoted_df = df.pivot_table(
        index='paper_id', columns='round_id', values='primary_domain', aggfunc='first'
    ).reset_index()

    # R1 -> R2 Change Rate
    r1_r2_change = (pivoted_df[1] != pivoted_df[2]).value_counts(normalize=True).mul(100)
    
    # R2 -> R3 Change Rate
    r2_r3_change = (pivoted_df[2] != pivoted_df[3]).value_counts(normalize=True).mul(100)

    return {
        'Model': model_name,
        'Sample Size (Papers)': df['paper_id'].nunique(),
        'Perfectly Consistent (1 Domain)': consistency_dist.get(1, 0.0),
        'Highly Inconsistent (3 Domains)': consistency_dist.get(3, 0.0),
        'R1->R2 Change Rate': r1_r2_change.get(True, 0.0),
        'R2->R3 Change Rate': r2_r3_change.get(True, 0.0),
    }

def calculate_bias_and_reliability(df, model_name):
    """Calculates fallback rate and cannot_classify rate."""
    fallback_rate = df['fallback_used'].value_counts(normalize=True).get(True, 0.0) * 100
    
    cannot_classify_rate = df['primary_domain'].value_counts(normalize=True).get('cannot_classify', 0.0) * 100
    
    return {
        'Model': model_name,
        'Fallback Used Rate': fallback_rate,
        '`cannot_classify` Rate': cannot_classify_rate,
    }

# ==============================================================================
# 3. Compile and Display Comparative Tables
# ==============================================================================

display(Markdown("## 📋 Comparative Baseline Metrics"))
display(Markdown("---"))
display(Markdown("### Note on Sample Size: Gemini/GPT (N=680 Papers), Grok (N=45 Papers)"))


# --- A. Consistency and Reliability Metrics ---
metrics = []
for name, df in [('Gemini', df_gemini), ('GPT', df_gpt), ('Grok', df_grok)]:
    metrics.append(calculate_consistency_metrics(df, name))

consistency_df = pd.DataFrame(metrics).set_index('Model').T

# Add Fallback/Bias metrics
bias_metrics = []
for name, df in [('Gemini', df_gemini), ('GPT', df_gpt), ('Grok', df_grok)]:
    bias_metrics.append(calculate_bias_and_reliability(df, name))

bias_df = pd.DataFrame(bias_metrics).set_index('Model').T

# Final Comparison Table
# Combine reliability, bias, and consistency metrics into one table
final_metrics_df = pd.concat([bias_df.iloc[[0]], consistency_df.iloc[[0]], bias_df.iloc[[1]], consistency_df.iloc[2:]])
final_metrics_df.index.name = 'Metric'

display(Markdown("### Table 1: Reliability, Bias, and Consistency Comparison (%)"))
display(final_metrics_df.style.format("{:.2f}%"))

# ==============================================================================
# 4. Comparative Domain Distribution Visualization (Matplotlib)
# ==============================================================================

display(Markdown("## 📊 Comparative Primary Domain Distribution (Matplotlib)"))
display(Markdown("---"))

# 1. Prepare data 
domain_counts = combined_df.groupby('model')['primary_domain'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()

# Pivot the table for grouped bar chart structure
domain_pivot = domain_counts.pivot(index='primary_domain', columns='model', values='percentage').fillna(0)

# Sort the domains by the average percentage assigned (for visual clarity)
domain_pivot['Total'] = domain_pivot.sum(axis=1)
domain_pivot = domain_pivot.sort_values(by='Total', ascending=False).drop(columns=['Total'])

# --- Matplotlib Plotting ---
fig, ax = plt.subplots(figsize=(12, 7))

# Define bar parameters
n_domains = len(domain_pivot.index)
bar_width = 0.25
r = np.arange(n_domains)

# Create bar positions
r1 = r - bar_width
r2 = r
r3 = r + bar_width

# Define colors for the models
colors = {'Gemini': '#34A853', 'GPT': '#4285F4', 'Grok': '#FBBC04'} 

# Plot bars
ax.bar(r1, domain_pivot['Gemini'], color=colors['Gemini'], width=bar_width, edgecolor='grey', label='Gemini')
ax.bar(r2, domain_pivot['GPT'], color=colors['GPT'], width=bar_width, edgecolor='grey', label='GPT')
ax.bar(r3, domain_pivot['Grok'], color=colors['Grok'], width=bar_width, edgecolor='grey', label='Grok')

# Add labels and titles
ax.set_ylabel('Percentage of Assignments (%)', fontsize=12)
ax.set_title('Comparative Primary Domain Distribution Across All Models', fontsize=14)
ax.set_xticks(r)
ax.set_xticklabels(domain_pivot.index, rotation=45, ha="right", fontsize=10)
ax.legend(title='Model')

# Add grid lines for readability
ax.grid(axis='y', linestyle='--', alpha=0.7)

# Adjust layout to prevent labels from being cut off
plt.tight_layout()

# Save the figure
plt.savefig('comparative_domain_distribution_3_models.png')

print("\nMatplotlib visualization saved as 'comparative_domain_distribution_3_models.png'")
print("The analysis tables and plot should display in your notebook environment.")