import pandas as pd
import os

def export_feature_correlations(features_df, target_col='target', output_dir='data'):
    """
    Calculates Pearson and Spearman correlations between all features and the target.
    Exports the results to a CSV file to track how correlations change over time.
    """
    print(f"\nComputing feature correlations for target: {target_col}")
    
    if target_col not in features_df.columns:
        print(f"Error: Target column '{target_col}' not found in DataFrame.")
        return
        
    # Calculate Pearson (linear) correlation
    pearson_corr = features_df.corr(method='pearson')[target_col].drop(target_col)
    
    # Calculate Spearman (monotonic/rank-based) correlation
    spearman_corr = features_df.corr(method='spearman')[target_col].drop(target_col)
    
    # Combine into a single DataFrame
    corr_df = pd.DataFrame({
        'pearson_correlation': pearson_corr,
        'spearman_correlation': spearman_corr
    })
    
    # Sort by absolute Spearman correlation to find the most impactful features
    corr_df['abs_spearman'] = corr_df['spearman_correlation'].abs()
    corr_df = corr_df.sort_values(by='abs_spearman', ascending=False)
    corr_df = corr_df.drop(columns=['abs_spearman'])
    
    # Print the top 10 most correlated features to validate hypotheses
    print("\nTop 10 Most Correlated Features (Spearman):")
    print(corr_df.head(10))
    
    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    output_path = os.path.join(output_dir, f"{target_col}_feature_correlations.csv")
    corr_df.to_csv(output_path)
    
    print(f"\nSuccessfully exported full correlation matrix to: {output_path}")
    print("Hint: You can schedule this script to run weekly via cron or GitHub Actions to monitor correlation drift.")
    
    return corr_df

if __name__ == "__main__":
    # Test script locally
    # It assumes features are built via the main pipeline. 
    print("This module is intended to be called from main.py after feature construction.")
