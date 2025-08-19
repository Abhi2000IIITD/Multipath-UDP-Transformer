import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Configuration - Update output path
output_directory = '/home/iiit-delhi/Desktop/Multipath UDP/Comparison Plots'
os.makedirs(output_directory, exist_ok=True)

def load_and_preprocess_csv(file_path):
    """Load CSV and standardize column names"""
    df = pd.read_csv(file_path)
    df.columns = [col.strip() for col in df.columns]
    return df

# Load updated CSV files
multipath_df = load_and_preprocess_csv('/home/iiit-delhi/Desktop/Multipath UDP/Comparison Plots/Multipath.csv')
singlepath_df = load_and_preprocess_csv('/home/iiit-delhi/Desktop/Multipath UDP/Comparison Plots/Singlepath.csv')

# Rename columns for merging
multipath_df = multipath_df.rename(columns={
    'Image Name': 'Image',
    'Network': 'Network Latency_multipath',
    'Decode': 'Decode Latency_multipath',
    'Total': 'Total Latency_multipath'
})

singlepath_df = singlepath_df.rename(columns={
    'Image Name': 'Image',
    'Network': 'Network Latency_singlepath',
    'Decode': 'Decode Latency_singlepath',
    'Total': 'Total Latency_singlepath'
})

# Merge DataFrames on image name
merged_df = pd.merge(multipath_df, singlepath_df, on='Image')

# Define latency types and percentiles
latency_types = ['Network', 'Decode', 'Total']
percentiles = [20,30,40,50, 60, 70, 75, 80, 85, 90, 93, 95, 97, 98, 99]

def analyze_latency(latency_type):
    """Analyze and plot comparison for one latency type"""
    mp_col = f"{latency_type} Latency_multipath"
    sp_col = f"{latency_type} Latency_singlepath"
    
    # Stats
    stats = {
        'Multipath Mean': merged_df[mp_col].mean(),
        'Singlepath Mean': merged_df[sp_col].mean(),
        'Difference': merged_df[mp_col].mean() - merged_df[sp_col].mean()
    }
    
    # Tail latency percentiles
    tail_data = []
    for p in percentiles:
        mp_val = merged_df[mp_col].quantile(p / 100)
        sp_val = merged_df[sp_col].quantile(p / 100)
        tail_data.append({
            'Percentile': p,
            'Multipath': mp_val,
            'Singlepath': sp_val,
            'Difference (M - S)': mp_val - sp_val
        })
    tail_df = pd.DataFrame(tail_data)
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(tail_df['Percentile'], tail_df['Multipath'], label='Multipath', marker='o')
    plt.plot(tail_df['Percentile'], tail_df['Singlepath'], label='Singlepath', marker='x', linestyle='--')
    
    plt.title(f'{latency_type} Latency Comparison\n'
              f'Multipath Avg: {stats["Multipath Mean"]:.4f}s | '
              f'Singlepath Avg: {stats["Singlepath Mean"]:.4f}s')
    plt.xlabel('Percentile')
    plt.ylabel('Latency (seconds)')
    plt.grid(True)
    plt.legend()
    
    # Save plot
    plot_path = os.path.join(output_directory, f'{latency_type.lower()}_latency_comparison.png')
    plt.savefig(plot_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    return stats, tail_df


# Analyze all latency types
results = {}
for latency_type in latency_types:
    print(f"\n=== {latency_type} Latency Analysis ===")
    stats, tail_df = analyze_latency(latency_type)
    results[latency_type] = {'stats': stats, 'tail': tail_df}
    
    # Print summary
    print(f"Average {latency_type} Latency:")
    print(f"  Multipath: {stats['Multipath Mean']:.4f}s")
    print(f"  Singlepath: {stats['Singlepath Mean']:.4f}s")
    print(f"  Difference: {stats['Difference']:.4f}s")
    print("\nTail Latencies (seconds):")
    print(tail_df.to_string(index=False))

# Compare which performed better
comparison = {
    'Total Images': len(merged_df),
    'Multipath Better': (merged_df['Total Latency_multipath'] < merged_df['Total Latency_singlepath']).sum(),
    'Singlepath Better': (merged_df['Total Latency_multipath'] > merged_df['Total Latency_singlepath']).sum(),
    'Equal': (merged_df['Total Latency_multipath'] == merged_df['Total Latency_singlepath']).sum()
}

print("\n=== Overall Performance Comparison ===")
print(f"Total Images Compared: {comparison['Total Images']}")
print(f"Multipath Performed Better: {comparison['Multipath Better']} cases")
print(f"Singlepath Performed Better: {comparison['Singlepath Better']} cases")
print(f"Equal Performance: {comparison['Equal']} cases")

print("\nAnalysis complete. Plots saved to:", output_directory)


