#!/usr/bin/env python3
"""
Script to plot GROMACS hydrogen bond analysis data.
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def parse_xvg_file(filename):
    """
    Parse GROMACS XVG file and extract data.
    
    Args:
        filename (str): Path to the XVG file
        
    Returns:
        tuple: (time_array, data_arrays) where data_arrays is a list of arrays
    """
    time_data = []
    data_columns = []
    
    with open(filename, 'r') as file:
        for line in file:
            line = line.strip()
            # Skip comment lines and metadata
            if line.startswith('#') or line.startswith('@') or not line:
                continue
            
            # Parse data lines
            parts = line.split()
            if len(parts) >= 2:
                try:
                    time = float(parts[0])
                    time_data.append(time)
                    
                    # Extract all data columns
                    data_values = [float(x) for x in parts[1:]]
                    if not data_columns:
                        # Initialize data_columns with empty lists
                        data_columns = [[] for _ in range(len(data_values))]
                    
                    for i, value in enumerate(data_values):
                        data_columns[i].append(value)
                        
                except ValueError:
                    # Skip lines that can't be parsed as numbers
                    continue
    
    return np.array(time_data), [np.array(col) for col in data_columns]

def plot_hydrogen_bonds_combined(time_clean, hbonds_clean, time_onco, hbonds_onco, 
                                   time_unit='ps', output_file='hbond_plot.png'):
    """
    Create a combined plot of hydrogen bond number vs time for both clean and onco groups.
    
    Args:
        time_clean: Time array for clean group (can be in ps or ns)
        hbonds_clean: Hydrogen bond count array for clean group
        time_onco: Time array for onco group (can be in ps or ns)
        hbonds_onco: Hydrogen bond count array for onco group
        time_unit: Unit of time ('ps' or 'ns')
        output_file: Output filename
    """
    plt.figure(figsize=(12, 8))
    
    # Convert time to ns if needed
    if time_unit == 'ps':
        time_clean_ns = time_clean / 1000.0
        time_onco_ns = time_onco / 1000.0
        xlabel = 'Time (ns)'
    else:
        time_clean_ns = time_clean
        time_onco_ns = time_onco
        xlabel = 'Time (ns)'
    
    # Plot both groups
    plt.plot(time_clean_ns, hbonds_clean, 'b-', linewidth=2, alpha=0.8, label='Clean', marker='o', markersize=3)
    plt.plot(time_onco_ns, hbonds_onco, 'r-', linewidth=2, alpha=0.8, label='Onco', marker='s', markersize=3)
    
    plt.xlabel(xlabel, fontsize=14)
    plt.ylabel('Number of Hydrogen Bonds', fontsize=14)
    plt.title('Hydrogen Bond Analysis: Clean vs Onco', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12, loc='best')
    
    # Add statistics for both groups
    mean_clean = np.mean(hbonds_clean)
    std_clean = np.std(hbonds_clean)
    max_clean = np.max(hbonds_clean)
    min_clean = np.min(hbonds_clean)
    
    mean_onco = np.mean(hbonds_onco)
    std_onco = np.std(hbonds_onco)
    max_onco = np.max(hbonds_onco)
    min_onco = np.min(hbonds_onco)
    
    stats_text = 'Clean:\n'
    stats_text += f'  Mean: {mean_clean:.2f}\n'
    stats_text += f'  Std: {std_clean:.2f}\n'
    stats_text += f'  Max: {max_clean:.0f}\n'
    stats_text += f'  Min: {min_clean:.0f}\n\n'
    stats_text += 'Onco:\n'
    stats_text += f'  Mean: {mean_onco:.2f}\n'
    stats_text += f'  Std: {std_onco:.2f}\n'
    stats_text += f'  Max: {max_onco:.0f}\n'
    stats_text += f'  Min: {min_onco:.0f}'
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
             fontsize=10, family='monospace')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Hydrogen bond plot saved as {output_file}")
    plt.show()

def main():
    """Main function to run the hydrogen bond plotting script."""
    print("=== GROMACS Hydrogen Bond Analysis Plotting Script ===\n")
    
    # Check for hydrogen bond files
    hbond_clean_file = 'clean_hbond_num.xvg'
    hbond_onco_file = 'onco_hbond_num.xvg'
    
    files_found = []
    if os.path.exists(hbond_clean_file):
        files_found.append(hbond_clean_file)
    if os.path.exists(hbond_onco_file):
        files_found.append(hbond_onco_file)
    
    if not files_found:
        print(f"Error: No hydrogen bond files found!")
        print(f"Looking for: {hbond_clean_file} and/or {hbond_onco_file}")
        return
    
    print(f"Found files: {', '.join(files_found)}\n")
    
    time_clean = None
    hbonds_clean = None
    time_onco = None
    hbonds_onco = None
    
    # Process clean hydrogen bond data
    if os.path.exists(hbond_clean_file):
        print("Processing clean hydrogen bond data...")
        try:
            time_clean, hbond_data = parse_xvg_file(hbond_clean_file)
            hbonds_clean = hbond_data[0]  # First column is hydrogen bond count
            print(f"  Loaded {len(time_clean)} data points")
            print(f"  Time range: {time_clean[0]:.3f} - {time_clean[-1]:.3f} ps")
            print(f"  H-bond count range: {np.min(hbonds_clean):.0f} - {np.max(hbonds_clean):.0f}")
            print()
        except Exception as e:
            print(f"  Error processing clean hydrogen bond data: {e}\n")
    
    # Process onco hydrogen bond data
    if os.path.exists(hbond_onco_file):
        print("Processing onco hydrogen bond data...")
        try:
            time_onco, hbond_data = parse_xvg_file(hbond_onco_file)
            hbonds_onco = hbond_data[0]  # First column is hydrogen bond count
            print(f"  Loaded {len(time_onco)} data points")
            print(f"  Time range: {time_onco[0]:.3f} - {time_onco[-1]:.3f} ps")
            print(f"  H-bond count range: {np.min(hbonds_onco):.0f} - {np.max(hbonds_onco):.0f}")
            print()
        except Exception as e:
            print(f"  Error processing onco hydrogen bond data: {e}\n")
    
    # Create combined plot if both datasets are available
    if time_clean is not None and hbonds_clean is not None and time_onco is not None and hbonds_onco is not None:
        print("Creating combined hydrogen bond plot...")
        plot_hydrogen_bonds_combined(time_clean, hbonds_clean, time_onco, hbonds_onco, time_unit='ps')
        print()
    elif time_clean is not None and hbonds_clean is not None:
        print("Note: Only clean data available. Onco file not found or could not be processed.")
    elif time_onco is not None and hbonds_onco is not None:
        print("Note: Only onco data available. Clean file not found or could not be processed.")
    
    print("Analysis complete!")

if __name__ == "__main__":
    main()
