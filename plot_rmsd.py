#!/usr/bin/env python3
"""
Script to plot RMSD data from GROMACS XVG file using matplotlib.
"""

import matplotlib.pyplot as plt
import numpy as np
import re

def parse_xvg_file(filename):
    """
    Parse GROMACS XVG file and extract time and RMSD data.
    
    Args:
        filename (str): Path to the XVG file
        
    Returns:
        tuple: (time_array, rmsd_array)
    """
    time_data = []
    rmsd_data = []
    
    with open(filename, 'r') as file:
        for line in file:
            line = line.strip()
            # Skip comment lines and metadata
            if line.startswith('#') or line.startswith('@') or not line:
                continue
            
            # Parse data lines (should contain two numbers)
            parts = line.split()
            if len(parts) >= 2:
                try:
                    time = float(parts[0])
                    rmsd = float(parts[1])
                    time_data.append(time)
                    rmsd_data.append(rmsd)
                except ValueError:
                    # Skip lines that can't be parsed as numbers
                    continue
    
    return np.array(time_data), np.array(rmsd_data)

def plot_rmsd(time, rmsd, output_file='rmsd_plot.png'):
    """
    Create a plot of RMSD vs time.
    
    Args:
        time (array): Time data in ns
        rmsd (array): RMSD data in nm
        output_file (str): Output filename for the plot
    """
    plt.figure(figsize=(12, 8))
    
    # Create the plot
    plt.plot(time, rmsd, 'b-', linewidth=1.5, alpha=0.8)
    
    # Customize the plot
    plt.xlabel('Time (ns)', fontsize=14)
    plt.ylabel('RMSD (nm)', fontsize=14)
    plt.title('Root Mean Square Deviation (RMSD) vs Time', fontsize=16, fontweight='bold')
    
    # Add grid for better readability
    plt.grid(True, alpha=0.3)
    
    # Add some statistics
    mean_rmsd = np.mean(rmsd)
    std_rmsd = np.std(rmsd)
    max_rmsd = np.max(rmsd)
    
    # Add text box with statistics
    stats_text = f'Mean RMSD: {mean_rmsd:.3f} nm\n'
    stats_text += f'Std RMSD: {std_rmsd:.3f} nm\n'
    stats_text += f'Max RMSD: {max_rmsd:.3f} nm\n'
    stats_text += f'Data points: {len(rmsd)}'
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
             fontsize=10)
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Plot saved as {output_file}")
    
    # Show the plot
    plt.show()

def main():
    """Main function to run the RMSD plotting script."""
    xvg_file = 'rmsd.xvg'
    
    print("Parsing XVG file...")
    try:
        time, rmsd = parse_xvg_file(xvg_file)
        print(f"Successfully loaded {len(time)} data points")
        print(f"Time range: {time[0]:.3f} - {time[-1]:.3f} ns")
        print(f"RMSD range: {np.min(rmsd):.3f} - {np.max(rmsd):.3f} nm")
        
        print("Creating plot...")
        plot_rmsd(time, rmsd)
        
    except FileNotFoundError:
        print(f"Error: Could not find file '{xvg_file}'")
        print("Make sure the file exists in the current directory.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
