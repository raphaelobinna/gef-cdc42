#!/usr/bin/env python3
"""
Comprehensive comparison script for sopE vs Onco MD analysis results.
Compares: RMSD, RMSF, Gyration, Contacts, Clustering, and Hydrogen Bonds.
"""

import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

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
    
    if not os.path.exists(filename):
        return None, None
    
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
    
    if not time_data:
        return None, None
    
    return np.array(time_data), [np.array(col) for col in data_columns]

def compare_rmsd(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Compare RMSD (backbone and C-alpha) between sopE and Onco."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    # Backbone RMSD
    sopE_file = os.path.join(sopE_dir, 'rmsd_backbone.xvg')
    onco_file = os.path.join(onco_dir, 'rmsd_backbone.xvg')
    
    ax = axes[0]
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            ax.plot(time, data[0], 'b-', linewidth=1.5, alpha=0.7, label='sopE')
            ax.text(0.98, 0.95, f"sopE: Mean={np.mean(data[0]):.3f} nm", 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            ax.plot(time, data[0], 'r-', linewidth=1.5, alpha=0.7, label='Onco')
            ax.text(0.98, 0.85, f"Onco: Mean={np.mean(data[0]):.3f} nm", 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    ax.set_ylabel('RMSD (nm)', fontsize=12)
    ax.set_title('Backbone RMSD Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    # C-alpha RMSD
    sopE_file = os.path.join(sopE_dir, 'rmsd_ca.xvg')
    onco_file = os.path.join(onco_dir, 'rmsd_ca.xvg')
    
    ax = axes[1]
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            ax.plot(time, data[0], 'b-', linewidth=1.5, alpha=0.7, label='sopE')
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            ax.plot(time, data[0], 'r-', linewidth=1.5, alpha=0.7, label='Onco')
    
    ax.set_xlabel('Time (ns)', fontsize=12)
    ax.set_ylabel('RMSD (nm)', fontsize=12)
    ax.set_title('C-alpha RMSD Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'rmsd_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"RMSD comparison saved to {output_dir}/rmsd_comparison.png")
    plt.close()

def compare_rmsf(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Compare RMSF per residue between sopE and Onco."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    
    sopE_file = os.path.join(sopE_dir, 'rmsf.xvg')
    onco_file = os.path.join(onco_dir, 'rmsf.xvg')
    
    if os.path.exists(sopE_file):
        residue, data = parse_xvg_file(sopE_file)
        if residue is not None:
            ax.plot(residue, data[0], 'b-', linewidth=1.5, alpha=0.7, label='sopE')
            ax.fill_between(residue, data[0], alpha=0.3, color='blue')
    
    if os.path.exists(onco_file):
        residue, data = parse_xvg_file(onco_file)
        if residue is not None:
            ax.plot(residue, data[0], 'r-', linewidth=1.5, alpha=0.7, label='Onco')
            ax.fill_between(residue, data[0], alpha=0.3, color='red')
    
    ax.set_xlabel('Residue Number', fontsize=12)
    ax.set_ylabel('RMSF (nm)', fontsize=12)
    ax.set_title('RMSF per Residue Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'rmsf_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"RMSF comparison saved to {output_dir}/rmsf_comparison.png")
    plt.close()

def compare_gyrate(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Compare radius of gyration between sopE and Onco."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    sopE_file = os.path.join(sopE_dir, 'gyrate.xvg')
    onco_file = os.path.join(onco_dir, 'gyrate.xvg')
    
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            ax.plot(time, data[0], 'b-', linewidth=1.5, alpha=0.7, label='sopE (Total Rg)')
            mean_rg_sopE = np.mean(data[0])
            ax.axhline(mean_rg_sopE, color='blue', linestyle='--', alpha=0.5, linewidth=1)
            ax.text(0.98, 0.95, f"sopE: Mean Rg = {mean_rg_sopE:.3f} nm", 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            ax.plot(time, data[0], 'r-', linewidth=1.5, alpha=0.7, label='Onco (Total Rg)')
            mean_rg_onco = np.mean(data[0])
            ax.axhline(mean_rg_onco, color='red', linestyle='--', alpha=0.5, linewidth=1)
            ax.text(0.98, 0.85, f"Onco: Mean Rg = {mean_rg_onco:.3f} nm", 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    ax.set_xlabel('Time (ns)', fontsize=12)
    ax.set_ylabel('Radius of Gyration (nm)', fontsize=12)
    ax.set_title('Radius of Gyration Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'gyrate_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Gyration comparison saved to {output_dir}/gyrate_comparison.png")
    plt.close()

def compare_contacts(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Compare contact maps (number of contacts) between sopE and Onco."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Minimum distance
    sopE_file = os.path.join(sopE_dir, 'mindist.xvg')
    onco_file = os.path.join(onco_dir, 'mindist.xvg')
    
    ax = axes[0]
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            ax.plot(time, data[0], 'b-', linewidth=1.5, alpha=0.7, label='sopE')
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            ax.plot(time, data[0], 'r-', linewidth=1.5, alpha=0.7, label='Onco')
    
    ax.set_xlabel('Time (ns)', fontsize=12)
    ax.set_ylabel('Minimum Distance (nm)', fontsize=12)
    ax.set_title('Minimum Distance Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    # Number of contacts
    sopE_file = os.path.join(sopE_dir, 'numcont.xvg')
    onco_file = os.path.join(onco_dir, 'numcont.xvg')
    
    ax = axes[1]
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            ax.plot(time, data[0], 'b-', linewidth=1.5, alpha=0.7, label='sopE')
            mean_cont_sopE = np.mean(data[0])
            ax.text(0.98, 0.95, f"sopE: Mean = {mean_cont_sopE:.1f}", 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            ax.plot(time, data[0], 'r-', linewidth=1.5, alpha=0.7, label='Onco')
            mean_cont_onco = np.mean(data[0])
            ax.text(0.98, 0.85, f"Onco: Mean = {mean_cont_onco:.1f}", 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    ax.set_xlabel('Time (ns)', fontsize=12)
    ax.set_ylabel('Number of Contacts', fontsize=12)
    ax.set_title('Number of Contacts Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'contacts_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Contacts comparison saved to {output_dir}/contacts_comparison.png")
    plt.close()

def compare_clustering(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Compare clustering results between sopE and Onco."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Cluster sizes
    sopE_file = os.path.join(sopE_dir, 'cluster_sizes.xvg')
    onco_file = os.path.join(onco_dir, 'cluster_sizes.xvg')
    
    ax = axes[0]
    if os.path.exists(sopE_file):
        cluster_id, data = parse_xvg_file(sopE_file)
        if cluster_id is not None:
            ax.bar(cluster_id - 0.2, data[0], width=0.4, alpha=0.7, label='sopE', color='blue')
    
    if os.path.exists(onco_file):
        cluster_id, data = parse_xvg_file(onco_file)
        if cluster_id is not None:
            ax.bar(cluster_id + 0.2, data[0], width=0.4, alpha=0.7, label='Onco', color='red')
    
    ax.set_xlabel('Cluster ID', fontsize=12)
    ax.set_ylabel('Cluster Size', fontsize=12)
    ax.set_title('Cluster Sizes Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(loc='best')
    
    # RMSD distribution
    sopE_file = os.path.join(sopE_dir, 'rmsd_distribution.xvg')
    onco_file = os.path.join(onco_dir, 'rmsd_distribution.xvg')
    
    ax = axes[1]
    if os.path.exists(sopE_file):
        rmsd, data = parse_xvg_file(sopE_file)
        if rmsd is not None:
            ax.plot(rmsd, data[0], 'b-', linewidth=1.5, alpha=0.7, label='sopE')
    
    if os.path.exists(onco_file):
        rmsd, data = parse_xvg_file(onco_file)
        if rmsd is not None:
            ax.plot(rmsd, data[0], 'r-', linewidth=1.5, alpha=0.7, label='Onco')
    
    ax.set_xlabel('RMSD (nm)', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title('RMSD Distribution Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'clustering_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Clustering comparison saved to {output_dir}/clustering_comparison.png")
    plt.close()

def compare_hbonds(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Compare hydrogen bonds between sopE and Onco."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    sopE_file = os.path.join(sopE_dir, 'sopE_hbond_num.xvg')
    onco_file = os.path.join(onco_dir, 'onco_hbond_num.xvg')
    
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            time_ns = time / 1000.0  # Convert ps to ns
            ax.plot(time_ns, data[0], 'b-', linewidth=1.5, alpha=0.7, label='sopE', 
                   marker='o', markersize=3)
            mean_hb_sopE = np.mean(data[0])
            ax.text(0.98, 0.95, f"sopE: Mean = {mean_hb_sopE:.2f}", 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            time_ns = time / 1000.0  # Convert ps to ns
            ax.plot(time_ns, data[0], 'r-', linewidth=1.5, alpha=0.7, label='Onco', 
                   marker='s', markersize=3)
            mean_hb_onco = np.mean(data[0])
            ax.text(0.98, 0.85, f"Onco: Mean = {mean_hb_onco:.2f}", 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    ax.set_xlabel('Time (ns)', fontsize=12)
    ax.set_ylabel('Number of Hydrogen Bonds', fontsize=12)
    ax.set_title('Hydrogen Bond Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hbonds_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Hydrogen bonds comparison saved to {output_dir}/hbonds_comparison.png")
    plt.close()

def generate_summary_report(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Generate a text summary report comparing key metrics."""
    os.makedirs(output_dir, exist_ok=True)
    
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("MD ANALYSIS COMPARISON: sopE vs Onco")
    report_lines.append("=" * 70)
    report_lines.append("")
    
    # RMSD Backbone
    sopE_file = os.path.join(sopE_dir, 'rmsd_backbone.xvg')
    onco_file = os.path.join(onco_dir, 'rmsd_backbone.xvg')
    if os.path.exists(sopE_file) and os.path.exists(onco_file):
        _, sopE_data = parse_xvg_file(sopE_file)
        _, onco_data = parse_xvg_file(onco_file)
        if sopE_data and onco_data:
            report_lines.append("BACKBONE RMSD:")
            report_lines.append(f"  sopE:  Mean = {np.mean(sopE_data[0]):.4f} nm, Std = {np.std(sopE_data[0]):.4f} nm")
            report_lines.append(f"  Onco:  Mean = {np.mean(onco_data[0]):.4f} nm, Std = {np.std(onco_data[0]):.4f} nm")
            diff = np.mean(onco_data[0]) - np.mean(sopE_data[0])
            report_lines.append(f"  Difference: {diff:+.4f} nm ({'Onco higher' if diff > 0 else 'sopE higher'})")
            report_lines.append("")
    
    # RMSF
    sopE_file = os.path.join(sopE_dir, 'rmsf.xvg')
    onco_file = os.path.join(onco_dir, 'rmsf.xvg')
    if os.path.exists(sopE_file) and os.path.exists(onco_file):
        _, sopE_data = parse_xvg_file(sopE_file)
        _, onco_data = parse_xvg_file(onco_file)
        if sopE_data and onco_data:
            report_lines.append("RMSF (Root Mean Square Fluctuation):")
            report_lines.append(f"  sopE:  Mean = {np.mean(sopE_data[0]):.4f} nm, Max = {np.max(sopE_data[0]):.4f} nm")
            report_lines.append(f"  Onco:  Mean = {np.mean(onco_data[0]):.4f} nm, Max = {np.max(onco_data[0]):.4f} nm")
            report_lines.append("")
    
    # Radius of Gyration
    sopE_file = os.path.join(sopE_dir, 'gyrate.xvg')
    onco_file = os.path.join(onco_dir, 'gyrate.xvg')
    if os.path.exists(sopE_file) and os.path.exists(onco_file):
        _, sopE_data = parse_xvg_file(sopE_file)
        _, onco_data = parse_xvg_file(onco_file)
        if sopE_data and onco_data:
            report_lines.append("RADIUS OF GYRATION:")
            report_lines.append(f"  sopE:  Mean = {np.mean(sopE_data[0]):.4f} nm, Std = {np.std(sopE_data[0]):.4f} nm")
            report_lines.append(f"  Onco:  Mean = {np.mean(onco_data[0]):.4f} nm, Std = {np.std(onco_data[0]):.4f} nm")
            diff = np.mean(onco_data[0]) - np.mean(sopE_data[0])
            report_lines.append(f"  Difference: {diff:+.4f} nm ({'Onco more extended' if diff > 0 else 'sopE more extended'})")
            report_lines.append("")
    
    # Hydrogen Bonds
    sopE_file = os.path.join(sopE_dir, 'sopE_hbond_num.xvg')
    onco_file = os.path.join(onco_dir, 'onco_hbond_num.xvg')
    if os.path.exists(sopE_file) and os.path.exists(onco_file):
        _, sopE_data = parse_xvg_file(sopE_file)
        _, onco_data = parse_xvg_file(onco_file)
        if sopE_data and onco_data:
            report_lines.append("HYDROGEN BONDS:")
            report_lines.append(f"  sopE:  Mean = {np.mean(sopE_data[0]):.2f}, Range = {np.min(sopE_data[0]):.0f}-{np.max(sopE_data[0]):.0f}")
            report_lines.append(f"  Onco:  Mean = {np.mean(onco_data[0]):.2f}, Range = {np.min(onco_data[0]):.0f}-{np.max(onco_data[0]):.0f}")
            diff = np.mean(onco_data[0]) - np.mean(sopE_data[0])
            report_lines.append(f"  Difference: {diff:+.2f} ({'Onco has more H-bonds' if diff > 0 else 'sopE has more H-bonds'})")
            report_lines.append("")
    
    # Contacts
    sopE_file = os.path.join(sopE_dir, 'numcont.xvg')
    onco_file = os.path.join(onco_dir, 'numcont.xvg')
    if os.path.exists(sopE_file) and os.path.exists(onco_file):
        _, sopE_data = parse_xvg_file(sopE_file)
        _, onco_data = parse_xvg_file(onco_file)
        if sopE_data and onco_data:
            report_lines.append("NUMBER OF CONTACTS (d < 0.6 nm):")
            report_lines.append(f"  sopE:  Mean = {np.mean(sopE_data[0]):.1f}")
            report_lines.append(f"  Onco:  Mean = {np.mean(onco_data[0]):.1f}")
            diff = np.mean(onco_data[0]) - np.mean(sopE_data[0])
            report_lines.append(f"  Difference: {diff:+.1f} ({'Onco has more contacts' if diff > 0 else 'sopE has more contacts'})")
            report_lines.append("")
    
    report_lines.append("=" * 70)
    
    report_text = "\n".join(report_lines)
    
    # Save to file
    report_file = os.path.join(output_dir, 'comparison_summary.txt')
    with open(report_file, 'w') as f:
        f.write(report_text)
    
    # Print to console
    print("\n" + report_text + "\n")
    print(f"Summary report saved to {report_file}")

def main():
    """Main function to run all comparisons."""
    print("=" * 70)
    print("COMPREHENSIVE MD ANALYSIS COMPARISON: sopE vs Onco")
    print("=" * 70)
    print()
    
    sopE_dir = 'sopE'
    onco_dir = 'onco'
    output_dir = 'comparison_plots'
    
    # Check directories exist
    if not os.path.exists(sopE_dir):
        print(f"Error: Directory '{sopE_dir}' not found!")
        return
    
    if not os.path.exists(onco_dir):
        print(f"Error: Directory '{onco_dir}' not found!")
        return
    
    print(f"Comparing results from:")
    print(f"  sopE: {sopE_dir}/")
    print(f"  Onco: {onco_dir}/")
    print(f"Output directory: {output_dir}/")
    print()
    
    # Run all comparisons
    print("1. Comparing RMSD (Backbone & C-alpha)...")
    compare_rmsd(sopE_dir, onco_dir, output_dir)
    
    print("2. Comparing RMSF per residue...")
    compare_rmsf(sopE_dir, onco_dir, output_dir)
    
    print("3. Comparing Radius of Gyration...")
    compare_gyrate(sopE_dir, onco_dir, output_dir)
    
    print("4. Comparing Contacts...")
    compare_contacts(sopE_dir, onco_dir, output_dir)
    
    print("5. Comparing Clustering...")
    compare_clustering(sopE_dir, onco_dir, output_dir)
    
    print("6. Comparing Hydrogen Bonds...")
    compare_hbonds(sopE_dir, onco_dir, output_dir)
    
    print("7. Generating summary report...")
    generate_summary_report(sopE_dir, onco_dir, output_dir)
    
    print()
    print("=" * 70)
    print("All comparisons complete!")
    print(f"Check '{output_dir}/' for all plots and summary report.")
    print("=" * 70)

if __name__ == "__main__":
    main()

