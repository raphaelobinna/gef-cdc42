#!/usr/bin/env python3
"""
Calculate and compare Dynamic Cross-Correlation Matrix (DCCM) for sopE and Onco.
"""

import MDAnalysis as mda
from MDAnalysis.analysis import align
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

def calculate_dccm(topology_file, xtc_file, output_prefix='dccm'):
    """
    Calculate Dynamic Cross-Correlation Matrix (DCCM) from MD trajectory.
    
    Args:
        topology_file: Path to topology file (.gro or .tpr)
        xtc_file: Path to trajectory file (.xtc)
        output_prefix: Prefix for output files
        
    Returns:
        corr_matrix: Normalized correlation matrix
        n_residues: Number of residues
    """
    print(f"  Loading trajectory: {xtc_file}")
    print(f"  Using topology: {topology_file}")
    u = mda.Universe(topology_file, xtc_file)
    
    # Select C-alpha atoms
    ca = u.select_atoms('name CA')
    n_atoms = len(ca)
    print(f"  Found {n_atoms} C-alpha atoms")
    
    # Align trajectory to backbone
    print("  Aligning trajectory...")
    align.AlignTraj(u, u, select='backbone', in_memory=True).run()
    
    # Calculate position deviations
    print("  Calculating position deviations...")
    positions = np.array([ca.positions for ts in u.trajectory])
    mean_pos = positions.mean(axis=0)
    deviations = positions - mean_pos
    
    print("  Computing correlation matrix...")
    # Calculate correlation matrix using proper covariance normalization
    n_frames = len(u.trajectory)
    corr_matrix = np.zeros((n_atoms, n_atoms))
    
    # Calculate variance for each atom (for normalization)
    variances = np.zeros(n_atoms)
    for i in range(n_atoms):
        dev_i = deviations[:, i, :].flatten()
        variances[i] = np.dot(dev_i, dev_i)
    
    # Calculate correlation matrix
    for i in range(n_atoms):
        for j in range(n_atoms):
            if i <= j:  # Only calculate upper triangle
                # Flatten deviations for atoms i and j
                dev_i = deviations[:, i, :].flatten()
                dev_j = deviations[:, j, :].flatten()
                
                # Calculate covariance
                covariance = np.dot(dev_i, dev_j)
                
                # Normalize by standard deviations
                if variances[i] > 0 and variances[j] > 0:
                    corr_matrix[i, j] = covariance / np.sqrt(variances[i] * variances[j])
                else:
                    corr_matrix[i, j] = 0.0
                
                corr_matrix[j, i] = corr_matrix[i, j]  # Symmetric
    
    print("  Normalizing correlation matrix...")
    # Clip values to valid range [-1, 1]
    corr_matrix = np.clip(corr_matrix, -1.0, 1.0)
    
    return corr_matrix, n_atoms

def plot_dccm_single(corr_matrix, title, output_file, n_residues=None):
    """Plot a single DCCM."""
    plt.figure(figsize=(10, 8))
    
    # Create plot
    im = plt.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto', 
                    origin='lower', interpolation='nearest')
    
    # Add colorbar
    cbar = plt.colorbar(im, label='Cross-correlation coefficient', shrink=0.8)
    cbar.set_label('Cross-correlation coefficient', fontsize=12)
    
    plt.xlabel('Residue Number', fontsize=12)
    plt.ylabel('Residue Number', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"    Saved: {output_file}")
    plt.close()

def plot_dccm_comparison(corr_sopE, corr_onco, output_file='comparison_plots/dccm_comparison.png'):
    """Plot side-by-side comparison of DCCM for both systems."""
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Find common scale
    vmin = min(np.nanmin(corr_sopE), np.nanmin(corr_onco))
    vmax = max(np.nanmax(corr_sopE), np.nanmax(corr_onco))
    
    # Plot sopE
    ax = axes[0]
    im1 = ax.imshow(corr_sopE, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto', 
                    origin='lower', interpolation='nearest')
    ax.set_xlabel('Residue Number', fontsize=12)
    ax.set_ylabel('Residue Number', fontsize=12)
    ax.set_title('sopE DCCM', fontsize=14, fontweight='bold')
    plt.colorbar(im1, ax=ax, label='Cross-correlation', shrink=0.8)
    
    # Plot Onco
    ax = axes[1]
    im2 = ax.imshow(corr_onco, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto', 
                    origin='lower', interpolation='nearest')
    ax.set_xlabel('Residue Number', fontsize=12)
    ax.set_ylabel('Residue Number', fontsize=12)
    ax.set_title('Onco DCCM', fontsize=14, fontweight='bold')
    plt.colorbar(im2, ax=ax, label='Cross-correlation', shrink=0.8)
    
    plt.suptitle('Dynamic Cross-Correlation Matrix Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"    Comparison plot saved: {output_file}")
    plt.close()

def plot_dccm_difference(corr_sopE, corr_onco, output_file='comparison_plots/dccm_difference.png'):
    """Plot the difference between DCCM matrices."""
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
    
    # Ensure same size
    min_size = min(corr_sopE.shape[0], corr_onco.shape[0])
    diff = corr_sopE[:min_size, :min_size] - corr_onco[:min_size, :min_size]
    
    plt.figure(figsize=(10, 8))
    
    im = plt.imshow(diff, cmap='RdBu_r', aspect='auto', origin='lower', 
                    interpolation='nearest', vmin=-0.5, vmax=0.5)
    
    cbar = plt.colorbar(im, label='Correlation difference (sopE - Onco)', shrink=0.8)
    cbar.set_label('Correlation difference (sopE - Onco)', fontsize=12)
    
    plt.xlabel('Residue Number', fontsize=12)
    plt.ylabel('Residue Number', fontsize=12)
    plt.title('DCCM Difference (sopE - Onco)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"    Difference plot saved: {output_file}")
    plt.close()

def analyze_dccm_statistics(corr_matrix, name):
    """Calculate and print statistics about DCCM."""
    # Flatten upper triangle (excluding diagonal)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    upper_triangle = corr_matrix[mask]
    
    print(f"  {name} DCCM Statistics:")
    print(f"    Mean correlation: {np.mean(upper_triangle):.4f}")
    print(f"    Std correlation: {np.std(upper_triangle):.4f}")
    print(f"    Min correlation: {np.min(upper_triangle):.4f}")
    print(f"    Max correlation: {np.max(upper_triangle):.4f}")
    print(f"    Positive correlations: {np.sum(upper_triangle > 0) / len(upper_triangle) * 100:.1f}%")
    print(f"    Strong correlations (|r| > 0.5): {np.sum(np.abs(upper_triangle) > 0.5) / len(upper_triangle) * 100:.1f}%")

def main():
    """Main function to calculate DCCM for both systems."""
    print("=" * 70)
    print("DYNAMIC CROSS-CORRELATION MATRIX (DCCM) ANALYSIS")
    print("=" * 70)
    print()
    
    sopE_dir = 'sopE'
    onco_dir = 'onco'
    output_dir = 'comparison_plots'
    
    os.makedirs(output_dir, exist_ok=True)
    
    # File paths - try gro files first, fall back to tpr
    sopE_top = os.path.join(sopE_dir, 'topol.gro')
    if not os.path.exists(sopE_top):
        sopE_top = os.path.join(sopE_dir, 'md.tpr')
    sopE_xtc = os.path.join(sopE_dir, 'md_fit.xtc')
    
    onco_top = os.path.join(onco_dir, 'topol.gro')
    if not os.path.exists(onco_top):
        onco_top = os.path.join(onco_dir, 'md.tpr')
    onco_xtc = os.path.join(onco_dir, 'md_fit.xtc')
    
    # Check files exist
    for f in [sopE_top, sopE_xtc, onco_top, onco_xtc]:
        if not os.path.exists(f):
            print(f"Error: File not found: {f}")
            return
    
    # Calculate DCCM for sopE
    print("1. Calculating DCCM for sopE...")
    try:
        corr_sopE, n_sopE = calculate_dccm(sopE_top, sopE_xtc, 'sopE')
        analyze_dccm_statistics(corr_sopE, 'sopE')
        plot_dccm_single(corr_sopE, 'sopE Dynamic Cross-Correlation Matrix', 
                        os.path.join(output_dir, 'dccm_sopE.png'), n_sopE)
        # Save matrix
        np.save(os.path.join(output_dir, 'dccm_sopE.npy'), corr_sopE)
        print("    Matrix saved: comparison_plots/dccm_sopE.npy")
        print()
    except Exception as e:
        print(f"  Error processing sopE: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Calculate DCCM for Onco
    print("2. Calculating DCCM for Onco...")
    try:
        corr_onco, n_onco = calculate_dccm(onco_top, onco_xtc, 'onco')
        analyze_dccm_statistics(corr_onco, 'Onco')
        plot_dccm_single(corr_onco, 'Onco Dynamic Cross-Correlation Matrix', 
                        os.path.join(output_dir, 'dccm_onco.png'), n_onco)
        # Save matrix
        np.save(os.path.join(output_dir, 'dccm_onco.npy'), corr_onco)
        print("    Matrix saved: comparison_plots/dccm_onco.npy")
        print()
    except Exception as e:
        print(f"  Error processing Onco: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Comparison plots
    print("3. Creating comparison plots...")
    try:
        plot_dccm_comparison(corr_sopE, corr_onco)
        plot_dccm_difference(corr_sopE, corr_onco)
        print()
    except Exception as e:
        print(f"  Error creating comparison plots: {e}")
        import traceback
        traceback.print_exc()
    
    print("=" * 70)
    print("DCCM analysis complete!")
    print(f"All plots and matrices saved in '{output_dir}/'")
    print("=" * 70)

if __name__ == "__main__":
    main()

