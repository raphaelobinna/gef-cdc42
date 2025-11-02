#!/usr/bin/env python3
"""
Analyze chain-to-chain contacts for sopE and Onco proteins.
Identifies similarities, differences, and regions of high/low contact density.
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

def analyze_contact_statistics(time, data, name):
    """Calculate detailed statistics for contact data."""
    if time is None or data is None or len(data) == 0:
        return None
    
    values = data[0]  # First column
    
    stats = {
        'name': name,
        'mean': np.mean(values),
        'std': np.std(values),
        'min': np.min(values),
        'max': np.max(values),
        'median': np.median(values),
        'q25': np.percentile(values, 25),
        'q75': np.percentile(values, 75),
        'range': np.max(values) - np.min(values),
        'cv': np.std(values) / np.mean(values) if np.mean(values) > 0 else 0,  # Coefficient of variation
    }
    
    return stats

def plot_minimum_distance_comparison(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Compare minimum distances between chains."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    sopE_file = os.path.join(sopE_dir, 'chains_mindist.xvg')
    onco_file = os.path.join(onco_dir, 'chains_mindist.xvg')
    
    # Plot time series
    ax = axes[0]
    sopE_stats = None
    onco_stats = None
    
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            time_ns = time / 1000.0  # Convert ps to ns
            ax.plot(time_ns, data[0], 'b-', linewidth=1.5, alpha=0.7, label='sopE')
            sopE_stats = analyze_contact_statistics(time, data, 'sopE')
            mean_dist = np.mean(data[0])
            ax.axhline(mean_dist, color='blue', linestyle='--', alpha=0.5, linewidth=1)
            ax.text(0.02, 0.95, f"sopE: Mean = {mean_dist:.4f} nm", 
                   transform=ax.transAxes, ha='left', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            time_ns = time / 1000.0  # Convert ps to ns
            ax.plot(time_ns, data[0], 'r-', linewidth=1.5, alpha=0.7, label='Onco')
            onco_stats = analyze_contact_statistics(time, data, 'Onco')
            mean_dist = np.mean(data[0])
            ax.axhline(mean_dist, color='red', linestyle='--', alpha=0.5, linewidth=1)
            ax.text(0.02, 0.85, f"Onco: Mean = {mean_dist:.4f} nm", 
                   transform=ax.transAxes, ha='left', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    ax.set_ylabel('Minimum Distance (nm)', fontsize=12)
    ax.set_title('Minimum Distance Between Chains A-B Over Time', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    # Plot distribution
    ax = axes[1]
    if sopE_stats:
        if os.path.exists(sopE_file):
            time, data = parse_xvg_file(sopE_file)
            if time is not None:
                ax.hist(data[0], bins=30, alpha=0.6, color='blue', label='sopE', density=True)
    
    if onco_stats:
        if os.path.exists(onco_file):
            time, data = parse_xvg_file(onco_file)
            if time is not None:
                ax.hist(data[0], bins=30, alpha=0.6, color='red', label='Onco', density=True)
    
    ax.set_xlabel('Minimum Distance (nm)', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title('Distribution of Minimum Distances', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'chains_mindist_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Minimum distance comparison saved to {output_dir}/chains_mindist_comparison.png")
    plt.close()
    
    return sopE_stats, onco_stats

def plot_number_contacts_comparison(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Compare number of contacts between chains."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    sopE_file = os.path.join(sopE_dir, 'chains_numcont.xvg')
    onco_file = os.path.join(onco_dir, 'chains_numcont.xvg')
    
    sopE_stats = None
    onco_stats = None
    
    # Plot time series
    ax = axes[0]
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            time_ns = time / 1000.0  # Convert ps to ns
            ax.plot(time_ns, data[0], 'b-', linewidth=1.5, alpha=0.7, label='sopE')
            sopE_stats = analyze_contact_statistics(time, data, 'sopE')
            mean_cont = np.mean(data[0])
            ax.axhline(mean_cont, color='blue', linestyle='--', alpha=0.5, linewidth=1)
            ax.text(0.98, 0.95, f"sopE: Mean = {mean_cont:.1f} contacts", 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            time_ns = time / 1000.0  # Convert ps to ns
            ax.plot(time_ns, data[0], 'r-', linewidth=1.5, alpha=0.7, label='Onco')
            onco_stats = analyze_contact_statistics(time, data, 'Onco')
            mean_cont = np.mean(data[0])
            ax.axhline(mean_cont, color='red', linestyle='--', alpha=0.5, linewidth=1)
            ax.text(0.98, 0.85, f"Onco: Mean = {mean_cont:.1f} contacts", 
                   transform=ax.transAxes, ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    ax.set_ylabel('Number of Contacts', fontsize=12)
    ax.set_title('Number of Contacts Between Chains A-B Over Time', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    # Plot distribution
    ax = axes[1]
    if sopE_stats:
        if os.path.exists(sopE_file):
            time, data = parse_xvg_file(sopE_file)
            if time is not None:
                ax.hist(data[0], bins=30, alpha=0.6, color='blue', label='sopE', density=True)
    
    if onco_stats:
        if os.path.exists(onco_file):
            time, data = parse_xvg_file(onco_file)
            if time is not None:
                ax.hist(data[0], bins=30, alpha=0.6, color='red', label='Onco', density=True)
    
    ax.set_xlabel('Number of Contacts', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title('Distribution of Contact Numbers', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'chains_numcont_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Number of contacts comparison saved to {output_dir}/chains_numcont_comparison.png")
    plt.close()
    
    return sopE_stats, onco_stats

def plot_contact_timeseries_detailed(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Create enhanced time series plots with smoothing and region highlighting."""
    os.makedirs(output_dir, exist_ok=True)
    
    sopE_file = os.path.join(sopE_dir, 'chains_numcont.xvg')
    onco_file = os.path.join(onco_dir, 'chains_numcont.xvg')
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    
    # sopE detailed time series
    ax = axes[0]
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            time_ns = time / 1000.0
            values = data[0]
            
            # Plot raw data
            ax.plot(time_ns, values, 'b-', linewidth=1, alpha=0.4, label='Raw data')
            
            # Plot smoothed data (moving average)
            window_size = max(5, len(values) // 20)
            if window_size % 2 == 0:
                window_size += 1
            smoothed = np.convolve(values, np.ones(window_size)/window_size, mode='same')
            ax.plot(time_ns, smoothed, 'b-', linewidth=2, alpha=0.9, label='Smoothed (moving avg)')
            
            # Highlight high/low contact regions
            high_threshold = np.percentile(values, 75)
            low_threshold = np.percentile(values, 25)
            mean_cont = np.mean(values)
            
            ax.axhline(mean_cont, color='blue', linestyle='--', linewidth=1.5, label=f'Mean ({mean_cont:.1f})')
            ax.axhspan(high_threshold, np.max(values), alpha=0.1, color='green', label='High contacts (>75th)')
            ax.axhspan(np.min(values), low_threshold, alpha=0.1, color='red', label='Low contacts (<25th)')
            
            ax.fill_between(time_ns, values, mean_cont, where=(values > mean_cont), 
                           alpha=0.2, color='blue', interpolate=True)
            ax.fill_between(time_ns, values, mean_cont, where=(values <= mean_cont), 
                           alpha=0.2, color='red', interpolate=True)
            
            ax.set_ylabel('Number of Contacts', fontsize=12)
            ax.set_title('sopE: Contact Number Time Series', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best', fontsize=9)
    
    # Onco detailed time series
    ax = axes[1]
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            time_ns = time / 1000.0
            values = data[0]
            
            # Plot raw data
            ax.plot(time_ns, values, 'r-', linewidth=1, alpha=0.4, label='Raw data')
            
            # Plot smoothed data
            window_size = max(5, len(values) // 20)
            if window_size % 2 == 0:
                window_size += 1
            smoothed = np.convolve(values, np.ones(window_size)/window_size, mode='same')
            ax.plot(time_ns, smoothed, 'r-', linewidth=2, alpha=0.9, label='Smoothed (moving avg)')
            
            # Highlight high/low contact regions
            high_threshold = np.percentile(values, 75)
            low_threshold = np.percentile(values, 25)
            mean_cont = np.mean(values)
            
            ax.axhline(mean_cont, color='red', linestyle='--', linewidth=1.5, label=f'Mean ({mean_cont:.1f})')
            ax.axhspan(high_threshold, np.max(values), alpha=0.1, color='green', label='High contacts (>75th)')
            ax.axhspan(np.min(values), low_threshold, alpha=0.1, color='orange', label='Low contacts (<25th)')
            
            ax.fill_between(time_ns, values, mean_cont, where=(values > mean_cont), 
                           alpha=0.2, color='red', interpolate=True)
            ax.fill_between(time_ns, values, mean_cont, where=(values <= mean_cont), 
                           alpha=0.2, color='orange', interpolate=True)
            
            ax.set_xlabel('Time (ns)', fontsize=12)
            ax.set_ylabel('Number of Contacts', fontsize=12)
            ax.set_title('Onco: Contact Number Time Series', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'contact_timeseries_detailed.png'), dpi=300, bbox_inches='tight')
    print(f"Detailed time series saved to {output_dir}/contact_timeseries_detailed.png")
    plt.close()

def create_contact_frequency_matrix(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Create contact frequency matrices showing contact patterns over time."""
    os.makedirs(output_dir, exist_ok=True)
    
    sopE_file = os.path.join(sopE_dir, 'chains_numcont.xvg')
    onco_file = os.path.join(onco_dir, 'chains_numcont.xvg')
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    # sopE frequency matrix
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            time_ns = time / 1000.0
            values = data[0]
            
            # Create binned frequency matrix
            n_bins = 20
            time_bins = np.linspace(0, time_ns[-1], n_bins + 1)
            contact_bins = np.linspace(np.min(values), np.max(values), n_bins + 1)
            
            frequency_matrix = np.zeros((n_bins, n_bins))
            
            for i in range(len(time_ns)):
                t_bin = np.digitize(time_ns[i], time_bins) - 1
                c_bin = np.digitize(values[i], contact_bins) - 1
                t_bin = min(t_bin, n_bins - 1)
                c_bin = min(c_bin, n_bins - 1)
                frequency_matrix[c_bin, t_bin] += 1
            
            # Normalize by row
            row_sums = frequency_matrix.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1  # Avoid division by zero
            frequency_matrix_norm = frequency_matrix / row_sums
            
            ax = axes[0]
            im = ax.imshow(frequency_matrix_norm, aspect='auto', origin='lower', 
                          cmap='YlOrRd', interpolation='nearest')
            
            # Set ticks
            time_ticks = np.linspace(0, n_bins-1, 6)
            time_labels = [f'{time_bins[int(i*(n_bins/6))]:.2f}' for i in range(6)]
            ax.set_xticks(time_ticks)
            ax.set_xticklabels(time_labels)
            
            contact_ticks = np.linspace(0, n_bins-1, 6)
            contact_labels = [f'{int(contact_bins[int(i*(n_bins/6))])}' for i in range(6)]
            ax.set_yticks(contact_ticks)
            ax.set_yticklabels(contact_labels)
            
            ax.set_xlabel('Time (ns)', fontsize=12)
            ax.set_ylabel('Number of Contacts', fontsize=12)
            ax.set_title('sopE: Contact Frequency Matrix', fontsize=14, fontweight='bold')
            
            plt.colorbar(im, ax=ax, label='Normalized Frequency')
    
    # Onco frequency matrix
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            time_ns = time / 1000.0
            values = data[0]
            
            # Create binned frequency matrix
            n_bins = 20
            time_bins = np.linspace(0, time_ns[-1], n_bins + 1)
            contact_bins = np.linspace(np.min(values), np.max(values), n_bins + 1)
            
            frequency_matrix = np.zeros((n_bins, n_bins))
            
            for i in range(len(time_ns)):
                t_bin = np.digitize(time_ns[i], time_bins) - 1
                c_bin = np.digitize(values[i], contact_bins) - 1
                t_bin = min(t_bin, n_bins - 1)
                c_bin = min(c_bin, n_bins - 1)
                frequency_matrix[c_bin, t_bin] += 1
            
            # Normalize by row
            row_sums = frequency_matrix.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            frequency_matrix_norm = frequency_matrix / row_sums
            
            ax = axes[1]
            im = ax.imshow(frequency_matrix_norm, aspect='auto', origin='lower', 
                          cmap='YlOrRd', interpolation='nearest')
            
            # Set ticks
            time_ticks = np.linspace(0, n_bins-1, 6)
            time_labels = [f'{time_bins[int(i*(n_bins/6))]:.2f}' for i in range(6)]
            ax.set_xticks(time_ticks)
            ax.set_xticklabels(time_labels)
            
            contact_ticks = np.linspace(0, n_bins-1, 6)
            contact_labels = [f'{int(contact_bins[int(i*(n_bins/6))])}' for i in range(6)]
            ax.set_yticks(contact_ticks)
            ax.set_yticklabels(contact_labels)
            
            ax.set_xlabel('Time (ns)', fontsize=12)
            ax.set_ylabel('Number of Contacts', fontsize=12)
            ax.set_title('Onco: Contact Frequency Matrix', fontsize=14, fontweight='bold')
            
            plt.colorbar(im, ax=ax, label='Normalized Frequency')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'contact_frequency_matrices.png'), dpi=300, bbox_inches='tight')
    print(f"Contact frequency matrices saved to {output_dir}/contact_frequency_matrices.png")
    plt.close()

def create_contact_heatmap_comparison(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Create heatmap showing contact patterns and comparison."""
    os.makedirs(output_dir, exist_ok=True)
    
    sopE_file = os.path.join(sopE_dir, 'chains_numcont.xvg')
    onco_file = os.path.join(onco_dir, 'chains_numcont.xvg')
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Collect data
    sopE_data = None
    onco_data = None
    
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            sopE_data = {'time': time / 1000.0, 'contacts': data[0]}
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            onco_data = {'time': time / 1000.0, 'contacts': data[0]}
    
    # Create heatmap data - time windows vs contact ranges
    if sopE_data:
        ax1 = fig.add_subplot(gs[0, 0])
        n_time_windows = 15
        n_contact_levels = 15
        
        time_windows = np.linspace(sopE_data['time'][0], sopE_data['time'][-1], n_time_windows + 1)
        contact_levels = np.linspace(np.min(sopE_data['contacts']), 
                                     np.max(sopE_data['contacts']), n_contact_levels + 1)
        
        heatmap_data = np.zeros((n_contact_levels, n_time_windows))
        
        for i, t in enumerate(sopE_data['time']):
            t_idx = min(np.digitize(t, time_windows) - 1, n_time_windows - 1)
            c_idx = min(np.digitize(sopE_data['contacts'][i], contact_levels) - 1, n_contact_levels - 1)
            heatmap_data[c_idx, t_idx] += 1
        
        im1 = ax1.imshow(heatmap_data, aspect='auto', origin='lower', cmap='Blues', interpolation='nearest')
        ax1.set_title('sopE: Contact Heatmap', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Time Window', fontsize=10)
        ax1.set_ylabel('Contact Level', fontsize=10)
        plt.colorbar(im1, ax=ax1, label='Frequency')
    
    if onco_data:
        ax2 = fig.add_subplot(gs[0, 1])
        n_time_windows = 15
        n_contact_levels = 15
        
        time_windows = np.linspace(onco_data['time'][0], onco_data['time'][-1], n_time_windows + 1)
        contact_levels = np.linspace(np.min(onco_data['contacts']), 
                                     np.max(onco_data['contacts']), n_contact_levels + 1)
        
        heatmap_data = np.zeros((n_contact_levels, n_time_windows))
        
        for i, t in enumerate(onco_data['time']):
            t_idx = min(np.digitize(t, time_windows) - 1, n_time_windows - 1)
            c_idx = min(np.digitize(onco_data['contacts'][i], contact_levels) - 1, n_contact_levels - 1)
            heatmap_data[c_idx, t_idx] += 1
        
        im2 = ax2.imshow(heatmap_data, aspect='auto', origin='lower', cmap='Reds', interpolation='nearest')
        ax2.set_title('Onco: Contact Heatmap', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Time Window', fontsize=10)
        ax2.set_ylabel('Contact Level', fontsize=10)
        plt.colorbar(im2, ax=ax2, label='Frequency')
    
    # Combined comparison heatmap
    if sopE_data and onco_data:
        ax3 = fig.add_subplot(gs[1, :])
        
        # Use common time and contact ranges
        max_time = max(sopE_data['time'][-1], onco_data['time'][-1])
        min_contacts = min(np.min(sopE_data['contacts']), np.min(onco_data['contacts']))
        max_contacts = max(np.max(sopE_data['contacts']), np.max(onco_data['contacts']))
        
        n_time_windows = 20
        n_contact_levels = 20
        
        time_windows = np.linspace(0, max_time, n_time_windows + 1)
        contact_levels = np.linspace(min_contacts, max_contacts, n_contact_levels + 1)
        
        # Normalize both datasets to same scale
        sopE_normalized = (sopE_data['contacts'] - min_contacts) / (max_contacts - min_contacts)
        onco_normalized = (onco_data['contacts'] - min_contacts) / (max_contacts - min_contacts)
        
        comparison_data = np.zeros((n_contact_levels, n_time_windows))
        
        # Combine data (positive for sopE, negative for Onco)
        for i, t in enumerate(sopE_data['time']):
            t_idx = min(int(t / max_time * n_time_windows), n_time_windows - 1)
            c_idx = min(int(sopE_normalized[i] * n_contact_levels), n_contact_levels - 1)
            comparison_data[c_idx, t_idx] += 1
        
        for i, t in enumerate(onco_data['time']):
            t_idx = min(int(t / max_time * n_time_windows), n_time_windows - 1)
            c_idx = min(int(onco_normalized[i] * n_contact_levels), n_contact_levels - 1)
            comparison_data[c_idx, t_idx] -= 1
        
        im3 = ax3.imshow(comparison_data, aspect='auto', origin='lower', 
                        cmap='RdBu_r', interpolation='nearest', vmin=-10, vmax=10)
        ax3.set_title('Contact Pattern Comparison (Blue=sopE dominant, Red=Onco dominant)', 
                     fontsize=12, fontweight='bold')
        ax3.set_xlabel('Time Window', fontsize=10)
        ax3.set_ylabel('Contact Level (Normalized)', fontsize=10)
        plt.colorbar(im3, ax=ax3, label='Difference (sopE - Onco)')
    
    plt.suptitle('Contact Heatmaps and Pattern Comparison', fontsize=16, fontweight='bold')
    plt.savefig(os.path.join(output_dir, 'contact_heatmaps.png'), dpi=300, bbox_inches='tight')
    print(f"Contact heatmaps saved to {output_dir}/contact_heatmaps.png")
    plt.close()

def identify_contact_regions(time, data, threshold_high=0.75, threshold_low=0.25):
    """
    Identify time regions with high and low contacts.
    
    Args:
        time: Time array
        data: Contact data array
        threshold_high: Percentile for high contacts (default 75th)
        threshold_low: Percentile for low contacts (default 25th)
    
    Returns:
        dict with high and low contact regions
    """
    if time is None or data is None or len(data) == 0:
        return None
    
    values = data[0]
    time_ns = time / 1000.0  # Convert to ns
    
    high_threshold = np.percentile(values, threshold_high * 100)
    low_threshold = np.percentile(values, threshold_low * 100)
    
    high_regions = []
    low_regions = []
    
    in_high = False
    in_low = False
    high_start = None
    low_start = None
    
    for i, (t, v) in enumerate(zip(time_ns, values)):
        if v >= high_threshold and not in_high:
            high_start = t
            in_high = True
        elif v < high_threshold and in_high:
            high_regions.append((high_start, t))
            in_high = False
        
        if v <= low_threshold and not in_low:
            low_start = t
            in_low = True
        elif v > low_threshold and in_low:
            low_regions.append((low_start, t))
            in_low = False
    
    # Close any open regions
    if in_high:
        high_regions.append((high_start, time_ns[-1]))
    if in_low:
        low_regions.append((low_start, time_ns[-1]))
    
    return {
        'high_threshold': high_threshold,
        'low_threshold': low_threshold,
        'high_regions': high_regions,
        'low_regions': low_regions,
        'high_total_time': sum([end - start for start, end in high_regions]),
        'low_total_time': sum([end - start for start, end in low_regions])
    }

def generate_contact_report(sopE_dir, onco_dir, output_dir='comparison_plots'):
    """Generate comprehensive text report comparing chain contacts."""
    os.makedirs(output_dir, exist_ok=True)
    
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("CHAIN-TO-CHAIN CONTACT ANALYSIS REPORT")
    report_lines.append("=" * 70)
    report_lines.append("")
    
    # Minimum distance analysis
    sopE_file = os.path.join(sopE_dir, 'chains_mindist.xvg')
    onco_file = os.path.join(onco_dir, 'chains_mindist.xvg')
    
    report_lines.append("MINIMUM DISTANCE BETWEEN CHAINS A-B:")
    report_lines.append("-" * 70)
    
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            stats = analyze_contact_statistics(time, data, 'sopE')
            regions = identify_contact_regions(time, data)
            
            report_lines.append(f"\nsopE:")
            report_lines.append(f"  Mean distance: {stats['mean']:.4f} nm")
            report_lines.append(f"  Std deviation: {stats['std']:.4f} nm")
            report_lines.append(f"  Range: {stats['min']:.4f} - {stats['max']:.4f} nm")
            report_lines.append(f"  Median: {stats['median']:.4f} nm")
            report_lines.append(f"  Coefficient of variation: {stats['cv']:.4f}")
            
            if regions:
                report_lines.append(f"  High distance regions (>75th percentile): {len(regions['high_regions'])} periods")
                report_lines.append(f"    Total time with high distance: {regions['high_total_time']:.2f} ns")
                report_lines.append(f"  Low distance regions (<25th percentile): {len(regions['low_regions'])} periods")
                report_lines.append(f"    Total time with low distance: {regions['low_total_time']:.2f} ns")
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            stats = analyze_contact_statistics(time, data, 'Onco')
            regions = identify_contact_regions(time, data)
            
            report_lines.append(f"\nOnco:")
            report_lines.append(f"  Mean distance: {stats['mean']:.4f} nm")
            report_lines.append(f"  Std deviation: {stats['std']:.4f} nm")
            report_lines.append(f"  Range: {stats['min']:.4f} - {stats['max']:.4f} nm")
            report_lines.append(f"  Median: {stats['median']:.4f} nm")
            report_lines.append(f"  Coefficient of variation: {stats['cv']:.4f}")
            
            if regions:
                report_lines.append(f"  High distance regions (>75th percentile): {len(regions['high_regions'])} periods")
                report_lines.append(f"    Total time with high distance: {regions['high_total_time']:.2f} ns")
                report_lines.append(f"  Low distance regions (<25th percentile): {len(regions['low_regions'])} periods")
                report_lines.append(f"    Total time with low distance: {regions['low_total_time']:.2f} ns")
    
    # Number of contacts analysis
    sopE_file = os.path.join(sopE_dir, 'chains_numcont.xvg')
    onco_file = os.path.join(onco_dir, 'chains_numcont.xvg')
    
    report_lines.append("\n" + "=" * 70)
    report_lines.append("NUMBER OF CONTACTS BETWEEN CHAINS A-B:")
    report_lines.append("-" * 70)
    
    if os.path.exists(sopE_file):
        time, data = parse_xvg_file(sopE_file)
        if time is not None:
            stats = analyze_contact_statistics(time, data, 'sopE')
            regions = identify_contact_regions(time, data)
            
            report_lines.append(f"\nsopE:")
            report_lines.append(f"  Mean contacts: {stats['mean']:.1f}")
            report_lines.append(f"  Std deviation: {stats['std']:.1f}")
            report_lines.append(f"  Range: {stats['min']:.0f} - {stats['max']:.0f} contacts")
            report_lines.append(f"  Median: {stats['median']:.1f}")
            report_lines.append(f"  Coefficient of variation: {stats['cv']:.4f}")
            
            if regions:
                report_lines.append(f"  High contact regions (>75th percentile): {len(regions['high_regions'])} periods")
                report_lines.append(f"    Total time with high contacts: {regions['high_total_time']:.2f} ns")
                report_lines.append(f"  Low contact regions (<25th percentile): {len(regions['low_regions'])} periods")
                report_lines.append(f"    Total time with low contacts: {regions['low_total_time']:.2f} ns")
    
    if os.path.exists(onco_file):
        time, data = parse_xvg_file(onco_file)
        if time is not None:
            stats = analyze_contact_statistics(time, data, 'Onco')
            regions = identify_contact_regions(time, data)
            
            report_lines.append(f"\nOnco:")
            report_lines.append(f"  Mean contacts: {stats['mean']:.1f}")
            report_lines.append(f"  Std deviation: {stats['std']:.1f}")
            report_lines.append(f"  Range: {stats['min']:.0f} - {stats['max']:.0f} contacts")
            report_lines.append(f"  Median: {stats['median']:.1f}")
            report_lines.append(f"  Coefficient of variation: {stats['cv']:.4f}")
            
            if regions:
                report_lines.append(f"  High contact regions (>75th percentile): {len(regions['high_regions'])} periods")
                report_lines.append(f"    Total time with high contacts: {regions['high_total_time']:.2f} ns")
                report_lines.append(f"  Low contact regions (<25th percentile): {len(regions['low_regions'])} periods")
                report_lines.append(f"    Total time with low contacts: {regions['low_total_time']:.2f} ns")
    
    # Comparison and insights
    report_lines.append("\n" + "=" * 70)
    report_lines.append("COMPARISON AND INSIGHTS:")
    report_lines.append("-" * 70)
    
    sopE_mindist_file = os.path.join(sopE_dir, 'chains_mindist.xvg')
    onco_mindist_file = os.path.join(onco_dir, 'chains_mindist.xvg')
    sopE_numcont_file = os.path.join(sopE_dir, 'chains_numcont.xvg')
    onco_numcont_file = os.path.join(onco_dir, 'chains_numcont.xvg')
    
    if (os.path.exists(sopE_mindist_file) and os.path.exists(onco_mindist_file) and
        os.path.exists(sopE_numcont_file) and os.path.exists(onco_numcont_file)):
        
        time_sopE_dist, data_sopE_dist = parse_xvg_file(sopE_mindist_file)
        time_onco_dist, data_onco_dist = parse_xvg_file(onco_mindist_file)
        time_sopE_cont, data_sopE_cont = parse_xvg_file(sopE_numcont_file)
        time_onco_cont, data_onco_cont = parse_xvg_file(onco_numcont_file)
        
        if (time_sopE_dist is not None and time_onco_dist is not None and
            time_sopE_cont is not None and time_onco_cont is not None):
            
            mean_dist_sopE = np.mean(data_sopE_dist[0])
            mean_dist_onco = np.mean(data_onco_dist[0])
            mean_cont_sopE = np.mean(data_sopE_cont[0])
            mean_cont_onco = np.mean(data_onco_cont[0])
            
            dist_diff = mean_dist_onco - mean_dist_sopE
            cont_diff = mean_cont_onco - mean_cont_sopE
            
            report_lines.append(f"\nDistance Comparison:")
            report_lines.append(f"  Onco chains are {abs(dist_diff):.4f} nm {'further apart' if dist_diff > 0 else 'closer together'} than sopE chains")
            
            report_lines.append(f"\nContact Comparison:")
            report_lines.append(f"  Onco has {abs(cont_diff):.1f} {'more' if cont_diff > 0 else 'fewer'} contacts than sopE on average")
            
            # Similarity analysis
            report_lines.append(f"\nSimilarities:")
            if abs(dist_diff) < 0.05:  # Within 0.05 nm
                report_lines.append("  ✓ Similar average inter-chain distances")
            if abs(cont_diff) < mean_cont_sopE * 0.1:  # Within 10%
                report_lines.append("  ✓ Similar number of contacts")
            
            # Differences
            report_lines.append(f"\nDifferences:")
            if abs(dist_diff) > 0.1:  # More than 0.1 nm difference
                report_lines.append(f"  ⚠ Significant difference in inter-chain distance ({dist_diff:+.4f} nm)")
            if abs(cont_diff) > mean_cont_sopE * 0.2:  # More than 20% difference
                report_lines.append(f"  ⚠ Significant difference in contact numbers ({cont_diff:+.1f} contacts)")
    
    report_lines.append("\n" + "=" * 70)
    
    report_text = "\n".join(report_lines)
    
    # Save to file
    report_file = os.path.join(output_dir, 'chain_contacts_report.txt')
    with open(report_file, 'w') as f:
        f.write(report_text)
    
    # Print to console
    print("\n" + report_text + "\n")
    print(f"Report saved to {report_file}")

def main():
    """Main function to analyze chain contacts."""
    print("=" * 70)
    print("CHAIN-TO-CHAIN CONTACT ANALYSIS")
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
    
    print(f"Analyzing chain contacts from:")
    print(f"  sopE: {sopE_dir}/")
    print(f"  Onco: {onco_dir}/")
    print(f"Output directory: {output_dir}/")
    print()
    
    # Analyze minimum distances
    print("1. Analyzing minimum distances between chains...")
    plot_minimum_distance_comparison(sopE_dir, onco_dir, output_dir)
    
    # Analyze number of contacts
    print("2. Analyzing number of contacts between chains...")
    plot_number_contacts_comparison(sopE_dir, onco_dir, output_dir)
    
    # Enhanced time series analysis
    print("3. Creating detailed time series plots...")
    plot_contact_timeseries_detailed(sopE_dir, onco_dir, output_dir)
    
    # Contact frequency matrices
    print("4. Creating contact frequency matrices...")
    create_contact_frequency_matrix(sopE_dir, onco_dir, output_dir)
    
    # Contact heatmaps
    print("5. Creating contact heatmaps...")
    create_contact_heatmap_comparison(sopE_dir, onco_dir, output_dir)
    
    # Generate report
    print("6. Generating comprehensive report...")
    generate_contact_report(sopE_dir, onco_dir, output_dir)
    
    print()
    print("=" * 70)
    print("Chain contact analysis complete!")
    print(f"Check '{output_dir}/' for all plots and reports.")
    print("=" * 70)

if __name__ == "__main__":
    main()

