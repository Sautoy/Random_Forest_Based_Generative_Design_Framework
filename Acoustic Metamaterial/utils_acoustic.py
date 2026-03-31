# =============================================================================
# Utility Functions for Acoustic Metamaterial Inverse Design
# =============================================================================
# This module contains utility functions for:
# - File and directory management
# - Data sampling and splitting for grouped training data
# - Bandgap evaluation from dispersion band diagrams
#
# Key concepts for bandgap evaluation:
# - Stopband: Frequency range where wave propagation is blocked (bandgap)
# - Passband: Frequency range where wave propagation is allowed
# - Band diagram: Plot of frequency vs k-vector showing dispersion relations
# =============================================================================

import os
import shutil
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 18})

# =============================================================================
# File and Directory Management
# =============================================================================

def create_dir(path):
    """Create directory if it doesn't exist."""
    if not os.path.isdir(path):
        os.mkdir(path)
            
def safe_remove(pathname):
    """Safely remove file or directory."""
    if os.path.isdir(pathname):
        shutil.rmtree(pathname)
    elif os.path.isfile(pathname):
        os.remove(pathname)

def show_wall_time(func):
    """Decorator to display execution time of a function."""
    def wrapper(*args, **kwargs):
        begin = time.time()
        func(*args, **kwargs)
        end = time.time()
        print("Wall-clock time for {}: {:.1f}s".format(func.__name__, end-begin))
    return wrapper

# =============================================================================
# Data Sampling and Splitting
# =============================================================================

def sample_grouped_train_data(train_input, train_output, train_fraction, group_size, random_state=42):
    """
    Sample a fraction of training data while preserving group structure.
    
    Useful when each design has multiple data points (e.g., k-points) that should
    stay together during sampling.
    
    Args:
        train_input: Training input data
        train_output: Training output data
        train_fraction: Fraction of groups to sample (0 to 1)
        group_size: Number of rows per group
        random_state: Random seed for reproducibility
    
    Returns:
        train_input_sampled, train_output_sampled: Sampled arrays
    """
    n_total_groups = len(train_input) // group_size
    n_sample_groups = int(train_fraction * n_total_groups)

    np.random.seed(random_state)
    selected_group_indices = np.random.choice(n_total_groups, size=n_sample_groups, replace=False)

    selected_row_indices = []
    for group_idx in selected_group_indices:
        start_idx = group_idx * group_size
        selected_row_indices.extend(range(start_idx, start_idx + group_size))

    train_input_sampled = train_input[selected_row_indices]
    train_output_sampled = train_output[selected_row_indices]

    return train_input_sampled, train_output_sampled

def grouped_train_test_split(
    input_data,
    output_data, 
    train_fraction,
    group_size,
    random_state=42
):
    """
    Split data into train and test sets while preserving group structure.
    
    Ensures that all data points from the same design stay together in either
    training or testing set, avoiding data leakage.
    
    Args:
        input_data: Input features array
        output_data: Output labels/values array
        train_fraction: Fraction of groups for training (0 to 1)
        group_size: Number of rows per group
        random_state: Random seed for reproducibility
    
    Returns:
        X_train, y_train, X_test, y_test, train_rows, test_rows
    """
    n_rows = len(input_data)
    n_full_groups = n_rows // group_size

    group_indices = np.arange(n_full_groups)

    rng = np.random.RandomState(random_state)
    rng.shuffle(group_indices)

    n_train_groups = int(round(train_fraction * n_full_groups))
    train_groups = np.sort(group_indices[:n_train_groups])
    test_groups  = np.sort(group_indices[n_train_groups:])

    def groups_to_rows(groups):
        rows = []
        for g in groups:
            start = g * group_size
            rows.extend(range(start, start + group_size))
        return rows

    train_rows = groups_to_rows(train_groups)
    test_rows  = groups_to_rows(test_groups)

    X_train = input_data[train_rows]
    y_train = output_data[train_rows]
    X_test  = input_data[test_rows]
    y_test  = output_data[test_rows]

    return X_train, y_train, X_test, y_test, train_rows, test_rows


# =============================================================================
# Stopband Identification
# =============================================================================

def targeted_bandgap_calculator(selected_freq, target_freq, threshold, freq_range_of_interests):
    """
    Find the stopband (if any) that contains a specific target frequency.
    
    Used in optimization scenarios where we want to maximize bandgap width
    around a particular frequency.
    
    Args:
        selected_freq: Frequency values from band diagram
        target_freq: The desired frequency to find in a stopband
        threshold: Minimum gap width to be considered a stopband
        freq_range_of_interests: [min, max] frequency range to consider
    
    Returns:
        [gap_start, gap_end] if target_freq is within a stopband, None otherwise
    """

    stopbands, _ = bands_calculator(selected_freq, threshold, freq_range_of_interests)

    target_gap = None
    if len(stopbands) == 0:
        return None
    else:
        for gap in stopbands:
            if gap[0] <= target_freq <= gap[1]:
                target_gap = gap
                break    
    return target_gap

def bands_calculator(selected_freq, threshold, freq_range_of_interests):
    """
    Calculate all stopbands and passbands from a dispersion band diagram.
    
    This function analyzes the frequency bands to identify gaps (stopbands) where
    no modes exist, and regions (passbands) where modes are present.
    
    Args:
        selected_freq: (num_k, num_mode) array of frequency values from band diagram
        threshold: Minimum gap width (in frequency units) to be considered a stopband
        freq_range_of_interests: [min_freq, max_freq] bounds for analysis
    
    Returns:
        stopbands: Array of [start_freq, end_freq] for each stopband
        passbands: Array of [start_freq, end_freq] for each passband
    """

    # Step 1: Extract frequency range for each dispersion mode
    # Each mode spans from its minimum to maximum frequency across all k-points
    passranges = []
    for band in range(selected_freq.shape[1]):
        min_freq = np.min(selected_freq[:, band])
        max_freq = np.max(selected_freq[:, band])
        passranges.append([min_freq, max_freq])
    
    # Sort by starting frequency for easier gap identification
    passranges = sorted(passranges, key=lambda x: x[0])

    # Step 2: Identify stopbands (gaps between modes)
    stopbands = []

    # Check for stopband before the first mode
    first_start, first_end = passranges[0]
    if first_start - freq_range_of_interests[0] > threshold:
        stopbands.append([freq_range_of_interests[0], first_start])

    # Check for stopbands between consecutive modes
    for i in range(1, len(passranges)):
        prev_end = passranges[i-1][1]    # End of previous mode
        curr_start = passranges[i][0]     # Start of current mode
        
        # If gap exceeds threshold, it's a stopband
        if curr_start - prev_end > threshold:
            if curr_start < freq_range_of_interests[1]:
                stopbands.append([prev_end, curr_start])
            elif prev_end < freq_range_of_interests[1]:
                stopbands.append([prev_end, freq_range_of_interests[1]])
                break
            else:
                break
    
    # Check for stopband after the last mode
    last_start, last_end = passranges[-1]
    if freq_range_of_interests[1] - last_end > threshold:
        stopbands.append([last_end, freq_range_of_interests[1]])
    
    # Step 3: Merge overlapping passband regions
    # (modes may overlap in frequency, creating continuous passbands)
    passranges = np.array(passranges)
    passranges_list = passranges.tolist()
    passranges_list.sort(key=lambda x: x[0])

    passbands = []
    for start, end in passranges_list:
        if not passbands:
            passbands.append([start, end])
        else:
            prev_start, prev_end = passbands[-1]
            if start <= prev_end:
                passbands[-1][1] = max(prev_end, end)
            else:
                passbands.append([start, end])

    return np.array(stopbands), np.array(passbands)

def band_processing(freq_resize, num_mode, num_k, bg_type, target_freq, threshold, freq_range_of_interests):
    """
    Extract relevant portion of band diagram and analyze stopbands/passbands.
    
    This function selects a subset of the band diagram based on k-vector range,
    then either:
    - Finds the stopband containing a target frequency (for optimization)
    - Calculates all stopbands and passbands (for feasibility checking)
    
    Args:
        freq_resize: (num_k, num_mode) band diagram frequency data
        num_mode: Number of dispersion modes
        num_k: Number of k-points
        bg_type: K-vector range specification:
                 -1: x-direction, -2: y-direction, -3: omni-directional
                 [k_start, k_end]: Custom k-range
        target_freq: Specific frequency to find (-1 to calculate all bands)
        threshold: Minimum stopband width
        freq_range_of_interests: [min, max] frequency bounds
    
    Returns:
        If target_freq != -1: [gap_start, gap_end] or None
        If target_freq == -1: (stopbands_array, passbands_array)
    """
    
    # Select portion of band diagram based on k-vector direction
    if bg_type == -1:  # x-direction (first third of k-path)
        split_point = int(np.ceil((num_k-1)/3))
        selected_freq = freq_resize[:split_point,:]
    elif bg_type == -2:  # y-direction (middle third of k-path)
        split_point = int(np.ceil((num_k-1)/3))
        selected_freq = freq_resize[split_point+1 : num_k-split_point, :]
    elif bg_type == -3:  # Omni-directional (entire k-path)
        selected_freq = freq_resize
    else:  # Custom k-range [k_start, k_end]
        k_start, k_end = bg_type
        selected_freq = freq_resize[k_start:k_end, :]
    
    if target_freq == -1:
        return bands_calculator(selected_freq, threshold, freq_range_of_interests)
    else:
        return targeted_bandgap_calculator(selected_freq, target_freq, threshold, freq_range_of_interests)

# =============================================================================
# Feasibility and Objective Function Evaluation
# =============================================================================

def check_feasibility_from_band_diagram(freq_resize, num_mode, num_k, bg_types, target_freq_ranges, index_stopband, threshold, freq_range_of_interests):
    """
    Check if a band diagram satisfies target stopband and passband requirements.
    
    This is the main feasibility evaluation function used in the inverse design.
    It calculates the overlap ratio between target frequency ranges and actual
    stopbands/passbands. A ratio of 1.0 means full satisfaction of requirements.
    
    Args:
        freq_resize: (num_k, num_mode) band diagram frequency data
        num_mode: Number of dispersion modes
        num_k: Number of k-points
        bg_types: List of k-vector ranges, one per target range
        target_freq_ranges: List of [f_lo, f_hi] target frequency ranges
        index_stopband: Indices indicating which targets are stopbands (rest are passbands)
        threshold: Minimum stopband width
        freq_range_of_interests: [min, max] overall frequency bounds
    
    Returns:
        float: Overlap ratio in [0, 1]. 1.0 = perfect match, 0.0 = no match
    """
    
    # Track total target width and achieved overlap
    total_target_width = 0.0
    total_overlap = 0.0

    # Evaluate each target frequency range
    for idx, (bg_type, target_freq_range) in enumerate(zip(bg_types, target_freq_ranges)):
        f_lo, f_hi = target_freq_range
        width = f_hi - f_lo
        total_target_width += width

        # Get stopbands and passbands for this k-vector range
        stopbands, passbands = band_processing(freq_resize, num_mode, num_k, bg_type, -1, threshold, freq_range_of_interests)

        # Find best overlap with appropriate band type (stop or pass)
        best_overlap = 0.0

        # Check if this target is a stopband or passband requirement
        if idx in index_stopband:
            # Target is stopband: check overlap with actual stopbands
            for b_lo, b_hi in stopbands:
                inter = max(0.0, min(f_hi, b_hi) - max(f_lo, b_lo))  # Intersection length
                best_overlap = max(best_overlap, inter)
        else:
            # Target is passband: check overlap with actual passbands
            for b_lo, b_hi in passbands:
                inter = max(0.0, min(f_hi, b_hi) - max(f_lo, b_lo))  # Intersection length
                best_overlap = max(best_overlap, inter)

        total_overlap += best_overlap

    # Return fraction of target ranges that are satisfied
    return total_overlap / total_target_width if total_target_width > 0 else 0.0
