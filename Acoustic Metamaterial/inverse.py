# =============================================================================
# RAG Framework - Inverse Design Component (Step 2)
# =============================================================================
# This module implements likelihood-based inverse design using Random Forest
# surrogate models (trained in Step 1) to generate acoustic metamaterial designs
# that satisfy prescribed bandgap requirements.
#
# Two-Step Methodology:
# Step 1 (rf_forward.ipynb): Train surrogate model for forward prediction
# Step 2 (this module): Use surrogate for likelihood-based inverse design
#
# Main Functions:
# - random_target_2d: Generate random design requirements for testing
# - evaluate_proba_forward_regression: Calculate likelihood using ensemble predictions
# - generate_forward_regression: Generate designs via likelihood-based MCMC sampling
# - calculate_proba_in_des_space_forward_regression: Map likelihood landscape
#
# Key Innovation:
# Leverages Random Forest ensemble structure - each tree votes on whether a design
# satisfies requirements, providing natural likelihood estimation for MCMC sampling.
# =============================================================================

from tqdm import tqdm
from functools import reduce
import numpy as np
from sklearn.tree import _tree
from utils_acoustic import check_feasibility_from_band_diagram
from itertools import product

EPSILON = 1e-8  # Small constant to avoid division by zero

# =============================================================================
# Design Requirements Specification
# =============================================================================

def random_target_2d(k_lb, k_ub, fre_lb, fre_ub, min_width, max_width, resolution = 1):
    
    """
    Generate random design requirements (prescribed bandgaps) for testing the inverse design framework.
    
    Creates synthetic specifications with prescribed stopbands and passbands to evaluate
    the RAG inverse design performance on diverse targets.
    
    Returns a dict with two keys, 'stopband' and 'passband', each containing
    a list of [k_lo, k_hi, f_lo, f_hi] ranges.

    Args:
        k_lb, k_ub: Integer bounds for k-point indices in Brillouin zone
        fre_lb, fre_ub: Float bounds for frequency values
        min_width, max_width: Min/max width of frequency ranges
        resolution: Decimal places to round frequency values
    
    Returns:
        dict: {'stopband': [[k_lo, k_hi, f_lo, f_hi], ...], 
               'passband': [[k_lo, k_hi, f_lo, f_hi], ...]}
    
    Notes:
        - Generates 2 or 3 total ranges (design requirements)
        - Frequency ranges do not overlap
        - Randomly assigns 1-2 ranges to stopband, rest to passband
    """

    # Randomly choose to create 2 or 3 frequency ranges
    n_total = np.random.choice([2, 3])

    segments = []
    while len(segments) < n_total:
        # Pick integer k-point range
        ks = np.random.choice(np.arange(k_lb, k_ub + 1),
                              size=2, replace=False)
        k_lo, k_hi = np.sort(ks)

        # Pick non-overlapping frequency range with specified width
        while True:
            fs = np.random.uniform(fre_lb, fre_ub, size=2)
            f_lo, f_hi = np.sort(fs)
            width = f_hi - f_lo
            if not (min_width < width < max_width):
                continue
            overlap = False
            for _, _, existing_lo, existing_hi in segments:
                if not (f_hi <= existing_lo or f_lo >= existing_hi):
                    overlap = True
                    break
            if not overlap:
                break

        # Round to specified decimal places
        f_lo = round(f_lo, resolution)
        f_hi = round(f_hi, resolution)

        segments.append([int(k_lo), int(k_hi), float(f_lo), float(f_hi)])

    # Randomly assign 1-2 segments as stopband, rest as passband
    max_stop = min(2, n_total)
    n_stop = np.random.choice(np.arange(1, max_stop + 1))
    indices = np.arange(n_total)
    stop_idx = np.random.choice(indices, size=n_stop, replace=False)
    
    stopband = [segments[i] for i in stop_idx]
    passband = [segments[i] for i in indices if i not in stop_idx]

    return {"stopband": stopband, "passband": passband}

# =============================================================================
# Design Space Sampling
# =============================================================================

def uniform_designs(des_var_bounds, cat_var_indices, n_designs = 20):
    """
    Generate uniformly distributed random designs within specified bounds.
    
    Args:
        des_var_bounds: (n_vars, 2) array of [lower, upper] bounds for each variable
        cat_var_indices: List of indices for categorical variables
        n_designs: Number of designs to generate
    
    Returns:
        Array of shape (n_designs, n_vars) containing design variable values
    """
    n_des_vars = des_var_bounds.shape[0]
    con_var_indices = [i for i in range(n_des_vars) if i not in cat_var_indices]
    designs = np.zeros((n_designs, n_des_vars))
    for i in cat_var_indices:
        designs[:, i] = np.random.choice(np.arange(des_var_bounds[i, 0], des_var_bounds[i, 1]+1), size=n_designs)
    designs[:, con_var_indices] = np.random.uniform(des_var_bounds[con_var_indices, 0], des_var_bounds[con_var_indices, 1],
                                                    size=(n_designs, len(con_var_indices)))
    return np.squeeze(designs)

def uniform_designs_defined(des_var_bounds, cat_var_indices, n_designs = 50, max_attempts = 5000):
    """
    Generate uniformly distributed designs that satisfy both bounding box constraints 
    and nonlinear/dependent constraints (e.g., geometric feasibility).
    
    Args:
        des_var_bounds: (n_vars, 2) array of [lower, upper] bounds for each variable
        cat_var_indices: List of indices for categorical variables
        n_designs: Number of valid designs to generate
        max_attempts: Maximum sampling attempts before raising error
    
    Returns:
        Array of shape (n_designs, n_vars) containing feasible design variable values
        
    Raises:
        RuntimeError: If unable to find enough valid designs within max_attempts
    """
    n_des_vars = des_var_bounds.shape[0]
    con_var_indices = [i for i in range(n_des_vars) if i not in cat_var_indices]
    
    accepted = []
    attempts = 0

    while len(accepted) < n_designs and attempts < max_attempts:
        design = np.zeros(n_des_vars)

        # Step 1: Sample categorical variables
        for i in cat_var_indices:
            design[i] = np.random.choice(np.arange(des_var_bounds[i, 0], des_var_bounds[i, 1] + 1))

        # Step 2: Sample continuous variables within loose bounding box
        for i in con_var_indices:
            design[i] = np.random.uniform(des_var_bounds[i, 0], des_var_bounds[i, 1])

        # Step 3: Check if the design satisfies nonlinear/dependent constraints
        if is_in_defined_bounds(design):
            accepted.append(design)

        attempts += 1

    if len(accepted) < n_designs:
        raise RuntimeError(f"Only {len(accepted)} valid designs found after {max_attempts} attempts.")

    return np.array(accepted)

# =============================================================================
# Likelihood Evaluation (Using Forward Surrogate Model)
# =============================================================================

def evaluate_proba_forward_regression(passband, stopband, design, num_mode, num_k, reg):
    """
    **INVERSE DESIGN - Likelihood Evaluation**
    
    Evaluate the likelihood that a candidate design satisfies prescribed bandgap 
    requirements using the surrogate model trained in Step 1 (forward prediction).
    
    Ensemble-Based Uncertainty Quantification:
    - Each tree in the Random Forest predicts a complete band diagram
    - Check if predicted dispersion satisfies stopband/passband requirements
    - Likelihood = fraction of trees predicting satisfactory performance
    - This natural uncertainty quantification guides MCMC sampling
    
    Args:
        passband: List of [k_lo, k_hi, f_lo, f_hi] design requirements (prescribed passbands)
        stopband: List of [k_lo, k_hi, f_lo, f_hi] design requirements (prescribed stopbands)
        design: Array of design variables to evaluate (e.g., [rstr, rcenter, rcorner])
        num_mode: Number of dispersion modes to consider
        num_k: Number of k-points in the Brillouin zone
        reg: Pre-trained Random Forest surrogate model (from Step 1)
    
    Returns:
        float: Likelihood in [0, 1] that the design satisfies requirements
    """
    
    # Convert target specifications to format needed by bandgap evaluator
    bg_types, target_freq_range, index_stopband = convert_target_format(stopband, passband, num_k)

    # Create grid of k-points and modes for evaluation
    k_cart =  np.linspace(0, 3, num = num_k)
    mode_cart = np.arange(1, num_mode + 1)

    # Prepare input array: [design_vars, k_point, mode] for all k-mode combinations
    combinations = np.array(list(product(k_cart, mode_cart)))  # shape: (num_k*num_mode, 2)
    design_repeated = np.tile(design, (combinations.shape[0], 1))  # Repeat design for each k-mode pair
    x_array = np.hstack((design_repeated, combinations))

    # Evaluate each tree in the Random Forest ensemble
    match_list = []

    for tree in reg.estimators_:
        # Predict frequency values for all k-mode combinations
        response = tree.predict(x_array)
        freq_resize = response.reshape(num_k, num_mode)  # Reshape to band diagram format
        
        # Check if this tree's prediction satisfies the bandgap requirements
        match = check_feasibility_from_band_diagram(freq_resize, num_mode, num_k, bg_types, target_freq_range, index_stopband, 1, [0, 60])
        match_list.append(match)
    
    # Calculate probability as fraction of trees that predict satisfactory designs
    match_list = np.array(match_list)
    proba = np.sum(match_list == 1.0) / len(match_list)

    return proba

def convert_target_format(stopband, passband, num_k):
    """
    Convert target bandgap specifications from continuous k/frequency values 
    to discrete indices suitable for the bandgap evaluator.
    
    Args:
        stopband: List of [k_start, k_end, f_start, f_end] for stopbands
        passband: List of [k_start, k_end, f_start, f_end] for passbands
        num_k: Number of k-points in discretized Brillouin zone
    
    Returns:
        bg_types: List of [k_start_idx, k_end_idx] pairs
        target_freq_range: List of [f_start, f_end] pairs
        index_stopband: List of indices indicating which ranges are stopbands
    """
    k_vals = np.linspace(0, 3, num=num_k)

    bg_types = []
    target_freq_range = []
    index_stopband = []

    all_bands = stopband + passband
    total = len(all_bands)

    for i, band in enumerate(all_bands):
        k_start_val, k_end_val, f_start, f_end = band

        k_start_idx = np.argmin(np.abs(k_vals - k_start_val))
        k_end_idx = np.argmin(np.abs(k_vals - k_end_val))

        k_idx_range = sorted([k_start_idx, k_end_idx])

        bg_types.append(k_idx_range)
        target_freq_range.append([f_start, f_end])

        if i < len(stopband):  
            index_stopband.append(i)

    return bg_types, target_freq_range, index_stopband

def is_in_bounds(design, des_var_bounds):
    """
    Check if a design satisfies simple bounding box constraints.
    
    Args:
        design: Array of design variable values
        des_var_bounds: (n_vars, 2) array of [lower, upper] bounds
    
    Returns:
        bool: True if design is within all bounds
    """
    flag = np.logical_and(design >= des_var_bounds[:, 0], design <= des_var_bounds[:, 1])
    return np.all(flag)

def is_in_defined_bounds(design):
    """
    Check if a design satisfies geometric feasibility constraints specific to 
    acoustic metamaterial structures.
    
    These constraints ensure that:
    - Radii are physically realizable
    - Components don't overlap (center/corner masses don't interfere with struts)
    
    Args:
        design: Array containing [rstrut, rcenter, rcorner, ...]
    
    Returns:
        bool: True if design satisfies all geometric constraints
    """
    rstrut, rcenter, rcorner = design[:3]  
    
    if not (4 <= rstrut <= 6.41):
        return False
    if not (np.sqrt(2) * rstrut <= rcenter <= 20):
        return False
    if not ((np.sqrt(2) + 1) * rstrut <= rcorner <= 20):
        return False

    return True

# =============================================================================
# MCMC Sampling for Inverse Design
# =============================================================================

def mcmc_updater(curr_state, curr_likeli,  likelihood, cat_var_indices, des_var_bounds, defined = 0):
    """ 
    **INVERSE DESIGN - MCMC Sampling Step**
    
    Perform one Metropolis-Hastings MCMC step to explore the design space.
    
    The likelihood-based sampling addresses key challenges in inverse design:
    1. **One-to-many mapping**: Multiple designs can satisfy the same requirements
    2. **Efficient exploration**: MCMC focuses on high-likelihood regions
    3. **Uncertainty-aware**: Uses surrogate model's ensemble predictions
    
    Process:
    - Propose new design by perturbing current state
    - Evaluate likelihood using surrogate model (Step 1)
    - Accept/reject based on Metropolis-Hastings criterion
    - Converges to sampling from likelihood distribution
    
    Reference: 
        https://exowanderer.medium.com/metropolis-hastings-mcmc-from-scratch-in-python-c21e53c485b7

    Args:
        curr_state: Current design variable values
        curr_likeli: Likelihood of current state (from surrogate evaluation)
        likelihood: Function to evaluate design likelihood (uses Step 1 surrogate)
        cat_var_indices: Indices of categorical variables
        des_var_bounds: (n_vars, 2) array of variable bounds
        defined: If 1, use geometric constraints; if 0, use only bounding box

    Returns:
        tuple: (new_state, new_likelihood, accepted_flag)
            - new_state: Accepted design (proposal or current)
            - new_likelihood: Likelihood of accepted design
            - accepted_flag: 1 if proposal accepted, 0 otherwise
    """
    # Determine adaptive step size for continuous variables
    # Reference: Automatic Step Size Selection in Random Walk Metropolis Algorithms, Todd L. Graves, 2011.
    n_des_vars = des_var_bounds.shape[0]
    con_var_indices = [i for i in range(n_des_vars) if i not in cat_var_indices]
    proposal_state = curr_state.copy()
    stepsize = 1.5 * len(con_var_indices)**(-0.5) * (des_var_bounds[con_var_indices,1] - des_var_bounds[con_var_indices,0])
    
    # Generate proposal state using Gaussian perturbation for continuous variables
    proposal_state[con_var_indices] = np.random.normal(curr_state[con_var_indices], stepsize)
    
    # For categorical variables, randomly select a new value
    if len(cat_var_indices) > 0:
        rand_cat_idx = np.random.choice(cat_var_indices)
        proposal_state[rand_cat_idx] = np.random.choice(np.arange(des_var_bounds[rand_cat_idx, 0], des_var_bounds[rand_cat_idx, 1]+1))

    # Evaluate likelihood of proposal and compute acceptance criterion
    prop_likeli = likelihood(proposal_state)
    accept_crit = prop_likeli / (curr_likeli + EPSILON)  # Metropolis-Hastings ratio

    # Generate random threshold for acceptance decision
    accept_threshold = np.random.uniform(0, 1)

    # Accept proposal if criterion exceeds threshold AND design satisfies constraints
    if defined:
        if accept_crit > accept_threshold and is_in_defined_bounds(proposal_state):
            return proposal_state, prop_likeli, 1
        else:
            return curr_state, curr_likeli, 0
    else:
        if accept_crit > accept_threshold and is_in_bounds(proposal_state, des_var_bounds):
            return proposal_state, prop_likeli, 1
        else:
            return curr_state, curr_likeli, 0


def generate_forward_regression(n_designs, passband, stopband, num_mode, num_k, des_var_bounds, reg, cat_var_indices, defined = 0,
                                initial_design = None, burnin = 0.2, max_iters = 2000):
    """
    **INVERSE DESIGN - Main Generation Function**
    
    Generate diverse designs that satisfy prescribed bandgap requirements using
    likelihood-based MCMC sampling with the surrogate model from Step 1.
    
    Two-Phase Process:
    1. **Initialization**: Find high-likelihood starting point for MCMC
    2. **MCMC Sampling**: Generate diverse designs through Metropolis-Hastings
    
    Handles One-to-Many Inverse Mapping:
    - MCMC naturally explores multiple modes in likelihood landscape
    - Generates diverse designs all satisfying the same requirements
    - Burn-in period ensures convergence to target distribution
    
    Args:
        n_designs: Number of designs to generate
        passband: List of [k_lo, k_hi, f_lo, f_hi] design requirements (prescribed passbands)
        stopband: List of [k_lo, k_hi, f_lo, f_hi] design requirements (prescribed stopbands)
        num_mode: Number of dispersion modes
        num_k: Number of k-points in Brillouin zone
        des_var_bounds: (n_vars, 2) array of variable bounds
        reg: Pre-trained Random Forest surrogate model (from Step 1)
        cat_var_indices: Indices of categorical variables
        defined: If 1, enforce geometric constraints; if 0, use only bounds
        initial_design: Starting point for MCMC (if None, automatically determined)
        burnin: Fraction of samples to discard as burn-in (default 0.2)
        max_iters: Maximum iterations before forcing acceptance
    
    Returns:
        designs: (n_designs, n_vars) array of generated design variable values
        probabilities: (n_designs,) array of corresponding likelihood values
    """
    
    terminate = True
    n_des_vars = des_var_bounds.shape[0]

    # =========================================================================
    # Initialize MCMC: Find high-likelihood starting point if not provided
    # =========================================================================
    if initial_design is None:    
        print('Deciding the initial design for MCMC ...')
        
        # Generate candidate initial designs using uniform sampling
        if defined:
            # Generate designs satisfying geometric constraints
            designs = uniform_designs_defined(des_var_bounds, cat_var_indices, n_designs= 25 * n_des_vars)
        else:
            # Generate designs within bounding box only
            designs = uniform_designs(des_var_bounds, cat_var_indices, n_designs= 15 * n_des_vars)
        
        # Select design with highest likelihood as MCMC starting point
        max_proba = 0
        for design in tqdm(designs):
            proba = evaluate_proba_forward_regression(passband, stopband, design, num_mode, num_k, reg)
            if proba >= max_proba:
                initial_design = design
                max_proba = proba
    
    # =========================================================================
    # MCMC Sampling Phase
    # =========================================================================
    print('Generating designs using MCMC ...')
    
    # Calculate burn-in period (initial samples to discard)
    n_burnin = int(burnin * n_designs)
    
    # Initialize MCMC chain at the selected starting point
    curr_state = initial_design
    curr_likeli = evaluate_proba_forward_regression(passband, stopband, curr_state, num_mode, num_k, reg)
    
    if curr_likeli > 0:
        terminate = False  # Normal operation: accept only good proposals

    # Run Metropolis-Hastings sampling
    designs = []
    probabilities = []
    count = 0
    accepted_count = 0
    accept_anyway = False

    with tqdm(total=n_designs) as pbar:
        while accepted_count < n_designs:
            # Generate proposal and evaluate using Metropolis-Hastings
            curr_state, curr_likeli, flag = mcmc_updater(
                curr_state=curr_state,
                curr_likeli=curr_likeli,
                likelihood=lambda x: evaluate_proba_forward_regression(passband, stopband, x, num_mode, num_k, reg),
                cat_var_indices=cat_var_indices,
                des_var_bounds=des_var_bounds,
                defined=defined
            )
            count += 1
    
            # Fallback: Force acceptance if no good designs found after max_iters
            if terminate:
                if count >= max_iters and accepted_count == 0:
                    accept_anyway = True  
                    print(f'Warning: No designs accepted after {max_iters} iterations. Accepting anyway.')  

                if count > n_burnin:
                    if flag or accept_anyway:
                        designs.append(curr_state)
                        probabilities.append(curr_likeli)
                        accepted_count += 1
                        pbar.update(1)
            else:
                # Normal operation: collect accepted samples after burn-in period
                if count > n_burnin and flag:
                    designs.append(curr_state)
                    probabilities.append(curr_likeli)
                    accepted_count += 1
                    pbar.update(1)

    return np.array(designs), np.array(probabilities)

# =============================================================================
# Design Space Visualization
# =============================================================================

def calculate_proba_in_des_space_forward_regression(des_var_bounds, passband, stopband, num_mode, num_k, reg, num_x = 20, defined = 0):
    """
    Calculate likelihood distribution across the entire 3D design space.
    
    Creates a uniform grid spanning the design variable bounds and evaluates
    the likelihood at each grid point. This is used for visualization and to
    identify high-probability regions.
    
    Args:
        des_var_bounds: (3, 2) array of [lower, upper] bounds for 3 design variables
        passband: List of [k_lo, k_hi, f_lo, f_hi] for desired pass regions
        stopband: List of [k_lo, k_hi, f_lo, f_hi] for desired stop regions
        num_mode: Number of dispersion modes
        num_k: Number of k-points in Brillouin zone
        reg: Trained Random Forest model
        num_x: Grid resolution (number of points per dimension)
        defined: If 1, enforce geometric constraints; if 0, use only bounds
    
    Returns:
        x_flat: Flattened x-coordinates of grid points
        y_flat: Flattened y-coordinates of grid points
        z_flat: Flattened z-coordinates of grid points
        prob_val: Likelihood values at each grid point
    """

    # Create uniform grid spanning the design space
    x = np.linspace(des_var_bounds[0][0], des_var_bounds[0][1], num_x)
    y = np.linspace(des_var_bounds[1][0], des_var_bounds[1][1], num_x)
    z = np.linspace(des_var_bounds[2][0], des_var_bounds[2][1], num_x)
    X, Y, Z = np.meshgrid(x, y, z)
    
    # Flatten grid for evaluation
    x_flat = X.flatten()
    y_flat = Y.flatten()
    z_flat = Z.flatten()

    points = np.vstack([x_flat, y_flat, z_flat]).T
    prob_val = np.zeros(len(x_flat))
    
    # Evaluate likelihood at each grid point
    for i, pt in enumerate(points):
        if defined:
            if is_in_defined_bounds(pt):
                prob_val[i] = evaluate_proba_forward_regression(passband, stopband, pt, num_mode, num_k, reg)
            else:
                prob_val[i] = 0
        else:
            prob_val[i] = evaluate_proba_forward_regression(passband, stopband, pt, num_mode, num_k, reg)

    return x_flat, y_flat, z_flat, prob_val