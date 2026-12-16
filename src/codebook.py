# Original DFT codebook and channel-power calculations, shared by both workflows.
# A codeword is a row of phase angles, not a class probability or a channel vector.
# Functions here accept ORIGINAL codebook indices. Remapped classifier labels must
# be translated before selecting a row; V2 handles that in experiment_utils.py.
import numpy as np


# Create A configurations, each with N RIS-element phase angles in radians.
# The codebook is deterministic: there is no random seed or learned parameter.
def generate_dft_codebook(N, A):
    """Generate a DFT-based RIS codebook.

    Each codeword is a length-N vector of phase shifts (in radians)
    to apply to the RIS elements.

    Parameters
    ----------
    N : int
        Number of RIS elements.
    A : int
        Number of codebook states (DFT size).

    Returns
    -------
    codebook : np.ndarray, shape (A, N)
        Phase shifts in radians for each codeword.
    """
    # Broadcast a column of codeword indices against a row of element indices.
    # Successive element angles follow a regular progression within each codeword.
    k = np.arange(A, dtype=np.float64)[:, None]  # (A, 1)
    n = np.arange(N, dtype=np.float64)[None, :]   # (1, N)
    # Keep the starter's max(A,N) convention. This defines the labels and must not
    # be changed casually when comparing an existing model or saved result.
    codebook = 2 * np.pi * k * n / max(A, N)
    return codebook


# Rotate each complex channel coefficient by the selected element phase, then
# sum the resulting complex contributions. They can reinforce or cancel.
def apply_phase_shifts(z, phase_vector):
    """Apply phase shifts to cascaded channel and compute output.

    Parameters
    ----------
    z : np.ndarray, complex128, shape (N,)
        Per-element cascaded channel coefficient.
    phase_vector : np.ndarray, shape (N,)
        Phase shifts in radians.

    Returns
    -------
    y : complex
        Combined output = sum_n z_n * exp(j * phase_vector_n).
    """
    return np.sum(z * np.exp(1j * phase_vector))


# Return the squared magnitude of the summed complex signal, not a dB value.
# This is the starter's simplified cascaded-link power convention.
def received_power(z, phase_vector):
    """Compute received power after applying RIS phase shifts.

    P = |sum_n z_n * exp(j * phase_vector_n)|^2

    Parameters
    ----------
    z : np.ndarray, complex128, shape (N,)
    phase_vector : np.ndarray, shape (N,)

    Returns
    -------
    power : float
    """
    y = apply_phase_shifts(z, phase_vector)
    return np.abs(y) ** 2


# Exhaustively try every codeword on one raw channel. This is used to generate
# labels, not how the MLP chooses a configuration at prediction time.
def best_codebook_index(z, codebook):
    """Find the codebook index that maximizes received power.

    k* = argmax_k |sum_n z_n * exp(j * codebook[k, n])|^2

    Parameters
    ----------
    z : np.ndarray, complex128, shape (N,)
    codebook : np.ndarray, shape (A, N)

    Returns
    -------
    k_star : int
        Best codebook index.
    power : float
        Received power at best index.
    all_powers : np.ndarray, shape (A,)
    """
    A = codebook.shape[0]
    all_powers = np.zeros(A)
    # Compare powers on the same channel so only the phase configuration changes.
    # np.argmax below selects the first index if multiple codewords tie.
    for k in range(A):
        all_powers[k] = received_power(z, codebook[k])
    k_star = int(np.argmax(all_powers))
    return k_star, all_powers[k_star], all_powers


# For this simplified model, cancel each channel coefficient's phase so its
# contribution aligns with the others. This need not belong to the DFT codebook.
def oracle_phase(z):
    """Compute the optimal (oracle) phase vector.

    The optimal phase for element n is -arg(z_n), i.e. conjugate the phase.

    Parameters
    ----------
    z : np.ndarray, complex128, shape (N,)

    Returns
    -------
    phase_opt : np.ndarray, shape (N,)
        Optimal phase shifts in radians.
    """
    return -np.angle(z)


# Continuous phase alignment gives (sum of element magnitudes)^2.
# This ideal reference is not a measured hardware limit and is not the finite
# codebook's best power. Those two baselines must not be confused.
def oracle_power(z):
    """Compute the maximum achievable received power (conjugate beamforming).

    Parameters
    ----------
    z : np.ndarray, complex128, shape (N,)

    Returns
    -------
    power : float
    """
    return np.sum(np.abs(z)) ** 2


# Estimate power when choosing codewords uniformly at random for one channel.
# This is a random-decision baseline, not a random input-trigger experiment.
def random_baseline_power(z, codebook, num_trials=100):
    """Compute expected received power under random codebook selection.

    Parameters
    ----------
    z : np.ndarray, complex128, shape (N,)
    codebook : np.ndarray, shape (A, N)
    num_trials : int

    Returns
    -------
    mean_power : float
    std_power : float
    """
    A = codebook.shape[0]
    powers = []
    for _ in range(num_trials):
        # This legacy helper uses NumPy's global generator. A caller must set its seed
        # if it needs repeatable draws; the function does not create a local generator.
        idx = np.random.randint(0, A)
        powers.append(received_power(z, codebook[idx]))
    return float(np.mean(powers)), float(np.std(powers))


# Return the selected power divided by the continuous-alignment reference.
# A result of 0.5 means half of that reference for this sample, not 50% accuracy.
def normalized_received_power(z, phase_vector, z_power_oracle=None):
    """Compute normalized received power P_pred / P_oracle.

    Parameters
    ----------
    z : np.ndarray, complex128, shape (N,)
    phase_vector : np.ndarray, shape (N,)
    z_power_oracle : float, optional
        Pre-computed oracle power. If None, compute it.

    Returns
    -------
    norm_power : float
    """
    p_pred = received_power(z, phase_vector)
    if z_power_oracle is None:
        z_power_oracle = oracle_power(z)
    return p_pred / z_power_oracle if z_power_oracle > 0 else 0.0


# Return the raw power lost relative to the oracle. Larger regret is worse.
# It is not the same quantity as 1 - normalized_received_power.
def regret(z, phase_vector, z_power_oracle=None):
    """Compute regret P_oracle - P_pred.

    Parameters
    ----------
    z : np.ndarray, complex128, shape (N,)
    phase_vector : np.ndarray, shape (N,)
    z_power_oracle : float, optional

    Returns
    -------
    regret_val : float
    """
    p_pred = received_power(z, phase_vector)
    if z_power_oracle is None:
        z_power_oracle = oracle_power(z)
    return z_power_oracle - p_pred


# Return the original winning codeword index, its power, and the oracle power.
# Contiguous class remapping happens later in make_dataset.py, not in this function.
def generate_labels(z, codebook):
    """Generate label (best codebook index) for a given z.

    Parameters
    ----------
    z : np.ndarray, complex128, shape (N,)
    codebook : np.ndarray, shape (A, N)

    Returns
    -------
    label : int
    best_power : float
    oracle_pow : float
    """
    k_star, best_pow, _ = best_codebook_index(z, codebook)
    oracle_pow = oracle_power(z)
    return k_star, best_pow, oracle_pow

def generate_2d_dft_codebook(rows, cols):
    """Generate a planar DFT codebook in DeepMIMO's element ordering."""
    import numpy as np

    r = np.arange(rows)[:, None]
    c = np.arange(cols)[None, :]

    codewords = []

    for kr in range(rows):
        for kc in range(cols):
            phases = 2 * np.pi * (
                kr * r / rows + kc * c / cols
            )

            # DeepMIMO varies the first array dimension fastest.
            codewords.append(phases.flatten(order="F"))

    return np.asarray(codewords)