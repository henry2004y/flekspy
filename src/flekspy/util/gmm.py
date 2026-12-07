"""GMM-related utility functions."""
from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Dict, List, Any

if TYPE_CHECKING:
    from sklearn.mixture import GaussianMixture

def generate_synthetic_gmm_data(components: List[Dict[str, Any]],
                                shuffle: bool = True,
                                random_state: int = 0) -> np.ndarray:
    """Generates synthetic data for a Gaussian Mixture Model (GMM).

    This function creates a dataset composed of multiple Gaussian distributions,
    each defined by a set of parameters.

    Parameters
    ----------
    components : List[Dict[str, Any]]
        A list of dictionaries, where each dictionary defines a Gaussian
        component and must contain the following keys:
        - 'n_samples': The number of samples to generate for this component.
        - 'mean': A NumPy array representing the mean of the distribution.
        - 'cov': A NumPy array representing the covariance matrix.
    shuffle : bool, optional
        If True (default), the generated data from all components will be
        shuffled to mix the populations.
    random_state : int, optional
        A seed for the random number generator to ensure reproducibility.
        Defaults to 0.

    Returns
    -------
    np.ndarray
        A NumPy array containing the combined and shuffled synthetic data.
        The shape of the array will be (total_samples, n_features).

    """
    rng = np.random.default_rng(random_state)
    all_data = []

    for comp in components:
        data = rng.multivariate_normal(
            comp['mean'], comp['cov'], comp['n_samples']
        )
        all_data.append(data)

    synthetic_data = np.vstack(all_data)

    if shuffle:
        np.random.shuffle(synthetic_data)

    return synthetic_data

def compare_gmm_results(original_params: List[Dict[str, Any]],
                        gmm_fit: GaussianMixture,
                        isotropic: bool) -> None:
    """Prints a comparison of original and GMM-fitted parameters.

    This utility function provides a clear, side-by-side view of the
    parameters used to generate synthetic data and those extracted by the GMM.

    Parameters
    ----------
    original_params : List[Dict[str, Any]]
        A list of dictionaries, where each dictionary contains the original
        parameters for a synthetic data component. For isotropic cases,
        it must contain 'center' and 'temp' keys. For anisotropic cases, it
        must contain 'center', 'temp_parallel', and 'temp_perp'.
    gmm_fit : GaussianMixture
        The fitted `sklearn.mixture.GaussianMixture` object.
    isotropic : bool
        A flag indicating whether the comparison should be for isotropic or
        anisotropic parameters.

    """
    print("--- Original Synthetic Data Parameters ---")
    for i, params in enumerate(original_params):
        if isotropic:
            print(f"  Population {i+1}: Center = {params['center'].tolist()}, "
                  f"Temperature = {params['temp']}")
        else:
            print(f"  Population {i+1}: Center = {params['center'].tolist()}, "
                  f"Temp Parallel = {params['temp_parallel']}, "
                  f"Temp Perp = {params['temp_perp']}")

    print("\n--- GMM Extracted Parameters ---")
    extracted_params = get_gmm_parameters(
        gmm_fit, isotropic=isotropic
    )

    for i, params in enumerate(extracted_params):
        center = [round(c, 5) for c in params["center"]]
        if isotropic:
            v_th_sq = round(params["v_th_sq"], 5)
            print(f"  Component {i+1}: Center = {center}, v_th_sq = {v_th_sq}")
        else:
            v_th_sq_par = round(params["v_parallel_sq"], 5)
            v_th_sq_per = round(params["v_perp_sq"], 5)
            print(f"  Component {i+1}: Center = {center}, "
                  f"v_th_sq_parallel = {v_th_sq_par}, "
                  f"v_th_sq_perp = {v_th_sq_per}")

def get_gmm_parameters(gmm: "GaussianMixture",
                       isotropic: bool = True) -> List[dict]:
    """
    Extracts physical parameters from a fitted GMM.

    This method returns the squared thermal velocities (variances) from the
    covariance matrix of the GM
    M components. It does not perform any unit
    conversions.

    Args:
        gmm ("GaussianMixture"): The fitted GMM model.
        isotropic (bool, optional): If True, assumes an isotropic Maxwellian
                                    distribution and returns a single scalar v_th_sq.
                                    If False, assumes a Bi-Maxwellian distribution and returns
                                    parallel and perpendicular components. Defaults to True.

    Returns:
        list of dict: A list of dictionaries, one for each Gaussian component.
                      - Isotropic: {'center': [mx, my], 'v_th_sq': v_sq}
                      - Bi-Maxwellian: {'center': [mx, my], 'v_parallel_sq': v_par_sq, 'v_perp_sq': v_perp_sq}
    """
    if isotropic:
        return [
            {
                "center": mean.tolist(),
                "v_th_sq": np.trace(cov) / len(mean),
            }
            for mean, cov in zip(gmm.means_, gmm.covariances_)
        ]
    else:
        return [
            {
                "center": mean.tolist(),
                "v_parallel_sq": cov[0, 0],
                "v_perp_sq": cov[1, 1],
            }
            for mean, cov in zip(gmm.means_, gmm.covariances_)
        ]
