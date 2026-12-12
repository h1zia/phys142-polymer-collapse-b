import numpy as np


def integrated_autocorrelation_time(values):
    a = np.asarray(values, dtype=float)
    if len(a) < 16 or not np.all(np.isfinite(a)):
        return np.nan, False
    a = a - a.mean()
    if np.dot(a, a) == 0.0:
        return np.nan, False

    n = len(a)
    fft_size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(a, n=fft_size)
    autocov = np.fft.irfft(spectrum * spectrum.conjugate(), n=fft_size)[:n]
    autocov /= np.arange(n, 0, -1) 
    rho = autocov / autocov[0]
    last_pair = np.inf
    pair_sum = 0.0
    cutoff_found = False
    for lag in range(0, n // 2 - 1, 2):
        pair = rho[lag] + rho[lag + 1]
        if pair <= 0.0:
            cutoff_found = True
            break
        pair = min(pair, last_pair) 
        pair_sum += pair
        last_pair = pair
    return max(0.5, pair_sum - 0.5), cutoff_found


def observables(U, rg2, N, T):
    return np.array([
        np.sqrt(np.mean(rg2)),
        np.mean(U) / N,
        np.var(U, ddof=0) / (N * T**2),
    ])


def analyze_run(U, rg2, N, T, rng, n_bootstrap=1000, block_factor=5.0):
    """Analyze ONE stationary production run, keeping time order intact.

    Block length is ceil(block_factor * largest estimated tau). We check size,
    energy, and squared energy fluctuations because Cv is a variance.
    Blocks should be long compared with correlations AND numerous. Try larger
    block factors and longer runs to check stability of the errors.
    """
    U = np.asarray(U, dtype=float)
    rg2 = np.asarray(rg2, dtype=float)
    if len(U) != len(rg2) or len(U) < 16:
        raise ValueError('Need matching U and rg2 arrays with at least 16 samples.')
    if not np.all(np.isfinite(U)) or not np.all(np.isfinite(rg2)):
        raise ValueError('Nonfinite measurements: inspect the sampler.')

    variance_trace = (U - U.mean())**2
    measurements = [rg2, U, variance_trace]
    diagnostics = [integrated_autocorrelation_time(a) for a in measurements]
    taus = np.array([item[0] for item in diagnostics])
    warnings = []
    result = {
        'tau_rg2': taus[0], 'tau_U': taus[1], 'tau_U_fluct_sq': taus[2],
        'n_samples': len(U), 'n_used': len(U), 'n_blocks': 0, 'block_length': 0,
    }

    if not np.all(np.isfinite(taus)):
        warnings.append('Undefined autocorrelation time; inspect constant/short traces')
        estimate = observables(U, rg2, N, T)
        errors = np.full(3, np.nan)
    else:
        max_tau = float(np.max(taus))
        length = max(1, int(np.ceil(block_factor * max_tau)))
        n_blocks = len(U) // length
        result.update(block_length=length, n_blocks=n_blocks)
        if not all(item[1] for item in diagnostics):
            warnings.append('Autocorrelation tail did not reach its cutoff')
        if len(U) < 50 * max_tau:
            warnings.append('Production is shorter than 50 times the largest tau')
        if n_blocks < 30:
            warnings.append('Fewer than 30 blocks; extend production for stable errors')

        if n_blocks < 2:
            estimate = observables(U, rg2, N, T)
            errors = np.full(3, np.nan)
            warnings.append('Too few blocks to estimate bootstrap errors')
        else:
            # Drop only the final incomplete block. Estimate and errors use
            # exactly the same retained data; record the retained count.
            used = n_blocks * length
            result['n_used'] = used
            u = U[:used]
            r = rg2[:used]
            estimate = observables(u, r, N, T)

            center = u.mean()
            v = u - center
            block_v = v.reshape(n_blocks, length).mean(axis=1)
            block_v2 = (v**2).reshape(n_blocks, length).mean(axis=1)
            block_rg2 = r.reshape(n_blocks, length).mean(axis=1)
            bootstrap = np.empty((n_bootstrap, 3))
            for b in range(n_bootstrap):
                # Draw whole paired U/Rg^2 blocks WITH replacement.
                indices = rng.integers(0, n_blocks, size=n_blocks)
                mean_v = block_v[indices].mean()
                variance = max(0.0, block_v2[indices].mean() - mean_v**2)
                bootstrap[b] = [
                    np.sqrt(block_rg2[indices].mean()),
                    (center + mean_v) / N,
                    variance / (N * T**2),
                ]
            errors = bootstrap.std(axis=0, ddof=1)

    
    midpoint = len(U) // 2
    half_difference = np.abs(
        observables(U[:midpoint], rg2[:midpoint], N, T)
        - observables(U[midpoint:], rg2[midpoint:], N, T)
    )
    if np.any(np.isfinite(errors) & (half_difference > 4 * errors)):
        warnings.append('First and second production halves disagree; inspect drift')

    for i, name in enumerate(['rms_rg', 'energy_per_bead', 'cv_per_bead']):
        result[name] = estimate[i]
        result[name + '_se'] = errors[i]  
    result['effective_samples_rg2'] = (
        result['n_used'] / (2 * taus[0]) if np.isfinite(taus[0]) else np.nan
    )
    result['warnings'] = '; '.join(warnings)
    return result
