"""Analysis helpers for the PHYS 142/242 polymer-collapse project (shared by all problems).

Everything here is sampler-agnostic: it only needs 1D time series (one value per sweep),
so it works with any MCMC code in the group as long as it returns per-sweep observables.

Conventions
  * tau_int = 1 + 2 sum_{t>=1} rho(t), so independent samples have tau_int = 1 and the
    effective number of independent samples is n / tau_int.
    (If Lab 12 defines tau_int = 1/2 + sum rho(t), divide our values by 2.)
  * error on a mean = sqrt( var * tau_int / n ).
  * Sokal automatic windowing: the sum over rho(t) is cut at the first t with t >= c * tau_int(t).
"""

import numpy as np
from scipy.integrate import quad

K_BOND = 50.0  # same defaults as polymer_mcmc.py
R0 = 1.0


# ---------------------------------------------------------------------------
# autocorrelation and error bars
# ---------------------------------------------------------------------------

def autocorrelation(series):
    """Normalised autocorrelation function rho(t) = C(t)/C(0) of a 1D series, via FFT (rho[0] = 1)."""
    a = np.asarray(series, dtype=float)
    n = len(a)
    a = a - a.mean()
    f = np.fft.rfft(a, 2 * n)                  # zero-pad to avoid circular wrap-around
    acf = np.fft.irfft(f * np.conj(f))[:n]
    if acf[0] == 0.0:                          # constant series
        return np.ones(n)
    return acf / acf[0]


def integrated_autocorr_time(series, c=6.0):
    """Integrated autocorrelation time with Sokal's automatic window. Returns (tau_int, window)."""
    rho = autocorrelation(series)
    n = len(rho)
    taus = 1.0 + 2.0 * np.cumsum(rho[1:])      # taus[t-1] = tau_int truncated at lag t
    lags = np.arange(1, n)
    hit = np.nonzero(lags >= c * taus)[0]
    window = int(hit[0]) + 1 if len(hit) > 0 else n - 1
    tau = max(float(taus[window - 1]), 1.0)    # clip at 1 (independent samples)
    return tau, window


def mean_error(series):
    """Mean of a correlated 1D series with autocorrelation-corrected error. Returns (mean, error, tau_int)."""
    a = np.asarray(series, dtype=float)
    n = len(a)
    tau, _ = integrated_autocorr_time(a)
    err = np.sqrt(a.var(ddof=1) * tau / n)
    return a.mean(), err, tau


def average_chains(chains, column=None):
    """Average one observable over independent chains (e.g. different seeds).

    chains: list of arrays, one per chain (1D, or 2D with `column` selecting the column, e.g. sdiag).
    Returns a dict with
      mean      mean of the per-chain means
      err       autocorrelation error, per-chain errors combined in quadrature: sqrt(sum e_j^2)/M
      seed_err  std of the per-chain means / sqrt(M), an independent check on err (noisy for small M)
      tau, tau_err   mean and std/sqrt(M) of the per-chain tau_int
    """
    means, errs, taus = [], [], []
    for c in chains:
        c = np.asarray(c)
        s = c if column is None else c[:, column]
        m, e, t = mean_error(s)
        means.append(m); errs.append(e); taus.append(t)
    means, errs, taus = np.array(means), np.array(errs), np.array(taus)
    M = len(chains)
    return dict(
        mean=means.mean(),
        err=np.sqrt(np.sum(errs**2)) / M,
        seed_err=means.std(ddof=1) / np.sqrt(M) if M > 1 else np.nan,
        tau=taus.mean(),
        tau_err=taus.std(ddof=1) / np.sqrt(M) if M > 1 else np.nan,
    )


def blocked_jackknife(series, func, n_blocks=50):
    """Delete-one-block jackknife for any function of a 1D series, e.g. the heat capacity
    func = lambda u: u.var() / (N * T**2). Blocks should be longer than tau_int.
    Returns (func(series), jackknife error)."""
    a = np.asarray(series, dtype=float)
    b = len(a) // n_blocks
    blocks = a[: b * n_blocks].reshape(n_blocks, b)
    theta_full = func(blocks.ravel())
    theta_i = np.array([func(np.delete(blocks, i, axis=0).ravel()) for i in range(n_blocks)])
    err = np.sqrt((n_blocks - 1) / n_blocks * np.sum((theta_i - theta_i.mean()) ** 2))
    return theta_full, err


def half_check(series):
    """Equilibration check: z-score of (mean of first half - mean of second half) of a post-burn-in series,
    each half with its own autocorrelation error. |z| >> 3 means the series is still drifting."""
    h = len(series) // 2
    m1, e1, _ = mean_error(series[:h])
    m2, e2, _ = mean_error(series[h:2 * h])
    return (m1 - m2) / np.sqrt(e1**2 + e2**2)


def fit_power_law(n, y, err):
    """Weighted least-squares fit y = A n^p in log-log space (relative error of y is err/y).
    Returns (p, err_p, A, chi2_red). err_p is inflated by sqrt(chi2_red) when chi2_red > 1, because small-N
    chains have finite-size corrections and a bad fit means the plain error on p is too optimistic."""
    n, y, err = np.asarray(n, float), np.asarray(y, float), np.asarray(err, float)
    sig = err / y
    coef, cov = np.polyfit(np.log(n), np.log(y), 1, w=1.0 / sig, cov="unscaled")
    chi2_red = np.sum(((np.log(y) - np.polyval(coef, np.log(n))) / sig) ** 2) / (len(n) - 2)
    return coef[0], np.sqrt(cov[0, 0]) * max(1.0, np.sqrt(chi2_red)), np.exp(coef[1]), chi2_red


def sigma_diff(a, err_a, b, err_b):
    """Difference a - b in units of its combined standard error."""
    return (a - b) / np.sqrt(err_a**2 + err_b**2)


# ---------------------------------------------------------------------------
# exact N = 2 results (Problem A / C validation)
# ---------------------------------------------------------------------------

def bond_moments(T, k=K_BOND, r0=R0):
    """<d> and <d^2> for N = 2 from P(d) ~ d^2 exp(-k (d - r0)^2 / T), by numerical quadrature."""
    w = lambda d: d**2 * np.exp(-k * (d - r0) ** 2 / T)
    hi = r0 + 15.0 * np.sqrt(T / k)            # the Gaussian has std sqrt(T/2k); 15 sqrt(T/k) is far in the tail
    z = quad(w, 0, hi, points=[r0])[0]
    d1 = quad(lambda d: d * w(d), 0, hi, points=[r0])[0] / z
    d2 = quad(lambda d: d**2 * w(d), 0, hi, points=[r0])[0] / z
    return d1, d2


# ---------------------------------------------------------------------------
# verification of the Hastings factor
# ---------------------------------------------------------------------------

def check_detailed_balance(energy_fn, log_hastings_fn, x, T, step, mu, n_trials=1000, seed=0):
    """Numerical check of detailed balance for the biased single-bead move, using the explicit Gaussian densities.

    For a random move x -> x' (bead i displaced by dr ~ N(mu xhat, s^2 1)) detailed balance requires
        pi(x) q(x'|x) A(x->x') = pi(x') q(x|x') A(x'->x),   pi = exp(-U/T),
    with the reverse move being the displacement -dr of the same bead (the 1/N bead choice cancels).
    We evaluate both sides in logs, with the acceptance A = min(1, exp(-dU/T + log_hastings)).
    Returns dict of maximum absolute residuals over n_trials moves:
      closed_form  | ln q(x|x') - ln q(x'|x) - log_hastings(dx) |  (checks the formula -2 mu dx/s^2)
      hastings     |ln LHS - ln RHS| with the Hastings factor      (should be ~1e-13)
      uncorrected  |ln LHS - ln RHS| without it                    (should be clearly nonzero if mu != 0)
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    ex = np.array([1.0, 0.0, 0.0])
    res = dict(closed_form=0.0, hastings=0.0, uncorrected=0.0)
    for _ in range(n_trials):
        i = rng.integers(n)
        delta = rng.normal(0.0, step, 3)
        delta[0] += mu
        x_new = x.copy()
        x_new[i] += delta
        u, u_new = energy_fn(x), energy_fn(x_new)
        du = u_new - u
        ln_q_fwd = -np.sum((delta - mu * ex) ** 2) / (2 * step**2)    # ln q(x'|x) + const
        ln_q_rev = -np.sum((-delta - mu * ex) ** 2) / (2 * step**2)   # ln q(x|x') + const
        res["closed_form"] = max(res["closed_form"], abs((ln_q_rev - ln_q_fwd) - log_hastings_fn(delta[0], mu, step)))
        # with Hastings factor
        lnA_f = min(0.0, -du / T + log_hastings_fn(delta[0], mu, step))
        lnA_r = min(0.0, +du / T + log_hastings_fn(-delta[0], mu, step))
        lhs = -u / T + ln_q_fwd + lnA_f
        rhs = -u_new / T + ln_q_rev + lnA_r
        res["hastings"] = max(res["hastings"], abs(lhs - rhs))
        # without
        lhs0 = -u / T + ln_q_fwd + min(0.0, -du / T)
        rhs0 = -u_new / T + ln_q_rev + min(0.0, +du / T)
        res["uncorrected"] = max(res["uncorrected"], abs(lhs0 - rhs0))
    return res


# ---------------------------------------------------------------------------
# running and summarising several seeds
# ---------------------------------------------------------------------------

def run_seeds(sampler, x0, seeds, **kwargs):
    """Run `sampler` once per seed. The sampler must have the signature of polymer_mcmc.metropolis
    and return (energies, rg2, sdiag, acceptance, x_final). kwargs: T, n_sweeps, step, bias, hastings, burnin.
    x0 is one start configuration shared by all seeds, or a function seed -> configuration (independent starts)."""
    runs = []
    for seed in seeds:
        x_start = x0(seed) if callable(x0) else x0          # x0 may be a function seed -> start configuration
        energies, rg2, sdiag, acceptance, x_final = sampler(x_start, seed=seed, **kwargs)
        runs.append(dict(energies=energies, rg2=rg2, sdiag=sdiag, acc=acceptance, x=x_final))
    return runs


def summarize_runs(runs):
    """Seed-averaged means, errors and tau_int of U, R_g^2, S_xx, S_yy, S_zz, plus the acceptance rate."""
    out = dict(
        U=average_chains([r["energies"] for r in runs]),
        Rg2=average_chains([r["rg2"] for r in runs]),
        Sxx=average_chains([r["sdiag"] for r in runs], column=0),
        Syy=average_chains([r["sdiag"] for r in runs], column=1),
        Szz=average_chains([r["sdiag"] for r in runs], column=2),
    )
    acc = np.array([r["acc"] for r in runs])
    M = len(acc)
    out["acc"] = dict(mean=acc.mean(), err=acc.std(ddof=1) / np.sqrt(M) if M > 1 else np.nan)
    return out


# ---------------------------------------------------------------------------
# plotting (matplotlib axes passed in, so group members can compose figures)
# ---------------------------------------------------------------------------

def block_average(series, n_points=200):
    """Average a long series into ~n_points blocks; returns (block centres, block means)."""
    a = np.asarray(series, dtype=float)
    b = max(len(a) // n_points, 1)
    m = len(a) // b
    return (np.arange(m) + 0.5) * b, a[: m * b].reshape(m, b).mean(axis=1)


def plot_equilibration(ax, traces, ylabel, burnin=None, n_points=200):
    """Block-averaged trace(s) versus sweep, to choose the burn-in. traces: dict label -> 1D series."""
    for label, series in traces.items():
        xs, ys = block_average(series, n_points)
        ax.plot(xs, ys, label=label)
    if burnin is not None:
        ax.axvline(burnin, color="k", ls="--", lw=1, label=f"burn-in = {burnin}")
    ax.set_xlabel("sweep"); ax.set_ylabel(ylabel); ax.legend()


def plot_grouped_bars(ax, group_labels, series, ylabel, title="", logy=False):
    """Grouped bars with error bars. series: dict label -> (values, errors), each of length len(group_labels)."""
    n = len(series)
    width = 0.8 / n
    xs = np.arange(len(group_labels))
    for k, (label, (vals, errs)) in enumerate(series.items()):
        ax.bar(xs + (k - (n - 1) / 2) * width, vals, width, yerr=errs, capsize=3, label=label)
    ax.set_xticks(xs); ax.set_xticklabels(group_labels)
    ax.set_ylabel(ylabel); ax.set_title(title)
    if logy:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, ax.get_ylim()[1] * 1.35)    # headroom so the legend does not cover the bars
    ax.legend(fontsize=8, loc="upper left")


def plot_grouped_points(ax, group_labels, series, ylabel, title=""):
    """Like plot_grouped_bars but with markers (no zero baseline), better for comparing means that are close.
    series: dict label -> (values, errors)."""
    n = len(series)
    xs = np.arange(len(group_labels))
    for k, (label, (vals, errs)) in enumerate(series.items()):
        ax.errorbar(xs + (k - (n - 1) / 2) * 0.2, vals, yerr=errs, fmt="o", capsize=4, label=label)
    ax.set_xticks(xs); ax.set_xticklabels(group_labels); ax.set_xlim(-0.6, len(group_labels) - 0.4)
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
