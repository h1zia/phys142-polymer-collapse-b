"""Numba-free checks of the Problem C code (small chains, short runs). Run:  python test_partC2.py

NUMBA_DISABLE_JIT=1 makes every @njit function run as plain Python, so this tests the *logic* of the
exact functions that the notebook later runs compiled. (If numba is not installed at all, a do-nothing
@njit is substituted so the script still runs.)
"""
import os
os.environ["NUMBA_DISABLE_JIT"] = "1"          # must be set before numba is imported
import sys, types
try:
    import numba                                # noqa: F401
except ImportError:
    stub = types.ModuleType("numba")
    stub.njit = lambda f: f
    sys.modules["numba"] = stub

import numpy as np
from polymer_mcmc2 import (straight_chain, energy, local_energy, local_energy_at, radius_of_gyration_sq,
                          gyration_diag, log_hastings, metropolis, metropolis_basic, step_for, anneal)
from polymer_analysis2 import (autocorrelation, integrated_autocorr_time, mean_error, blocked_jackknife,
                              check_detailed_balance, bond_moments, run_seeds, summarize_runs, sigma_diff,
                              half_check, fit_power_law)

fails = []
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)

rng = np.random.default_rng(0)

# ---- 1. statistics helpers on an AR(1) series: rho(t) = phi^t  =>  tau_int = (1+phi)/(1-phi) ----------------
def ar1(n, phi, rng):
    e = rng.normal(size=n)
    a = np.empty(n); a[0] = e[0]
    for t in range(1, n):
        a[t] = phi * a[t - 1] + e[t]
    return a

phi = 0.9
tau_exact = (1 + phi) / (1 - phi)
taus = [integrated_autocorr_time(ar1(100_000, phi, rng))[0] for _ in range(10)]
check("tau_int of AR(1), phi=0.9", abs(np.mean(taus) - tau_exact) < 0.1 * tau_exact,
      f"measured {np.mean(taus):.1f} +- {np.std(taus, ddof=1)/np.sqrt(10):.1f}, exact (1+phi)/(1-phi) = {tau_exact:.1f}")

# error on the mean: sigma^2 = var * tau / n, var = 1/(1-phi^2)
n = 20_000
series = [ar1(n, phi, rng) for _ in range(40)]
true_err = np.std([s.mean() for s in series], ddof=1)
est_err = np.mean([mean_error(s)[1] for s in series])
check("autocorrelation error on the mean", abs(est_err - true_err) < 0.25 * true_err,
      f"estimated {est_err:.4f} vs scatter of 40 independent means {true_err:.4f}")
_, jk_err = blocked_jackknife(series[0], np.mean, n_blocks=40)
check("blocked jackknife error of the mean", abs(jk_err - est_err) < 0.4 * est_err,
      f"jackknife {jk_err:.4f} vs autocorr {mean_error(series[0])[1]:.4f}")

# ---- 2. physics helpers ------------------------------------------------------------------------------------
x = straight_chain(8) + 0.3 * rng.normal(size=(8, 3))
mx = 0.0
for _ in range(200):
    i = rng.integers(8); xn = x.copy(); xn[i] += 0.2 * rng.normal(size=3)
    mx = max(mx, abs((local_energy(xn, i) - local_energy(x, i)) - (energy(xn) - energy(x))))
check("local dU equals full dU", mx < 1e-9, f"max residual {mx:.1e}")
check("S_xx + S_yy + S_zz = R_g^2", abs(gyration_diag(x).sum() - radius_of_gyration_sq(x)) < 1e-12)

# ---- 3. detailed balance of the Hastings-corrected move (math: see notebook / report) ---------------------
x4 = straight_chain(4) + 0.15 * rng.normal(size=(4, 3))
for mu, step in [(0.1, 0.1), (0.3, 0.2)]:
    r = check_detailed_balance(energy, log_hastings, x4, T=1.0, step=step, mu=mu, n_trials=2000)
    check(f"detailed balance, mu={mu}, s={step}",
          r["closed_form"] < 1e-9 and r["hastings"] < 1e-9 and r["uncorrected"] > 1e-2,
          f"closed-form {r['closed_form']:.1e}, with Hastings {r['hastings']:.1e}, without {r['uncorrected']:.2f}")
r0 = check_detailed_balance(energy, log_hastings, x4, T=1.0, step=0.1, mu=0.0, n_trials=500)
check("mu = 0 needs no correction", r0["uncorrected"] < 1e-9 and r0["hastings"] < 1e-9)

# ---- 4. bookkeeping inside metropolis -----------------------------------------------------------------------
E, R, S, acc, xf = metropolis(straight_chain(6), T=1.0, n_sweeps=300, step=0.1, seed=1, bias=0.1, hastings=True, burnin=50)
check("tracked U equals energy(x_final)", abs(E[-1] - energy(xf)) < 1e-9, f"diff {E[-1]-energy(xf):.1e}")
check("sdiag sums to rg2 for every sweep", np.max(np.abs(S.sum(axis=1) - R)) < 1e-12)
Eb4, Rb4, accb4, xb4 = metropolis_basic(straight_chain(6), 1.0, 300, 0.1, 1)   # starter-compatible 4-tuple
Es5, Rs5, _, accs5, _ = metropolis(straight_chain(6), T=1.0, n_sweeps=300, step=0.1, seed=1)
check("metropolis_basic = starter-style 4-tuple of the symmetric sampler", np.allclose(Eb4, Es5) and accb4 == accs5)
# the burn-in must not change the chain, only discard its start
Ea, Ra, _, _, _ = metropolis(straight_chain(6), T=1.0, n_sweeps=200, step=0.1, seed=5, bias=0.1, hastings=True, burnin=0)
Eb, Rb, _, _, _ = metropolis(straight_chain(6), T=1.0, n_sweeps=150, step=0.1, seed=5, bias=0.1, hastings=True, burnin=50)
check("burn-in discards the first sweeps of the same chain", np.allclose(Ea[50:], Eb))

# ---- 5. N = 2: all three samplers give the exact <d> and <S_aa> = <d^2>/12 ----------------------------------
# For N = 2: R_g^2 = d^2/4, so d = 2 sqrt(R_g^2); S_ab = b_a b_b / 4 with b = r2 - r1; isotropy => <S_aa> = <d^2>/12.
T, step, seeds = 1.0, 0.1, (142, 143, 144)
d1, d2 = bond_moments(T)
print(f"\nN = 2 exact: <d> = {d1:.5f}, <d^2> = {d2:.5f}, <S_aa> = <d^2>/12 = {d2/12:.5f}")
cfgs = {"symmetric": dict(), "biased, no Hastings": dict(bias=step), "biased + Hastings": dict(bias=step, hastings=True)}
for name, kw in cfgs.items():
    runs = run_seeds(metropolis, straight_chain(2), seeds, T=T, n_sweeps=40_000, step=step, burnin=2000, **kw)
    d_chains = [2 * np.sqrt(r["rg2"]) for r in runs]
    from polymer_analysis2 import average_chains
    dm = average_chains(d_chains)
    sm = summarize_runs(runs)
    zd = sigma_diff(dm["mean"], dm["err"], d1, 0.0)
    zs = [sigma_diff(sm[k]["mean"], sm[k]["err"], d2 / 12, 0.0) for k in ("Sxx", "Syy", "Szz")]
    check(f"N=2 <d>, {name}", abs(zd) < 3.5, f"{dm['mean']:.4f} +- {dm['err']:.4f} (z = {zd:+.1f}), acceptance {sm['acc']['mean']:.2f}")
    check(f"N=2 <S_aa>, {name}", max(abs(z) for z in zs) < 3.5,
          f"({sm['Sxx']['mean']:.4f}, {sm['Syy']['mean']:.4f}, {sm['Szz']['mean']:.4f}) +- {sm['Sxx']['err']:.4f}, z = {np.round(zs, 1)}")

# ---- 6. N = 4 end to end (small chain, no numba): Hastings run should agree with symmetric --------------------
N, T, step, seeds = 4, 1.0, 0.1, (142, 143, 144)
print(f"\nN = {N} end-to-end, T = {T}, 3 seeds")
res = {}
for name, kw in cfgs.items():
    runs = run_seeds(metropolis, straight_chain(N), seeds, T=T, n_sweeps=30_000, step=step, burnin=3000, **kw)
    res[name] = summarize_runs(runs)
    s = res[name]
    print(f"  {name:20s} acc {s['acc']['mean']:.2f}  <Rg2> = {s['Rg2']['mean']:.3f}+-{s['Rg2']['err']:.3f}  "
          f"<S> = ({s['Sxx']['mean']:.3f}, {s['Syy']['mean']:.3f}, {s['Szz']['mean']:.3f}) +- {s['Sxx']['err']:.3f}  "
          f"tau(Rg2) = {s['Rg2']['tau']:.1f}")
sym, unc, cor = res["symmetric"], res["biased, no Hastings"], res["biased + Hastings"]
zc = {k: sigma_diff(cor[k]["mean"], cor[k]["err"], sym[k]["mean"], sym[k]["err"]) for k in ("Rg2", "Sxx", "Syy", "Szz")}
zu = {k: sigma_diff(unc[k]["mean"], unc[k]["err"], sym[k]["mean"], sym[k]["err"]) for k in ("Rg2", "Sxx", "Syy", "Szz")}
print("  z (Hastings - symmetric):", {k: round(v, 1) for k, v in zc.items()})
print("  z (uncorrected - symmetric):", {k: round(v, 1) for k, v in zu.items()})
check("N=4 Hastings agrees with symmetric", max(abs(v) for v in zc.values()) < 3.5)
check("N=4 Hastings acceptance is lower than symmetric", cor["acc"]["mean"] < sym["acc"]["mean"])

# ---- 7. scaling-extension helpers ------------------------------------------------------------------------------
xs = straight_chain(10) + 0.3 * rng.normal(size=(10, 3))
check("local_energy_at(x, i, x[i]) = local_energy(x, i)",
      max(abs(local_energy_at(xs, i, xs[i]) - local_energy(xs, i)) for i in range(10)) < 1e-9)
mx = 0.0
for _ in range(200):                                    # dU of a move via local_energy_at vs the full energy
    i = rng.integers(10); r_new = xs[i] + 0.2 * rng.normal(size=3); xn = xs.copy(); xn[i] = r_new
    mx = max(mx, abs((local_energy_at(xs, i, r_new) - local_energy_at(xs, i, xs[i])) - (energy(xn) - energy(xs))))
check("dU from local_energy_at equals full dU", mx < 1e-9, f"max residual {mx:.1e}")
xa = anneal(straight_chain(6), [4.0, 1.0], 200, seed=3)
check("anneal returns an (N,3) chain with finite energy", xa.shape == (6, 3) and np.isfinite(energy(xa)))
runs = run_seeds(metropolis, lambda seed: anneal(straight_chain(4), [2.0], 50, seed), (1, 2), T=1.0, n_sweeps=100,
                 step=0.1, burnin=10)
check("run_seeds accepts a start-configuration function", len(runs) == 2)
# power-law fit recovers a known exponent (y = 0.9 n^0.588, 3% noise) and the error bar covers it
n_ = np.array([8, 16, 32, 64.]); y_ = 0.9 * n_**0.588 * (1 + 0.03 * rng.normal(size=4))
p, ep, A, c2 = fit_power_law(n_, y_, 0.03 * y_)
check("fit_power_law recovers the exponent", abs(p - 0.588) < 3 * ep, f"p = {p:.3f} +- {ep:.3f}, chi2_red = {c2:.2f}")
check("half_check: stationary AR(1) series", abs(half_check(ar1(40_000, 0.9, rng))) < 4)
check("half_check: flags a drifting series", abs(half_check(ar1(40_000, 0.9, rng) + np.linspace(0, 5, 40_000))) > 4)

if fails:
    print("\nFAILED:", fails)
    raise SystemExit(1)                                  # shows as an error only when a check actually failed
print("\nALL CHECKS PASSED")
