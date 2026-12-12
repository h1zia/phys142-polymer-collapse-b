"""Starter code for the PHYS 142/242 final project
"Polymer Collapse with MCMC: A Toy Model of Protein Folding".

Bead-spring homopolymer in reduced units (epsilon = sigma = k_B = 1):

    U(x) = sum_{i=0}^{N-2} k (|r_{i+1} - r_i| - r0)^2      bonds (fixed: never formed or broken)
         + sum_{|i-j|>=2} 4 (r_ij^-12 - r_ij^-6)           Lennard-Jones between non-bonded beads

sampled from pi(x) ~ exp(-U(x)/T) with single-bead Metropolis moves.

This is a correct but deliberately simple baseline:
  * symmetric Gaussian proposal only (so no Hastings factor is needed);
  * the full O(N^2) energy is recomputed for every proposed move;
  * pure Python/NumPy.
It is fast enough for N = 2 (Problem A). For Problems B-D you will need to make
it much faster, e.g., by computing the energy change of a single-bead move in
O(N), and/or compiling the inner loop with Numba.

Run `python polymer_mcmc2.py` for a short demonstration.

Part C additions (biased proposal + Hastings correction, gyration tensor diagonal):
  gyration_diag, log_hastings, metropolis(..., bias, hastings, burnin), metropolis_basic.
"""

import numpy as np
from numba import njit

K_BOND = 50.0  # bond stiffness k
R0 = 1.0  # bond rest length r0


def straight_chain(n_beads, r0=R0):
    """Initial configuration: beads on a straight line along x, spaced by r0."""
    x = np.zeros((n_beads, 3))
    x[:, 0] = r0 * np.arange(n_beads)
    return x

@njit
def energy(x, k=K_BOND, r0=R0):
    """Total potential energy U(x) of an (N, 3) array of bead positions."""
    n = len(x)
    u_bond = 0.0
    u_lj = 0.0
    for i in range(n - 1):
        r_ij = np.linalg.norm(x[i + 1] - x[i])
        u_bond += k * (r_ij - r0) ** 2
    for i in range(n):
        for j in range(i + 2, n):
            r_ij = np.linalg.norm(x[i] - x[j])
            inv_r6 = 1.0 / r_ij**6
            u_lj += 4.0 * (inv_r6**2 - inv_r6)
    return u_bond + u_lj

@njit
def radius_of_gyration_sq(x):
    """R_g^2 = (1/N) sum_i |r_i - r_cm|^2."""
    n = len(x)
    r_cm = np.zeros(3)
    for i in range(n):
        r_cm += x[i]
    r_cm /= n
    rg2 = 0.0
    for i in range(n):
        rg2 += np.sum((x[i] - r_cm) ** 2)
    return rg2 / n

@njit
def local_energy(x, i, k=K_BOND, r0=R0):
    u_bond = 0.0
    # harmonic bonds
    if i > 0:
        r_prev = np.linalg.norm(x[i] - x[i - 1])
        u_bond += k * (r_prev - r0) ** 2
    if i < len(x) - 1:
        r_next = np.linalg.norm(x[i + 1] - x[i])
        u_bond += k * (r_next - r0) ** 2
    # lennard jones interactions
    for j in range(len(x)):
        if abs(i - j) >= 2:
            r_ij = np.linalg.norm(x[i] - x[j])
            inv_r6 = 1.0 / r_ij**6
            u_bond += 4.0 * (inv_r6**2 - inv_r6)
    return u_bond


@njit
def local_energy_at(x, i, r, k=K_BOND, r0=R0):
    """Energy of bead i if it sat at position r, all other beads fixed (same value as local_energy when r = x[i]).

    Scalar arithmetic only: no temporary arrays and no np.linalg.norm calls, which dominate the run time of
    local_energy inside numba. It also lets metropolis test a move without copying the whole chain. O(N).
    """
    u = 0.0
    for j in range(len(x)):
        if j == i:
            continue
        dx = r[0] - x[j, 0]
        dy = r[1] - x[j, 1]
        dz = r[2] - x[j, 2]
        r2 = dx * dx + dy * dy + dz * dz
        if abs(i - j) == 1:                          # harmonic bond
            u += k * (np.sqrt(r2) - r0) ** 2
        else:                                        # lennard jones
            inv_r6 = 1.0 / (r2 * r2 * r2)
            u += 4.0 * (inv_r6 * inv_r6 - inv_r6)
    return u

# ---------------------------------------------------------------------------
# Problem C: biased proposal, Hastings correction, gyration tensor
# ---------------------------------------------------------------------------

@njit
def gyration_diag(x):
    """S_nn = (1/N) sum_i (r_i,n - r_cm,n)^2 for n = x, y, z. Note S_xx + S_yy + S_zz = R_g^2."""
    n = len(x)
    r_cm = np.zeros(3)
    for i in range(n):
        r_cm += x[i]
    r_cm /= n
    s = np.zeros(3)
    for i in range(n):
        d = x[i] - r_cm
        s += d * d
    return s / n

@njit
def log_hastings(dx, mu, step):
    """ln[ q(x|x') / q(x'|x) ] = -2 mu dx / s^2 for the proposal dr ~ N(mu xhat, s^2 1).

    dx is the full x-displacement of the moved bead (it already includes the +mu shift).
    Forward density ~ exp[-(dx - mu)^2 / 2s^2], reverse (displacement -dx) ~ exp[-(dx + mu)^2 / 2s^2];
    the y and z factors and the 1/N bead choice cancel. For mu = 0 this is exactly 0.
    """
    return -2.0 * mu * dx / step**2

@njit
def metropolis(x, T, n_sweeps, step, seed, bias=0.0, hastings=False, burnin=0): #replaced rng with seed, added bias (float), hastings (bool), burnin (int)
    """Single-bead Metropolis sampling at temperature T.

    One sweep is N attempted moves. Each move picks a bead uniformly at random
    and displaces it by dr ~ N(bias xhat, step^2 1): a Gaussian with standard deviation
    `step` in each direction and mean shift `bias` along +x (Problem C uses bias = step).
      * bias = 0:                 symmetric proposal, accept with min(1, exp(-dU/T)).
      * bias != 0, hastings=False: biased proposal, NO correction (samples the wrong distribution).
      * bias != 0, hastings=True:  biased proposal with the Hastings factor,
                                   accept with min(1, exp(-dU/T) q(x|x')/q(x'|x)).

    The state is recorded after every sweep. A rejected move leaves the chain
    where it is, and that repeated state is a legitimate sample: it is recorded
    like any other. Keeping only accepted states would bias every average.
    The first `burnin` sweeps are run but not recorded, and not counted in the acceptance rate.

    Returns (energies, rg2, sdiag, acceptance_fraction, final_x), where energies and
    rg2 hold U and R_g^2 after each recorded sweep and sdiag holds (S_xx, S_yy, S_zz), shape (n_sweeps, 3).
    """
    np.random.seed(seed) # replaced rng with np.random
    x = x.copy()
    n_beads = len(x)
    u = energy(x)
    energies = np.empty(n_sweeps)
    rg2 = np.empty(n_sweeps)
    sdiag = np.empty((n_sweeps, 3))
    n_accepted = 0
    mu = bias
    for sweep in range(n_sweeps + burnin):
        for _ in range(n_beads):
            i = np.random.randint(n_beads)
            delta = np.random.normal(0.0, step, 3)
            delta[0] += mu                       # mean shift mu, creates forward x bias
            r_new = x[i] + delta
            du = local_energy_at(x, i, r_new) - local_energy_at(x, i, x[i])   # no copy of the chain
            log_A = -du / T
            if hastings:
                log_A += log_hastings(delta[0], mu, step)   # Hastings factor to correct for forward x bias
            if log_A >= 0.0 or np.random.random() < np.exp(log_A): # replaced rng with np.random.random
                x[i] = r_new
                u += du
                if sweep >= burnin:
                    n_accepted += 1
        if sweep >= burnin:
            idx = sweep - burnin
            energies[idx] = u
            rg2[idx] = radius_of_gyration_sq(x)
            sdiag[idx] = gyration_diag(x)
    return energies, rg2, sdiag, n_accepted / (n_sweeps * n_beads), x

def metropolis_basic(x, T, n_sweeps, step, seed):
    """Starter-compatible wrapper: symmetric sampler, returns (energies, rg2, acceptance_fraction, final_x)."""
    energies, rg2, _, acceptance, x_final = metropolis(x, T, n_sweeps, step, seed)
    return energies, rg2, acceptance, x_final


# ---------------------------------------------------------------------------
# Scaling extension: step size rule and annealed starting configurations
# ---------------------------------------------------------------------------

def step_for(T):
    """Single-bead step scaled with sqrt(T) (the thermal bond width is sqrt(T/2k)); gives roughly
    20-50% acceptance for 0.4 <= T <= 4, N = 16."""
    return 0.2 * np.sqrt(T)

def anneal(x, temps, n_sweeps, seed):
    """Cool a chain through the temperatures in `temps` (e.g. [4, 2, 1, 0.7, 0.5, 0.4]), n_sweeps at each,
    and return the final configuration. A straight chain collapses very slowly at low T with single-bead moves;
    this gives a collapsed starting point. Reuses metropolis, so there is no new sampling code."""
    for k, T in enumerate(temps):
        x = metropolis(x, T, n_sweeps, step_for(T), seed + k)[4]
    return x


if __name__ == "__main__":
    # N = 2 equilibrates within a few sweeps.
    energies, rg2, sdiag, acceptance, _ = metropolis(
        straight_chain(2), T=1.0, n_sweeps=2000, step=0.1, seed=142 #added a seed call to work with new method
    )
    print(
        f"N = 2,  T = 1.0: acceptance {acceptance:.2f}, "
        f"sqrt<R_g^2> = {np.sqrt(rg2[500:].mean()):.3f}, <S> = {sdiag[500:].mean(axis=0)}"
    )

    # N = 16, started from a straight chain, is still relaxing after 2000 sweeps.
    energies, rg2, sdiag, acceptance, _ = metropolis(
        straight_chain(16), T=1.0, n_sweeps=2000, step=0.1, seed=142 #added a seed call to work with new method
    )
    drift = "  ".join(f"{energies[n - 1] / 16:+.2f}" for n in (1, 500, 1000, 2000))
    print(f"N = 16, T = 1.0: acceptance {acceptance:.2f}; U/N after 1, 500, 1000, 2000 sweeps: {drift}")
    print("No error bars, and the N = 16 chain has not equilibrated: both are part of the project.")
