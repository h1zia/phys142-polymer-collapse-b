import numpy as np
from numba import njit
import matplotlib.pyplot as plt
import scipy.integrate as int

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
def metropolis(x, T, n_sweeps, step,seed): #replaced rng with seed
    """Single-bead Metropolis sampling at temperature T.

    One sweep is N attempted moves. Each move picks a bead uniformly at random
    and displaces it by a Gaussian with standard deviation `step` in each
    direction. This proposal is symmetric, q(x'|x) = q(x|x'), so a move is
    accepted with probability min(1, exp(-dU/T)).

    The state is recorded after every sweep. A rejected move leaves the chain
    where it is, and that repeated state is a legitimate sample: it is recorded
    like any other. Keeping only accepted states would bias every average.

    Returns (energies, rg2, acceptance_fraction, final_x), where energies and
    rg2 hold U and R_g^2 after each sweep.
    """
    np.random.seed(seed) # replaced rng with np.random
    x = x.copy()
    n_beads = len(x)
    u = energy(x)
    energies = np.empty(n_sweeps)
    rg2 = np.empty(n_sweeps)
    d = np.empty(n_sweeps)
    n_accepted = 0
    for sweep in range(n_sweeps):
        for _ in range(n_beads):
            i = np.random.randint(n_beads)
            u_old_loc = local_energy(x, i)
            x_new = x.copy()
            x_new[i] += np.random.normal(0.0, step, size=3) # replaced rng.normal with np.random.normal
            u_new_loc = local_energy(x_new, i)
            du = u_new_loc - u_old_loc
            if du <= 0.0 or np.random.random() < np.exp(-du / T): # replaced rng with np.random.random
                x = x_new
                u += du
                n_accepted += 1
            d[sweep] = np.linalg.norm(x[i] - x[i-1])
        energies[sweep] = u
        rg2[sweep] = radius_of_gyration_sq(x)
    return energies, rg2, n_accepted / (n_sweeps * n_beads), x, d


if __name__ == "__main__":
    # N = 2 equilibrates within a few sweeps.
    energies, rg2, acceptance, _, d = metropolis(
        straight_chain(2), T=1.0, n_sweeps=2000, step=0.1, seed=142 #added a seed call to work with new method
    )
    def boltzmann_distribution(d, T=1.0, k=K_BOND, r0=R0):
            """Probability distribution of bond length d at temperature T."""
            u = k * (d - r0) ** 2
            return d**2 * np.exp(-u / T)
    def d_integrated_over_b(d, T=1.0, k=K_BOND, r0=R0):
            """Probability distribution of bond length d at temperature T."""
            u = k * (d - r0) ** 2
            return d**3 * np.exp(-u / T)
    
    dquad = int.quad(d_integrated_over_b, 0, 10/np.sqrt(K_BOND))[0] / int.quad(boltzmann_distribution, 0, 10/np.sqrt(K_BOND))[0]
    dquaderror = int.quad(d_integrated_over_b, 0, 10/np.sqrt(K_BOND))[1] / int.quad(boltzmann_distribution, 0, 10/np.sqrt(K_BOND))[0]
    print(
        f"N = 2,  T = 1.0: acceptance {acceptance:.2f}, "
        f"sqrt<R_g^2> = {np.sqrt(rg2[500:].mean()):.3f}, "
        f"d = {np.sqrt(d[500:].mean()):.3f}, "
        f"dquad = {dquad:.3f} with error {dquaderror:.3f}"
    )
    
    fig, ax = plt.subplots()
    bond_length = np.linspace(0, 2, 100)
    ax.plot(bond_length, boltzmann_distribution(bond_length), label=r"$\pi(d) \propto d^2 e^{-k(d-r_0)^2/T}$")
    ax.set(title="Bond length Boltzmann distribution",xlabel="$d$",ylabel=r"$\pi(d)$")
    ax.legend()
    plt.show()
    fig, ax = plt.subplots()
    ax.plot(np.arange(2000), d, label=r"Mean bond length $\langle d \rangle$ from MCMC")
    ax.set(title="MCMC ",xlabel="Sweeps",ylabel=r"$\pi(d)$")
    ax.legend()
    plt.show()