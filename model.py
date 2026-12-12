import numpy as np
from numba import njit

K_BOND = 50.0
R0 = 1.0


def straight_chain(n_beads):
    """Return an (N, 3) array: row i contains bead i's x, y, z coordinates."""
    x = np.zeros((n_beads, 3))
    x[:, 0] = R0 * np.arange(n_beads)
    return x


@njit(cache=True)
def pair_lj(distance_squared):
    """Lennard-Jones energy 4(r^-12 - r^-6), with epsilon = sigma = 1."""
    if distance_squared <= 1e-24:
        return np.inf 
    inv_r6 = 1.0 / distance_squared**3
    return 4.0 * (inv_r6**2 - inv_r6)


@njit(cache=True)
def energy(x):
    """Total potential energy: harmonic bonds plus nonbonded LJ pairs."""
    u = 0.0
    for i in range(len(x) - 1):
        displacement = x[i + 1] - x[i]
        distance = np.sqrt(np.sum(displacement**2))
        u += K_BOND * (distance - R0)**2
    for i in range(len(x)):
        for j in range(i + 2, len(x)):
            u += pair_lj(np.sum((x[i] - x[j])**2))
    return u


@njit(cache=True)
def local_energy(x, i):
    """All terms that can change if bead i moves; evaluating this costs O(N)."""
    u = 0.0
    for j in range(len(x)):
        if j == i:
            continue
        r2 = np.sum((x[i] - x[j])**2)
        if abs(i - j) == 1:
            u += K_BOND * (np.sqrt(r2) - R0)**2
        else:
            u += pair_lj(r2)
    return u


@njit(cache=True)
def radius_of_gyration_sq(x):
    """Mean squared distance of the beads from their center of mass."""
    center = np.zeros(3)
    for i in range(len(x)):
        center += x[i]
    center /= len(x)
    total = 0.0
    for i in range(len(x)):
        total += np.sum((x[i] - center)**2)
    return total / len(x)


@njit(cache=True)
def metropolis(x, T, n_sweeps, step, seed):
    """Return U, Rg^2, accepted/attempted, and the final configuration.

    One sweep = N random bead proposals, with replacement. The Gaussian
    proposal is symmetric, so acceptance is min(1, exp(-delta_U / T)).
    Recording after EVERY sweep includes repeated states after rejection.
    """
    np.random.seed(seed)
    x = x.copy()  # Do not alter the caller's starting configuration.
    n = len(x)
    u = energy(x)
    energies = np.empty(n_sweeps)
    rg2 = np.empty(n_sweeps)
    accepted = 0
    for sweep in range(n_sweeps):
        for attempt in range(n):
            i = np.random.randint(n)
            old_position = x[i].copy()
            old_local = local_energy(x, i)
            x[i] += np.random.normal(0.0, step, size=3)
            delta_u = local_energy(x, i) - old_local
            if delta_u <= 0.0 or np.random.random() < np.exp(-delta_u / T):
                u += delta_u
                accepted += 1
            else:
                x[i] = old_position 
        if (sweep + 1) % 1000 == 0:
            for coordinate in range(3):
                x[:, coordinate] -= np.mean(x[:, coordinate])
            u = energy(x)
        energies[sweep] = u
        rg2[sweep] = radius_of_gyration_sq(x)
    return energies, rg2, accepted / (n * n_sweeps), x
