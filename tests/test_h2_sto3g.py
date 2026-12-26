"""H2 in the STO-3G basis: the integrals, Hartree-Fock, full CI and the two-qubit Hamiltonian.

Everything here is classical arithmetic with NumPy and SciPy: integrals checked by numerical
quadrature, small matrices diagonalised, operator identities multiplied out. No circuit is built.
"""

import math

import numpy as np
import pytest

from qbitbridge.algorithms.chemistry import h2_sto3g as chem

EQUILIBRIUM = 0.735  # angstrom
BOND_LENGTHS = [0.3, 0.5, 0.735, 1.0, 1.5, 2.0, 2.5, 3.0]


def bohr(angstrom: float) -> float:
    return angstrom / chem.ANGSTROM_PER_BOHR


# --- quadrature helpers --------------------------------------------------------------------------
#
# The atoms lie on the z axis and every function is symmetric about it, so a volume integral is
# 2 pi times an integral over a half plane. Spherical coordinates about a chosen point keep the
# integrand smooth where a 1/r sits at that point.

_R_NODES, _R_WEIGHTS = np.polynomial.legendre.leggauss(240)
_MU_NODES, _MU_WEIGHTS = np.polynomial.legendre.leggauss(120)
_R_MAX = 22.0  # bohr; the widest Gaussian of the basis has fallen below 1e-30 by then


def integrate(function, origin: float, power_of_r: int = 2) -> float:
    """``integral of function(rho, z) r^power dr dmu 2 pi`` in spherical coordinates about ``z = origin``.

    ``power_of_r=2`` is a plain volume integral; ``power_of_r=1`` is the volume integral of
    ``function / r`` with ``r`` the distance from ``origin``.
    """
    r = 0.5 * _R_MAX * (_R_NODES + 1.0)
    weights_r = 0.5 * _R_MAX * _R_WEIGHTS
    radius, mu = np.meshgrid(r, _MU_NODES, indexing="ij")
    rho = radius * np.sqrt(1.0 - mu**2)
    z = origin + radius * mu
    values = function(rho, z) * radius**power_of_r
    return float(2.0 * math.pi * np.einsum("i,j,ij->", weights_r, _MU_WEIGHTS, values))


def atomic_function(centre: float):
    """The normalised STO-3G 1s function at ``z = centre``, and its gradient, on a grid."""
    exponents, coefficients = chem._contraction()

    def value(rho, z):
        distance_squared = rho**2 + (z - centre) ** 2
        return sum(c * np.exp(-a * distance_squared) for a, c in zip(exponents, coefficients))

    def gradient(rho, z):
        distance_squared = rho**2 + (z - centre) ** 2
        radial = sum(-2.0 * a * c * np.exp(-a * distance_squared) for a, c in zip(exponents, coefficients))
        return radial * rho, radial * (z - centre)

    return value, gradient


def product_potential(centre_k: float, centre_l: float):
    """The electrostatic potential of the charge cloud ``chi_k chi_l``, from the Boys function directly."""
    exponents, coefficients = chem._contraction()
    boys = np.vectorize(chem.boys_f0)

    def potential(rho, z):
        total = np.zeros_like(rho)
        for a, ca in zip(exponents, coefficients):
            for b, cb in zip(exponents, coefficients):
                p = a + b
                centre = (a * centre_k + b * centre_l) / p
                prefactor = math.exp(-a * b / p * (centre_k - centre_l) ** 2)
                total += ca * cb * 2.0 * math.pi / p * prefactor * boys(p * (rho**2 + (z - centre) ** 2))
        return total

    return potential


# --- constants and the basis set ---------------------------------------------------------------------


def test_the_bohr_radius_is_the_codata_value():
    constants = pytest.importorskip("scipy.constants")
    value, unit, _ = constants.physical_constants["Bohr radius"]
    assert unit == "m"
    # SciPy follows CODATA; successive adjustments have agreed to better than this
    assert chem.ANGSTROM_PER_BOHR == pytest.approx(value / constants.angstrom, rel=5e-9)
    assert bohr(chem.ANGSTROM_PER_BOHR) == 1.0


def test_the_basis_set_is_the_tabulated_sto_3g_hydrogen_function():
    # The STO-3G entry for hydrogen in the Basis Set Exchange (basissetexchange.org, "sto-3g", H), which
    # cites Hehre, Stewart and Pople (1969) and lists the exponents already scaled by 1.24 squared.
    exchange_exponents = (3.425250914, 0.6239137298, 0.1688554040)
    exchange_coefficients = (0.1543289673, 0.5353281423, 0.4446345422)
    scaled = [exponent * chem.HYDROGEN_ZETA**2 for exponent in chem.STO3G_1S_EXPONENTS]
    assert scaled == pytest.approx(exchange_exponents, rel=1e-5)
    assert chem.STO3G_1S_COEFFICIENTS == pytest.approx(exchange_coefficients, rel=1e-5)
    assert chem.HYDROGEN_ZETA == 1.24
    assert len(chem.STO3G_1S_EXPONENTS) == len(chem.STO3G_1S_COEFFICIENTS) == 3


def test_the_atomic_function_is_normalised():
    value, _ = atomic_function(0.0)
    assert integrate(lambda rho, z: value(rho, z) ** 2, 0.0) == pytest.approx(1.0, abs=1e-9)
    overlap = chem.ao_integrals(1.4)["overlap"]
    assert overlap[0, 0] == pytest.approx(1.0, abs=1e-12) and overlap[1, 1] == pytest.approx(1.0, abs=1e-12)


def test_one_hydrogen_atom_in_this_basis():
    # kinetic energy plus attraction to its own nucleus, for the one-centre function alone
    exponents, coefficients = chem._contraction()
    energy = sum(
        ca * cb * (chem._kinetic(a, b, 0.0) + chem._attraction(a, b, 0.0, 0.0, 0.0))
        for a, ca in zip(exponents, coefficients)
        for b, cb in zip(exponents, coefficients)
    )
    # The exact atom has -1/2 hartree and no trial function can go below that. Three Gaussians at the
    # molecular exponent stay within a tenth of it: two such atoms are what the molecule comes apart into.
    assert -0.5 < energy < -0.45
    assert 2.0 * energy == pytest.approx(-0.933, abs=0.01)


# --- the Boys function ---------------------------------------------------------------------------------


def test_boys_function_against_its_defining_integral():
    integrate_1d = pytest.importorskip("scipy.integrate").quad

    def integrand(x: float, t: float) -> float:
        return math.exp(-t * x * x)

    for t in (0.0, 1e-12, 1e-9, 1e-8, 2e-8, 1e-6, 1e-3, 0.1, 1.0, 7.5, 30.0, 400.0):
        reference, _ = integrate_1d(integrand, 0.0, 1.0, args=(t,), epsabs=1e-12, epsrel=1e-12)
        assert chem.boys_f0(t) == pytest.approx(reference, abs=1e-11), t


def test_boys_function_limits():
    assert chem.boys_f0(0.0) == 1.0
    # for large t the integral is the whole Gaussian: sqrt(pi / t) / 2
    assert chem.boys_f0(900.0) == pytest.approx(0.5 * math.sqrt(math.pi / 900.0), rel=1e-12)
    # no jump where the series takes over from the closed form
    assert chem.boys_f0(1e-8 * (1 - 1e-9)) == pytest.approx(chem.boys_f0(1e-8 * (1 + 1e-9)), abs=1e-15)
    values = [chem.boys_f0(t) for t in np.linspace(0.0, 20.0, 400)]
    assert all(later < earlier for earlier, later in zip(values, values[1:]))
    with pytest.raises(ValueError):
        chem.boys_f0(-1.0)


# --- the integrals, against numerical quadrature -----------------------------------------------------


@pytest.mark.parametrize("separation", [0.6, 1.4, 3.0])
def test_one_electron_integrals_against_quadrature(separation):
    ao = chem.ao_integrals(separation)
    centres = (0.0, separation)
    functions = [atomic_function(centre) for centre in centres]

    def product_of(first, second):
        return lambda rho, z: first[0](rho, z) * second[0](rho, z)

    def half_gradient_product_of(first, second):
        def half_gradient_product(rho, z):
            (rho_1, z_1), (rho_2, z_2) = first[1](rho, z), second[1](rho, z)
            return 0.5 * (rho_1 * rho_2 + z_1 * z_2)

        return half_gradient_product

    for i in range(2):
        for j in range(2):
            product = product_of(functions[i], functions[j])
            half_gradient_product = half_gradient_product_of(functions[i], functions[j])
            assert integrate(product, centres[i]) == pytest.approx(ao["overlap"][i, j], abs=1e-8)
            # <i| -1/2 laplacian |j> = 1/2 <grad i . grad j>
            assert integrate(half_gradient_product, centres[i]) == pytest.approx(ao["kinetic"][i, j], abs=1e-8)
            # the attraction to each nucleus, in coordinates about that nucleus so that 1/r is harmless
            attraction = -sum(integrate(product, nucleus, power_of_r=1) for nucleus in centres)
            assert attraction == pytest.approx(ao["attraction"][i, j], abs=1e-7)


@pytest.mark.parametrize("indices", [(0, 0, 0, 0), (0, 0, 1, 1), (0, 1, 0, 1), (0, 0, 0, 1)])
def test_two_electron_integrals_against_quadrature(indices):
    # (ij|kl) is the charge cloud ij sitting in the potential of the charge cloud kl
    separation = 1.4
    centres = (0.0, separation)
    i, j, k, m = indices
    (value_i, _), (value_j, _) = atomic_function(centres[i]), atomic_function(centres[j])
    potential = product_potential(centres[k], centres[m])
    reference = integrate(lambda rho, z: value_i(rho, z) * value_j(rho, z) * potential(rho, z), centres[i])
    assert reference == pytest.approx(chem.ao_integrals(separation)["repulsion"][indices], abs=1e-7)


def test_repulsion_of_one_gaussian_with_itself():
    # four equal normalised Gaussians on one centre repel by 2 sqrt(a / pi)
    for exponent in (0.2, 1.0, 3.4):
        norm = (2.0 * exponent / math.pi) ** 0.75
        value = norm**4 * chem._repulsion((exponent,) * 4, (0.0,) * 4)
        assert value == pytest.approx(2.0 * math.sqrt(exponent / math.pi), rel=1e-12)


def test_far_apart_the_atoms_see_each_other_as_point_charges():
    separation = 40.0
    ao = chem.ao_integrals(separation)
    assert ao["repulsion"][0, 0, 1, 1] == pytest.approx(1.0 / separation, rel=1e-10)
    # the electron on atom 0 is attracted to its own nucleus as in the atom, and to the far one as a point
    exponents, coefficients = chem._contraction()
    own = sum(
        ca * cb * chem._attraction(a, b, 0.0, 0.0, 0.0)
        for a, ca in zip(exponents, coefficients)
        for b, cb in zip(exponents, coefficients)
    )
    assert ao["attraction"][0, 0] - own == pytest.approx(-1.0 / separation, rel=1e-10)
    assert abs(ao["overlap"][0, 1]) < 1e-30


def test_integral_symmetries():
    ao = chem.ao_integrals(1.7)
    for name in ("overlap", "kinetic", "attraction"):
        matrix = ao[name]
        assert matrix == pytest.approx(matrix.T, abs=1e-14)
        # the two atoms are alike
        assert matrix[0, 0] == pytest.approx(matrix[1, 1], abs=1e-12)
    g = ao["repulsion"]
    assert g == pytest.approx(g.transpose(1, 0, 2, 3), abs=1e-14)  # (ij|kl) = (ji|kl)
    assert g == pytest.approx(g.transpose(0, 1, 3, 2), abs=1e-14)  # (ij|kl) = (ij|lk)
    assert g == pytest.approx(g.transpose(2, 3, 0, 1), abs=1e-14)  # (ij|kl) = (kl|ij)
    swapped = g[::-1, ::-1, ::-1, ::-1]  # exchange the atoms
    assert g == pytest.approx(swapped, abs=1e-12)
    # a charge cloud repels itself, and Schwarz bounds everything else
    assert g[0, 0, 0, 0] > g[0, 0, 1, 1] > g[0, 1, 0, 1] > 0
    assert g[0, 0, 0, 1] ** 2 <= g[0, 0, 0, 0] * g[0, 1, 0, 1] + 1e-15


def test_overlap_falls_from_one_to_zero_with_distance():
    overlaps = [chem.ao_integrals(separation)["overlap"][0, 1] for separation in (1e-3, 0.5, 1.4, 3.0, 6.0, 12.0)]
    assert overlaps[0] == pytest.approx(1.0, abs=1e-5)
    assert all(later < earlier for earlier, later in zip(overlaps, overlaps[1:]))
    assert 0 < overlaps[-1] < 1e-5


def test_bad_separations_are_refused():
    for separation in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="must be apart"):
            chem.ao_integrals(separation)
    for bond_length in (0.0, -0.7, math.nan):
        with pytest.raises(ValueError, match="bond length must be positive"):
            chem.h2_hamiltonian(bond_length)


# --- molecular orbitals and Hartree-Fock -------------------------------------------------------------


@pytest.mark.parametrize("bond_length", BOND_LENGTHS)
def test_the_symmetry_orbitals_solve_the_hartree_fock_equations(bond_length):
    # Build the Fock matrix for two electrons in the bonding orbital and check that the bonding and
    # the antibonding combination are its eigenvectors: nothing is left for an iteration to change.
    separation = bohr(bond_length)
    ao = chem.ao_integrals(separation)
    s = ao["overlap"][0, 1]
    bonding = np.array([1.0, 1.0]) / math.sqrt(2.0 * (1.0 + s))
    antibonding = np.array([1.0, -1.0]) / math.sqrt(2.0 * (1.0 - s))
    orbitals = np.column_stack([bonding, antibonding])
    assert orbitals.T @ ao["overlap"] @ orbitals == pytest.approx(np.eye(2), abs=1e-12)

    density = 2.0 * np.outer(bonding, bonding)
    g = ao["repulsion"]
    fock = (
        ao["kinetic"]
        + ao["attraction"]
        + np.einsum("ls,mnls->mn", density, g)
        - 0.5 * np.einsum("ls,mlns->mn", density, g)
    )
    in_orbitals = orbitals.T @ fock @ orbitals
    assert in_orbitals[0, 1] == pytest.approx(0.0, abs=1e-12)
    assert in_orbitals[0, 0] < in_orbitals[1, 1]  # the bonding orbital is the occupied one

    one_body, two_body = chem.mo_integrals(separation)
    assert one_body[0, 1] == pytest.approx(0.0, abs=1e-12)
    # the orbital energies in terms of the orbital integrals
    assert in_orbitals[0, 0] == pytest.approx(one_body[0, 0] + two_body[0, 0, 0, 0], abs=1e-12)
    assert in_orbitals[1, 1] == pytest.approx(
        one_body[1, 1] + 2.0 * two_body[0, 0, 1, 1] - two_body[0, 1, 0, 1], abs=1e-12
    )
    # the Hartree-Fock energy two ways: from the density, and from the orbital integrals
    electronic = 0.5 * float(np.sum(density * (ao["kinetic"] + ao["attraction"] + fock)))
    assert electronic == pytest.approx(chem.hartree_fock_energy(one_body, two_body), abs=1e-12)


def test_orbital_integrals_vanish_where_symmetry_says_so():
    _, two_body = chem.mo_integrals(bohr(EQUILIBRIUM))
    for p in range(2):
        for q in range(2):
            for r in range(2):
                for s in range(2):
                    if (p + q + r + s) % 2:  # an odd number of antibonding orbitals
                        assert two_body[p, q, r, s] == pytest.approx(0.0, abs=1e-12)
    assert two_body[0, 1, 0, 1] > 0


# --- the energies the literature knows -----------------------------------------------------------------


def test_energies_at_the_equilibrium_bond_length():
    problem = chem.h2_hamiltonian(EQUILIBRIUM)
    assert -1.1180 <= problem.hartree_fock_energy <= -1.1160
    assert -1.1380 <= problem.exact_energy <= -1.1365
    assert problem.exact_energy < problem.hartree_fock_energy
    assert problem.bond_length == EQUILIBRIUM
    assert problem.nuclear_repulsion == pytest.approx(chem.ANGSTROM_PER_BOHR / EQUILIBRIUM, rel=1e-14)


def test_the_exact_curve_has_its_minimum_near_the_known_bond_length():
    lengths = [round(0.60 + 0.005 * step, 3) for step in range(61)]  # 0.60 .. 0.90 angstrom
    energies = [chem.h2_hamiltonian(length).exact_energy for length in lengths]
    lowest = lengths[int(np.argmin(energies))]
    assert 0.70 < lowest < 0.78
    assert min(energies) < energies[0] and min(energies) < energies[-1]
    # the Hartree-Fock curve has its minimum a little further in
    hartree_fock = [chem.h2_hamiltonian(length).hartree_fock_energy for length in lengths]
    assert 0.68 < lengths[int(np.argmin(hartree_fock))] <= lowest


def test_the_molecule_comes_apart_into_two_atoms():
    exponents, coefficients = chem._contraction()
    atom = sum(
        ca * cb * (chem._kinetic(a, b, 0.0) + chem._attraction(a, b, 0.0, 0.0, 0.0))
        for a, ca in zip(exponents, coefficients)
        for b, cb in zip(exponents, coefficients)
    )
    stretched = chem.h2_hamiltonian(3.0)
    assert stretched.exact_energy == pytest.approx(-0.933, abs=0.01)
    assert stretched.exact_energy == pytest.approx(2.0 * atom, abs=1e-3)
    # restricted Hartree-Fock cannot separate the electrons and stays far above
    assert stretched.hartree_fock_energy > stretched.exact_energy + 0.2
    # and further out the exact energy is that of the two atoms
    assert chem.h2_hamiltonian(8.0).exact_energy == pytest.approx(2.0 * atom, abs=1e-6)


def test_the_exact_energy_is_never_above_hartree_fock_and_the_gap_grows_with_distance():
    gaps = []
    for bond_length in BOND_LENGTHS:
        problem = chem.h2_hamiltonian(bond_length)
        gaps.append(problem.hartree_fock_energy - problem.exact_energy)
    assert all(gap > 0 for gap in gaps)
    assert all(later > earlier for earlier, later in zip(gaps, gaps[1:]))


def test_the_curves_are_continuous():
    lengths = np.linspace(0.3, 3.0, 271)  # every 0.01 angstrom
    problems = [chem.h2_hamiltonian(float(length)) for length in lengths]
    for values in (
        [problem.exact_energy for problem in problems],
        [problem.hartree_fock_energy for problem in problems],
        [problem.paulis["XX"] for problem in problems],
        [problem.paulis["IZ"] for problem in problems],
    ):
        steps = np.diff(values)
        # no jump: neighbouring points differ by little, and neighbouring slopes by much less
        assert np.max(np.abs(steps)) < 0.05
        assert np.max(np.abs(np.diff(steps))) < 0.005


# --- the qubit Hamiltonian -------------------------------------------------------------------------


@pytest.mark.parametrize("bond_length", BOND_LENGTHS)
def test_diagonalising_the_qubit_hamiltonian_gives_full_ci(bond_length):
    separation = bohr(bond_length)
    one_body, two_body = chem.mo_integrals(separation)
    nuclear = 1.0 / separation
    problem = chem.h2_hamiltonian(bond_length)

    assert problem.exact_energy == pytest.approx(chem.full_ci_energy(one_body, two_body, nuclear), abs=1e-9)
    assert chem.ground_state_energy(problem.paulis) == problem.exact_energy
    assert problem.hartree_fock_energy == pytest.approx(chem.hartree_fock_energy(one_body, two_body, nuclear), abs=0)

    # all four states of one spin-up and one spin-down electron, not just the lowest: the two
    # closed-shell singlets that full CI mixes, the triplet and the open-shell singlet
    closed_shell = np.linalg.eigvalsh(
        np.array(
            [
                [2 * one_body[0, 0] + two_body[0, 0, 0, 0], two_body[0, 1, 0, 1]],
                [two_body[0, 1, 0, 1], 2 * one_body[1, 1] + two_body[1, 1, 1, 1]],
            ]
        )
    )
    open_shell = one_body[0, 0] + one_body[1, 1] + two_body[0, 0, 1, 1]
    expected = sorted([*closed_shell, open_shell - two_body[0, 1, 0, 1], open_shell + two_body[0, 1, 0, 1]])
    spectrum = np.linalg.eigvalsh(chem.pauli_matrix(problem.paulis))
    assert spectrum == pytest.approx(np.array(expected) + nuclear, abs=1e-9)


@pytest.mark.parametrize("bond_length", BOND_LENGTHS)
def test_the_hamiltonian_is_hermitian_and_real(bond_length):
    problem = chem.h2_hamiltonian(bond_length)
    matrix = chem.pauli_matrix(problem.paulis)
    assert matrix.shape == (4, 4)
    assert matrix == pytest.approx(matrix.conj().T, abs=1e-15)
    assert np.max(np.abs(matrix.imag)) == 0.0
    assert all(isinstance(coefficient, float) for coefficient in problem.paulis.values())


@pytest.mark.parametrize("bond_length", BOND_LENGTHS)
def test_the_pauli_terms(bond_length):
    separation = bohr(bond_length)
    _, two_body = chem.mo_integrals(separation)
    problem = chem.h2_hamiltonian(bond_length)
    paulis = problem.paulis

    assert sorted(paulis) == ["II", "IZ", "XX", "ZI", "ZZ"]
    assert all(len(label) == chem.NUM_QUBITS for label in paulis)
    # the two qubits are the two spins of the bonding orbital, one of them counted the other way round
    assert paulis["IZ"] == pytest.approx(-paulis["ZI"], abs=1e-12)
    assert paulis["IZ"] > 0
    # the only term that moves electrons is the exchange integral between the two orbitals
    assert paulis["XX"] == pytest.approx(two_body[0, 1, 0, 1], abs=1e-12)


@pytest.mark.parametrize("bond_length", BOND_LENGTHS)
def test_the_identity_term_includes_the_nuclear_repulsion(bond_length):
    separation = bohr(bond_length)
    one_body, two_body = chem.mo_integrals(separation)
    problem = chem.h2_hamiltonian(bond_length)
    electronic = chem.qubit_hamiltonian(one_body, two_body)

    assert problem.nuclear_repulsion == pytest.approx(1.0 / separation, rel=1e-14)
    assert problem.paulis["II"] - electronic["II"] == pytest.approx(problem.nuclear_repulsion, abs=1e-12)
    for label in ("IZ", "ZI", "ZZ", "XX"):
        assert problem.paulis[label] == pytest.approx(electronic[label], abs=1e-14)
    # the identity coefficient is the mean of the spectrum
    assert np.trace(chem.pauli_matrix(problem.paulis)).real / 4 == pytest.approx(problem.paulis["II"], abs=1e-12)
    # so an expectation value of the sum is a total energy: the electronic one alone is lower by 1/R
    assert chem.ground_state_energy(electronic) == pytest.approx(
        problem.exact_energy - problem.nuclear_repulsion, abs=1e-12
    )


@pytest.mark.parametrize("bond_length", BOND_LENGTHS)
def test_the_basis_states_are_the_configurations_the_module_says(bond_length):
    separation = bohr(bond_length)
    one_body, two_body = chem.mo_integrals(separation)
    problem = chem.h2_hamiltonian(bond_length)
    matrix = chem.pauli_matrix(problem.paulis).real
    hartree_fock, doubly_excited = int(chem.HARTREE_FOCK_STATE, 2), int(chem.DOUBLY_EXCITED_STATE, 2)

    assert (chem.HARTREE_FOCK_STATE, chem.DOUBLY_EXCITED_STATE) == ("01", "10")
    assert matrix[hartree_fock, hartree_fock] == pytest.approx(problem.hartree_fock_energy, abs=1e-12)
    assert matrix[doubly_excited, doubly_excited] == pytest.approx(
        2 * one_body[1, 1] + two_body[1, 1, 1, 1] + problem.nuclear_repulsion, abs=1e-12
    )
    assert matrix[hartree_fock, doubly_excited] == pytest.approx(two_body[0, 1, 0, 1], abs=1e-12)
    # the ground state lives on those two states only, with opposite signs
    _, vectors = np.linalg.eigh(matrix)
    ground = vectors[:, 0]
    assert abs(ground[0b00]) < 1e-9 and abs(ground[0b11]) < 1e-9
    assert ground[hartree_fock] * ground[doubly_excited] < 0
    assert abs(ground[hartree_fock]) > abs(ground[doubly_excited])
    # read the wrong way round, "10" would be the Hartree-Fock state; its energy is higher at every distance
    assert matrix[doubly_excited, doubly_excited] > problem.hartree_fock_energy + 0.04


def test_pauli_matrix_puts_the_rightmost_character_on_qubit_zero():
    # rows and columns in the order 00, 01, 10, 11
    assert np.diag(chem.pauli_matrix({"IZ": 1.0})).real.tolist() == [1, -1, 1, -1]
    assert np.diag(chem.pauli_matrix({"ZI": 1.0})).real.tolist() == [1, 1, -1, -1]
    flip_qubit_0 = chem.pauli_matrix({"IX": 1.0}).real
    assert flip_qubit_0[0b01, 0b00] == 1 and flip_qubit_0[0b11, 0b10] == 1 and flip_qubit_0[0b10, 0b00] == 0
    assert chem.pauli_matrix({"XY": 1.0}) == pytest.approx(
        np.kron(np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]))
    )
    assert chem.ground_state_energy({"II": 0.25, "ZZ": -1.0, "XX": 0.5}) == pytest.approx(-1.25)


def test_a_wrong_mapping_would_be_caught(monkeypatch):
    monkeypatch.setattr(chem, "full_ci_energy", lambda one_body, two_body, nuclear=0.0: -1.0)
    with pytest.raises(ArithmeticError, match="differs from full configuration interaction"):
        chem.h2_hamiltonian(EQUILIBRIUM)
    monkeypatch.undo()
    monkeypatch.setattr(chem, "hartree_fock_energy", lambda one_body, two_body, nuclear=0.0: -1.0)
    with pytest.raises(ArithmeticError, match="not the Hartree-Fock energy"):
        chem.h2_hamiltonian(EQUILIBRIUM)


# --- the operator algebra behind the mapping -----------------------------------------------------------


def clean(operator) -> dict:
    return {label: coefficient for label, coefficient in operator.items() if abs(coefficient) > 1e-12}


def anticommutator(left, right) -> dict:
    total: dict = {}
    chem._add(total, chem._multiply(left, right))
    chem._add(total, chem._multiply(right, left))
    return clean(total)


def test_pauli_products():
    assert chem._multiply({"X": 1}, {"Y": 1}) == {"Z": 1j}
    assert chem._multiply({"Y": 1}, {"X": 1}) == {"Z": -1j}
    assert chem._multiply({"Z": 1}, {"X": 1}) == {"Y": 1j}
    assert chem._multiply({"Y": 1}, {"Z": 1}) == {"X": 1j}
    assert chem._multiply({"XZ": 2}, {"XZ": 3}) == {"II": 6}
    assert chem._multiply({"XI": 1, "IZ": 1}, {"XI": 1, "IZ": -1}) == {"II": 0, "XZ": 0}
    # the table agrees with the matrices, for every pair
    for left in "IXYZ":
        for right in "IXYZ":
            ((label, phase),) = chem._multiply({left: 1}, {right: 1}).items()
            product = chem._PAULI_MATRICES[left] @ chem._PAULI_MATRICES[right]
            assert product == pytest.approx(phase * chem._PAULI_MATRICES[label])


def test_label_puts_qubit_zero_on_the_right():
    assert chem._label(4, {0: "X"}) == "IIIX"
    assert chem._label(4, {3: "Z", 1: "Y"}) == "ZIYI"


@pytest.mark.parametrize("num_modes", [2, 4])
def test_parity_ladder_operators_obey_the_fermionic_rules(num_modes):
    creators, annihilators = chem._parity_ladder_operators(num_modes)
    identity = "I" * num_modes
    for i in range(num_modes):
        for j in range(num_modes):
            assert anticommutator(annihilators[i], annihilators[j]) == {}
            assert anticommutator(creators[i], creators[j]) == {}
            expected = {identity: 1} if i == j else {}
            assert anticommutator(annihilators[i], creators[j]) == pytest.approx(expected)


def test_parity_number_operators_read_neighbouring_qubits():
    creators, annihilators = chem._parity_ladder_operators(4)
    # mode 0 is occupied when qubit 0 is 1; mode j > 0 when qubits j - 1 and j differ
    assert clean(chem._multiply(creators[0], annihilators[0])) == pytest.approx({"IIII": 0.5, "IIIZ": -0.5})
    assert clean(chem._multiply(creators[2], annihilators[2])) == pytest.approx({"IIII": 0.5, "IZZI": -0.5})
    # so the electrons up to and including mode j are counted, modulo 2, by qubit j alone
    parity = {"IIII": 1.0}
    for mode in range(2):
        number = clean(chem._multiply(creators[mode], annihilators[mode]))
        sign = {label: -2 * coefficient for label, coefficient in number.items()}
        sign["IIII"] = sign.get("IIII", 0) + 1  # 1 - 2 n
        parity = clean(chem._multiply(parity, sign))
    assert parity == pytest.approx({"IIZI": 1.0})


def test_removing_a_qubit_needs_a_conserved_quantity():
    values = {1: -1, 3: +1}
    # Z on a removed qubit becomes its value; the qubits that stay keep their order
    assert chem._fix_qubits({"ZIIX": 1.0}, values) == {"IX": 1.0}  # Z on qubit 3 -> +1
    assert chem._fix_qubits({"IIZX": 1.0}, values) == {"IX": -1.0}  # Z on qubit 1 -> -1
    assert chem._fix_qubits({"ZYZX": 1.0}, values) == {"YX": -1.0}  # qubit 2 becomes qubit 1
    assert chem._fix_qubits({"ZIZX": 1.0, "IIIX": 0.5, "ZIII": 0.25}, values) == {"IX": -0.5, "II": 0.25}
    assert chem._fix_qubits({"IZIZ": 2.0}, {2: -1}) == {"IIZ": -2.0}
    with pytest.raises(ValueError, match="does not conserve the quantity held by qubit 1"):
        chem._fix_qubits({"IIXI": 1.0}, values)


def test_a_one_body_hamiltonian_maps_to_its_orbital_energies():
    # no repulsion: the energy of a basis state is the sum of the energies of its occupied orbitals
    one_body = np.diag([-1.0, 0.5])
    hamiltonian = chem.qubit_hamiltonian(one_body, np.zeros((2, 2, 2, 2)), constant=0.25)
    matrix = chem.pauli_matrix(hamiltonian).real
    assert matrix == pytest.approx(np.diag(np.diag(matrix)))
    energies = {format(index, "02b"): matrix[index, index] - 0.25 for index in range(4)}
    # qubit 0 is 1 when the spin-up electron is in orbital 0; qubit 1 is 0 when the spin-down one is
    assert energies == pytest.approx({"01": -2.0, "10": 1.0, "00": -0.5, "11": -0.5})
