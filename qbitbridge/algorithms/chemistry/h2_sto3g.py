"""Molecular hydrogen in the STO-3G basis, from first principles, as a two-qubit Hamiltonian.

:func:`h2_hamiltonian` goes from a bond length to a sum of Pauli strings in six steps, each of
which is a function of this module:

1. **Basis.** One 1s function on each atom, each a fixed combination of three Gaussians
   (:data:`STO3G_1S_EXPONENTS`, :data:`STO3G_1S_COEFFICIENTS`, :data:`HYDROGEN_ZETA`).
2. **Integrals** over those two functions, analytically (:func:`ao_integrals`): overlap, kinetic
   energy, attraction to the two nuclei, and electron repulsion. For s-type Gaussians all four are
   closed formulas; the last two need the Boys function :func:`boys_f0`.
3. **Hartree-Fock.** The molecule has a mirror plane between the atoms and the two basis functions
   are images of each other, so the Fock operator commutes with the mirror whatever the electron
   density is. Its eigenfunctions are therefore the symmetric and the antisymmetric combination of
   the two basis functions, the bonding orbital and the antibonding orbital: restricted Hartree-Fock
   is solved by symmetry and no self-consistent iteration is needed (:func:`mo_integrals`).
4. **Second quantisation.** With four spin orbitals (bonding and antibonding, spin up and down) the
   electronic Hamiltonian is ``sum h[p,q] a+_p a_q + 1/2 sum (pq|rs) a+_p a+_r a_s a_q``.
5. **Qubits.** The parity mapping turns that into Pauli strings on four qubits. Two of those qubits
   hold conserved quantities (the number of spin-up electrons and the total number of electrons,
   both modulo 2), so they are replaced by their known values: the two-qubit reduction
   (:func:`qubit_hamiltonian`).
6. **Check.** The lowest eigenvalue of the resulting 4x4 matrix must equal the full
   configuration-interaction energy computed directly from the orbital integrals
   (:func:`full_ci_energy`); :func:`h2_hamiltonian` refuses to return a Hamiltonian for which the
   two differ.

Everything is in Hartree atomic units except the bond length, which is given in angstrom.

Pauli strings and basis states are written like bitstrings everywhere else in this package: the
rightmost character belongs to qubit 0. Qubit 0 is 1 when the spin-up bonding orbital is occupied,
and qubit 1 is 0 when the spin-down bonding orbital is occupied, so the Hartree-Fock state is
``"01"`` and the doubly excited configuration is ``"10"``.

This module needs NumPy only: no Qiskit, no Prefect, no simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import numpy as np

__all__ = [
    "ANGSTROM_PER_BOHR",
    "DOUBLY_EXCITED_STATE",
    "HARTREE_FOCK_STATE",
    "HYDROGEN_ZETA",
    "NUM_QUBITS",
    "STO3G_1S_COEFFICIENTS",
    "STO3G_1S_EXPONENTS",
    "H2Hamiltonian",
    "ao_integrals",
    "boys_f0",
    "full_ci_energy",
    "ground_state_energy",
    "h2_hamiltonian",
    "hartree_fock_energy",
    "mo_integrals",
    "pauli_matrix",
    "qubit_hamiltonian",
]

# The Bohr radius in angstrom: the 2022 CODATA recommended value, 5.291 772 105 44(82) e-11 m, as
# published by NIST (https://physics.nist.gov/cgi-bin/cuu/Value?bohrrada0) and tabulated by
# scipy.constants under "Bohr radius".
ANGSTROM_PER_BOHR = 0.529177210544

# The least-squares fit of three Gaussians to a 1s Slater orbital of exponent 1, the "STO-3G" 1s
# function: exponents, and coefficients of the normalised Gaussians. From W. J. Hehre, R. F. Stewart
# and J. A. Pople, "Self-consistent molecular-orbital methods. I. Use of Gaussian expansions of
# Slater-type atomic orbitals", J. Chem. Phys. 51, 2657 (1969).
STO3G_1S_EXPONENTS: tuple[float, ...] = (2.22766, 0.405771, 0.109818)
STO3G_1S_COEFFICIENTS: tuple[float, ...] = (0.154329, 0.535328, 0.444635)

# The Slater exponent the same paper adopts for hydrogen in a molecule. A Slater orbital of exponent
# zeta is the exponent-1 orbital with its lengths divided by zeta, so the Gaussian exponents above
# are multiplied by zeta squared.
HYDROGEN_ZETA = 1.24

NUM_QUBITS = 2

# Both bonding spin orbitals occupied, and both antibonding ones; the rightmost character is qubit 0.
HARTREE_FOCK_STATE = "01"
DOUBLY_EXCITED_STATE = "10"

# Coefficients smaller than this are rounding noise of the operator algebra, not terms.
_NEGLIGIBLE = 1e-12

# How closely the qubit Hamiltonian must reproduce full configuration interaction, in hartree.
_MAPPING_TOLERANCE = 1e-9


# --- integrals over s-type Gaussians ---------------------------------------------------------------
#
# The formulas are those of S. F. Boys, Proc. R. Soc. A 200, 542 (1950), as collected for 1s Gaussians
# in appendix A of A. Szabo and N. S. Ostlund, "Modern Quantum Chemistry". A primitive is
# exp(-a |r - A|^2), not normalised; the two atoms lie on a line, so a position is one number.


def boys_f0(t: float) -> float:
    """The Boys function of order zero, ``F0(t) = integral over [0, 1] of exp(-t x^2) dx``.

    In closed form ``F0(t) = sqrt(pi / t) erf(sqrt(t)) / 2``, and ``F0(0) = 1``.
    """
    if t < 0:
        raise ValueError(f"the Boys function is defined for t >= 0; got {t}")
    if t < 1e-8:
        # the series 1 - t/3 + t^2/10 - ...; the next term is below 1e-17 here
        return 1.0 - t / 3.0
    root = math.sqrt(t)
    return 0.5 * math.sqrt(math.pi) * math.erf(root) / root


def _overlap(a: float, b: float, ab: float) -> float:
    """``<A|B>`` for primitives with exponents ``a`` and ``b`` whose centres are ``ab`` apart."""
    p = a + b
    return (math.pi / p) ** 1.5 * math.exp(-a * b / p * ab**2)


def _kinetic(a: float, b: float, ab: float) -> float:
    """``<A| -1/2 laplacian |B>``."""
    p = a + b
    reduced = a * b / p
    return reduced * (3.0 - 2.0 * reduced * ab**2) * _overlap(a, b, ab)


def _attraction(a: float, b: float, centre_a: float, centre_b: float, nucleus: float) -> float:
    """``<A| -1/|r - C| |B>`` for a nucleus of charge one at ``nucleus``."""
    p = a + b
    product_centre = (a * centre_a + b * centre_b) / p
    prefactor = math.exp(-a * b / p * (centre_a - centre_b) ** 2)
    return -2.0 * math.pi / p * prefactor * boys_f0(p * (product_centre - nucleus) ** 2)


def _repulsion(exponents: Sequence[float], centres: Sequence[float]) -> float:
    """``(AB|CD)``: the repulsion between the charge clouds ``A(1)B(1)`` and ``C(2)D(2)``."""
    a, b, c, d = exponents
    centre_a, centre_b, centre_c, centre_d = centres
    p, q = a + b, c + d
    centre_p = (a * centre_a + b * centre_b) / p
    centre_q = (c * centre_c + d * centre_d) / q
    prefactor = math.exp(-a * b / p * (centre_a - centre_b) ** 2 - c * d / q * (centre_c - centre_d) ** 2)
    return (
        2.0
        * math.pi**2.5
        / (p * q * math.sqrt(p + q))
        * prefactor
        * boys_f0(p * q / (p + q) * (centre_p - centre_q) ** 2)
    )


def _contraction() -> tuple[np.ndarray, np.ndarray]:
    """The hydrogen 1s function as (exponents, coefficients of the bare Gaussians), normalised to one."""
    exponents = np.array(STO3G_1S_EXPONENTS) * HYDROGEN_ZETA**2
    # the tabulated coefficients multiply normalised Gaussians: fold each Gaussian's norm into its coefficient
    coefficients = np.array(STO3G_1S_COEFFICIENTS) * (2.0 * exponents / math.pi) ** 0.75
    # the table is rounded to six figures, so the combination is normalised only to about that; finish the job
    norm = sum(
        ci * cj * _overlap(ai, aj, 0.0)
        for ai, ci in zip(exponents, coefficients)
        for aj, cj in zip(exponents, coefficients)
    )
    return exponents, coefficients / math.sqrt(norm)


def ao_integrals(separation: float) -> dict[str, np.ndarray]:
    """The integrals over the two atomic 1s functions of H2 with the nuclei ``separation`` bohr apart.

    Function 0 sits on the atom at the origin and function 1 on the atom at ``separation``.

    Returns:
        ``{"overlap", "kinetic", "attraction", "repulsion"}``: three 2x2 matrices and one 2x2x2x2
        array. ``attraction`` is the attraction to both nuclei. ``repulsion[i, j, k, l]`` is
        ``(ij|kl)``: functions ``i`` and ``j`` belong to electron 1, ``k`` and ``l`` to electron 2.
    """
    if not separation > 0:
        raise ValueError(f"the nuclei must be apart; got a separation of {separation} bohr")
    exponents, coefficients = _contraction()
    centres = (0.0, float(separation))
    primitives = list(zip(exponents, coefficients))

    overlap = np.zeros((2, 2))
    kinetic = np.zeros((2, 2))
    attraction = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            distance = centres[i] - centres[j]
            for a, ca in primitives:
                for b, cb in primitives:
                    weight = ca * cb
                    overlap[i, j] += weight * _overlap(a, b, distance)
                    kinetic[i, j] += weight * _kinetic(a, b, distance)
                    for nucleus in centres:
                        attraction[i, j] += weight * _attraction(a, b, centres[i], centres[j], nucleus)

    repulsion = np.zeros((2, 2, 2, 2))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for m in range(2):
                    where = (centres[i], centres[j], centres[k], centres[m])
                    total = 0.0
                    for a, ca in primitives:
                        for b, cb in primitives:
                            for c, cc in primitives:
                                for d, cd in primitives:
                                    total += ca * cb * cc * cd * _repulsion((a, b, c, d), where)
                    repulsion[i, j, k, m] = total
    return {"overlap": overlap, "kinetic": kinetic, "attraction": attraction, "repulsion": repulsion}


# --- molecular orbitals, Hartree-Fock and full configuration interaction ----------------------------


def mo_integrals(separation: float) -> tuple[np.ndarray, np.ndarray]:
    """The one- and two-electron integrals over the bonding and the antibonding orbital.

    Orbital 0 is the bonding combination ``(1s_A + 1s_B) / sqrt(2 (1 + S))`` and orbital 1 the
    antibonding combination ``(1s_A - 1s_B) / sqrt(2 (1 - S))``, with ``S`` the overlap of the two
    atomic functions. These are the restricted Hartree-Fock orbitals by symmetry (see the module
    documentation), so nothing is iterated.

    Returns:
        ``(h, g)``: ``h[p, q]`` is the kinetic energy plus the attraction to the nuclei, a 2x2
        matrix that symmetry makes diagonal; ``g[p, q, r, s]`` is ``(pq|rs)``.
    """
    ao = ao_integrals(separation)
    s = ao["overlap"][0, 1]
    orbitals = np.array(
        [
            [1.0 / math.sqrt(2.0 * (1.0 + s)), 1.0 / math.sqrt(2.0 * (1.0 - s))],
            [1.0 / math.sqrt(2.0 * (1.0 + s)), -1.0 / math.sqrt(2.0 * (1.0 - s))],
        ]
    )
    core = ao["kinetic"] + ao["attraction"]
    one_body = orbitals.T @ core @ orbitals
    two_body = np.einsum("ip,jq,kr,ls,ijkl->pqrs", orbitals, orbitals, orbitals, orbitals, ao["repulsion"])
    return one_body, two_body


def hartree_fock_energy(one_body: np.ndarray, two_body: np.ndarray, nuclear_repulsion: float = 0.0) -> float:
    """The energy of both electrons in the bonding orbital: ``2 h[0,0] + (00|00)``, plus the constant."""
    return float(2.0 * one_body[0, 0] + two_body[0, 0, 0, 0] + nuclear_repulsion)


def full_ci_energy(one_body: np.ndarray, two_body: np.ndarray, nuclear_repulsion: float = 0.0) -> float:
    """The exact ground-state energy in this basis, straight from the orbital integrals.

    The ground state is a singlet that is even under the mirror plane. Only two configurations have
    that symmetry: both electrons in the bonding orbital, and both in the antibonding one. Their 2x2
    Hamiltonian has the closed-shell energies ``2 h[p,p] + (pp|pp)`` on the diagonal and the
    exchange integral ``(01|01)`` off it; its lower eigenvalue is the answer.
    """
    matrix = np.array(
        [
            [2.0 * one_body[0, 0] + two_body[0, 0, 0, 0], two_body[0, 1, 0, 1]],
            [two_body[0, 1, 0, 1], 2.0 * one_body[1, 1] + two_body[1, 1, 1, 1]],
        ]
    )
    return float(np.linalg.eigvalsh(matrix)[0] + nuclear_repulsion)


# --- from fermions to qubits -------------------------------------------------------------------------
#
# An operator is a dictionary {Pauli string: coefficient}. In a Pauli string the rightmost character
# acts on qubit 0, as in a bitstring.

_PauliSum = dict[str, complex]

# one-qubit products: _PRODUCT[a + b] = (phase, c) with a . b = phase * c
_PRODUCT: dict[str, tuple[complex, str]] = {
    "II": (1, "I"),
    "IX": (1, "X"),
    "IY": (1, "Y"),
    "IZ": (1, "Z"),
    "XI": (1, "X"),
    "YI": (1, "Y"),
    "ZI": (1, "Z"),
    "XX": (1, "I"),
    "YY": (1, "I"),
    "ZZ": (1, "I"),
    "XY": (1j, "Z"),
    "YX": (-1j, "Z"),
    "YZ": (1j, "X"),
    "ZY": (-1j, "X"),
    "ZX": (1j, "Y"),
    "XZ": (-1j, "Y"),
}


def _multiply(left: Mapping[str, complex], right: Mapping[str, complex]) -> _PauliSum:
    """The operator product ``left . right``."""
    product: _PauliSum = {}
    for label_l, coefficient_l in left.items():
        for label_r, coefficient_r in right.items():
            phase: complex = 1
            characters = []
            for pair in zip(label_l, label_r):
                factor, character = _PRODUCT[pair[0] + pair[1]]
                phase *= factor
                characters.append(character)
            label = "".join(characters)
            product[label] = product.get(label, 0) + phase * coefficient_l * coefficient_r
    return product


def _label(num_qubits: int, paulis: Mapping[int, str]) -> str:
    """The Pauli string with the given characters on the given qubits and the identity elsewhere."""
    return "".join(paulis.get(qubit, "I") for qubit in reversed(range(num_qubits)))


def _parity_ladder_operators(num_modes: int) -> tuple[list[_PauliSum], list[_PauliSum]]:
    """Creation and annihilation operators of ``num_modes`` fermionic modes in the parity mapping.

    In the parity mapping qubit ``j`` holds the number of particles in modes ``0 .. j``, modulo 2.
    Changing the occupation of mode ``j`` therefore flips qubits ``j`` and above, and both the
    occupation of mode ``j`` and the fermionic sign are read off qubits ``j - 1`` and ``j``:

        a_j  = (Z_{j-1} X_j + i Y_j) / 2 . X_{j+1} ... X_{n-1}
        a+_j = (Z_{j-1} X_j - i Y_j) / 2 . X_{j+1} ... X_{n-1}

    (no ``Z`` for mode 0). The tests check that these obey the anticommutation rules.
    """
    creators, annihilators = [], []
    for mode in range(num_modes):
        tail = {qubit: "X" for qubit in range(mode + 1, num_modes)}
        with_x = dict(tail)
        with_x[mode] = "X"
        if mode > 0:
            with_x[mode - 1] = "Z"
        with_y = dict(tail)
        with_y[mode] = "Y"
        x_part, y_part = _label(num_modes, with_x), _label(num_modes, with_y)
        annihilators.append({x_part: 0.5, y_part: 0.5j})
        creators.append({x_part: 0.5, y_part: -0.5j})
    return creators, annihilators


def _add(total: _PauliSum, operator: Mapping[str, complex], factor: complex = 1) -> None:
    for label, coefficient in operator.items():
        total[label] = total.get(label, 0) + factor * coefficient


def _fix_qubits(operator: Mapping[str, complex], values: Mapping[int, int]) -> _PauliSum:
    """Replace ``Z`` on the given qubits by the given eigenvalues (+1 or -1) and remove those qubits."""
    num_qubits = len(next(iter(operator)))
    reduced: _PauliSum = {}
    for label, coefficient in operator.items():
        factor = 1
        for qubit, value in values.items():
            character = label[num_qubits - 1 - qubit]
            if character == "Z":
                factor *= value
            elif character != "I":
                raise ValueError(
                    f"the term {label} does not conserve the quantity held by qubit {qubit}, "
                    "so that qubit cannot be removed"
                )
        kept = "".join(label[num_qubits - 1 - qubit] for qubit in reversed(range(num_qubits)) if qubit not in values)
        reduced[kept] = reduced.get(kept, 0) + factor * coefficient
    return reduced


def qubit_hamiltonian(one_body: np.ndarray, two_body: np.ndarray, constant: float = 0.0) -> dict[str, float]:
    """The two-qubit Hamiltonian of two electrons, one of each spin, in two spatial orbitals.

    The four spin orbitals are ordered (orbital 0 up, orbital 1 up, orbital 0 down, orbital 1 down).
    The Hamiltonian ``sum h[p,q] a+_p a_q + 1/2 sum (pq|rs) a+_p a+_r a_s a_q`` is written in the
    parity mapping (:func:`_parity_ladder_operators`). With that ordering qubit 1 holds the number
    of spin-up electrons modulo 2, and qubit 3 the total number modulo 2. Both are conserved, so the
    Hamiltonian has only ``I`` or ``Z`` there; for one electron of each spin ``Z_1 = -1`` and
    ``Z_3 = +1``. Putting those values in and dropping the two qubits is the two-qubit reduction.

    Of the remaining qubits, qubit 0 is the occupation of (orbital 0, up), and qubit 1 is one plus
    the occupation of (orbital 0, down), modulo 2.

    Args:
        one_body: ``h[p, q]``, 2x2.
        two_body: ``(pq|rs)``, 2x2x2x2, with ``p, q`` on electron 1.
        constant: added to the identity term, for example the repulsion between the nuclei.

    Returns:
        ``{Pauli string: coefficient}`` on two qubits, rightmost character on qubit 0. The
        coefficients are real, and terms that cancel are left out.
    """
    num_orbitals, num_modes = 2, 4
    creators, annihilators = _parity_ladder_operators(num_modes)

    def mode(orbital: int, spin: int) -> int:
        return orbital + num_orbitals * spin

    total: _PauliSum = {"I" * num_modes: complex(constant)}
    for p in range(num_orbitals):
        for q in range(num_orbitals):
            if abs(one_body[p, q]) > _NEGLIGIBLE:
                for spin in range(2):
                    hop = _multiply(creators[mode(p, spin)], annihilators[mode(q, spin)])
                    _add(total, hop, one_body[p, q])
            for r in range(num_orbitals):
                for s in range(num_orbitals):
                    if abs(two_body[p, q, r, s]) <= _NEGLIGIBLE:
                        continue
                    for spin_1 in range(2):
                        for spin_2 in range(2):
                            term = _multiply(
                                _multiply(creators[mode(p, spin_1)], creators[mode(r, spin_2)]),
                                _multiply(annihilators[mode(s, spin_2)], annihilators[mode(q, spin_1)]),
                            )
                            _add(total, term, 0.5 * two_body[p, q, r, s])

    reduced = _fix_qubits(total, {1: -1, 3: +1})
    hamiltonian: dict[str, float] = {}
    for label in sorted(reduced):
        coefficient = reduced[label]
        if abs(coefficient.imag) > _NEGLIGIBLE:
            raise ArithmeticError(f"the coefficient of {label} is not real: {coefficient}")
        if abs(coefficient.real) > _NEGLIGIBLE:
            hamiltonian[label] = float(coefficient.real)
    return hamiltonian


_PAULI_MATRICES = {
    "I": np.array([[1, 0], [0, 1]], dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def pauli_matrix(paulis: Mapping[str, float]) -> np.ndarray:
    """The matrix of a sum of Pauli strings.

    Row and column ``k`` belong to the basis state whose bitstring is ``k`` in binary, with the
    rightmost bit on qubit 0: for two qubits the order is ``00, 01, 10, 11``.
    """
    num_qubits = len(next(iter(paulis)))
    matrix = np.zeros((2**num_qubits, 2**num_qubits), dtype=complex)
    for label, coefficient in paulis.items():
        term = np.array([[1.0 + 0j]])
        for character in label:
            term = np.kron(term, _PAULI_MATRICES[character])
        matrix += coefficient * term
    return matrix


def ground_state_energy(paulis: Mapping[str, float]) -> float:
    """The lowest eigenvalue of a sum of Pauli strings, by diagonalising its matrix."""
    return float(np.linalg.eigvalsh(pauli_matrix(paulis))[0])


# --- the whole problem -------------------------------------------------------------------------------


@dataclass(frozen=True)
class H2Hamiltonian:
    """H2 in the STO-3G basis at one bond length, ready for two qubits. Energies are in hartree.

    Attributes:
        bond_length: the distance between the nuclei, in angstrom.
        nuclear_repulsion: the repulsion between the two protons.
        hartree_fock_energy: the restricted Hartree-Fock energy, nuclear repulsion included.
        exact_energy: the ground-state energy in this basis (full configuration interaction),
            nuclear repulsion included.
        paulis: ``{Pauli string: coefficient}`` on two qubits, rightmost character on qubit 0. The
            identity term includes the nuclear repulsion, so an expectation value of this sum is a
            total energy.
    """

    bond_length: float
    nuclear_repulsion: float
    hartree_fock_energy: float
    exact_energy: float
    paulis: dict[str, float]


def h2_hamiltonian(bond_length: float) -> H2Hamiltonian:
    """H2 in the STO-3G basis with the nuclei ``bond_length`` angstrom apart.

    Raises:
        ValueError: the bond length is not positive.
        ArithmeticError: the two-qubit Hamiltonian does not reproduce full configuration
            interaction or the Hartree-Fock energy to 1e-9 hartree. That would be a defect of this
            module, not of the input.
    """
    if not bond_length > 0:
        raise ValueError(f"the bond length must be positive; got {bond_length} angstrom")
    separation = float(bond_length) / ANGSTROM_PER_BOHR
    nuclear_repulsion = 1.0 / separation
    one_body, two_body = mo_integrals(separation)
    paulis = qubit_hamiltonian(one_body, two_body, nuclear_repulsion)

    hf_energy = hartree_fock_energy(one_body, two_body, nuclear_repulsion)
    exact_energy = ground_state_energy(paulis)
    reference = full_ci_energy(one_body, two_body, nuclear_repulsion)
    if abs(exact_energy - reference) > _MAPPING_TOLERANCE:
        raise ArithmeticError(
            f"at {bond_length} angstrom the qubit Hamiltonian's lowest eigenvalue ({exact_energy:.12f}) differs "
            f"from full configuration interaction ({reference:.12f})"
        )
    hf_index = int(HARTREE_FOCK_STATE, 2)
    hf_from_qubits = float(pauli_matrix(paulis)[hf_index, hf_index].real)
    if abs(hf_from_qubits - hf_energy) > _MAPPING_TOLERANCE:
        raise ArithmeticError(
            f"at {bond_length} angstrom the state {HARTREE_FOCK_STATE} has the energy {hf_from_qubits:.12f} in "
            f"the qubit Hamiltonian, not the Hartree-Fock energy {hf_energy:.12f}"
        )
    return H2Hamiltonian(
        bond_length=float(bond_length),
        nuclear_repulsion=float(nuclear_repulsion),
        hartree_fock_energy=hf_energy,
        exact_energy=exact_energy,
        paulis=paulis,
    )
