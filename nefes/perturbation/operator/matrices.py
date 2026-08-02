"""Transfer- and scattering-matrix algebra for the N-variable perturbation network.

A **transfer matrix** (TM) relates the perturbation variables of two stations, that is two
edges, along their own orientation: ``v_b = T_ba @ v_a``.
A **scattering matrix** (SM) relates the *incoming* waves of the two stations to the *outgoing*
ones, the split coming from characteristic analysis, through the sign of each wave speed
``(u+c, u-c, u)`` at the mean state.
Both carry identical information, and convert into each other.
A TM can additionally be re-expressed in any basis
(:func:`~nefes.perturbation.operator.characteristics.basis_matrix`), by a per-station
similarity.

Everything here is plain NumPy and dimension-generic (``n = 3`` for inert flow,
larger with reacting scalars): inputs are single ``(n, n)`` matrices or batched
``(n_omega, n, n)`` stacks.

Public: :func:`wave_speeds`, :func:`wave_signs`, :func:`partition`,
:func:`scattering_labels`, :func:`multiport_partition`, :func:`tm_in_basis`,
:func:`tm_to_sm`, :func:`sm_to_tm`, and the 2x2 acoustic helpers
:func:`tm_pu_to_fg`, :func:`tm_fg_to_pu`, :func:`tm_fg_to_sm2`.
"""

import numpy as np


def _as_batch(M):
    """Return (M3, was_2d) with M3 of shape (n_omega, n, n)."""
    M = np.asarray(M)
    if M.ndim == 2:
        return M[None, ...], True
    if M.ndim == 3:
        return M, False
    raise ValueError(f"expected (n, n) or (n_omega, n, n), got shape {M.shape}")


def wave_speeds(u, c, n=3):
    """Characteristic speeds ``(u+c, u-c, u)`` (padded with ``u`` for scalars).

    Parameters
    ----------
    u, c : float
        Mean axial velocity and sound speed at the station.
    n : int, optional
        Characteristic count (``3`` for inert flow; larger with reacting scalars).

    Returns
    -------
    ndarray
        The ``n`` characteristic speeds.
    """
    return np.array([u + c, u - c] + [u] * (n - 2), dtype=float)


def wave_signs(u, c, n=3, u_floor=1e-8):
    """Propagation sign of each characteristic: +1 downstream, -1 upstream.

    The two acoustic waves are unambiguous when subsonic; the convected waves
    (entropy and any scalar) carry the flow, so at a quiescent station
    (``|u| < u_floor``) they are pinned downstream (+1) -- their ``u -> 0+`` limit.

    Parameters
    ----------
    u, c : float
        Mean axial velocity and sound speed at the station.
    n : int, optional
        Characteristic count (``3`` for inert flow).
    u_floor : float, optional
        Speed below which the station is treated as quiescent.

    Returns
    -------
    ndarray
        Length-``n`` array of ``+1`` / ``-1`` propagation signs.
    """
    speeds = wave_speeds(u, c, n)
    s = np.sign(speeds)
    s[1] = -1.0 if (c - u) > 0 else 1.0  # upstream acoustic: -1 whenever subsonic
    for k in [0] + list(range(2, n)):
        if abs(speeds[k]) < u_floor:
            s[k] = 1.0
    return s


def partition(u, c, side, n=3, u_floor=1e-8):
    """Incoming/outgoing characteristic indices at one face of a cut.

    Parameters
    ----------
    u, c : float
        Mean axial velocity and sound speed of the incident edge.
    side : {'a', 'b'}
        ``'a'`` is the upstream face of an a->b segment (waves with speed > 0 are
        incoming); ``'b'`` is the downstream face (waves with speed < 0 are incoming).
    n : int, optional
        Characteristic count (``3`` for inert flow).
    u_floor : float, optional
        Speed below which the station is treated as quiescent.

    Returns
    -------
    incoming, outgoing : tuple of int
        Characteristic indices entering and leaving the segment at this face.
    """
    s = wave_signs(u, c, n, u_floor)
    into = 1.0 if side == "a" else -1.0
    incoming = tuple(int(i) for i in range(n) if s[i] == into)
    outgoing = tuple(int(i) for i in range(n) if s[i] != into)
    return incoming, outgoing


# --------------------------------------------------------------------------
# Basis (basis) change of a transfer matrix
# --------------------------------------------------------------------------


def tm_in_basis(T_char, Ba, Bb):
    """Re-express a characteristic-basis TM in another basis.

    ``T_char`` maps ``w_a -> w_b``; with ``v = B w`` at each station the same map
    reads ``v_b = (Bb T_char Ba^-1) v_a``.

    Parameters
    ----------
    T_char : ndarray
        Characteristic-basis transfer matrix, a single ``(n, n)`` matrix or an
        ``(n_omega, n, n)`` stack.
    Ba, Bb : ndarray
        Per-station ``basis_matrix`` blocks at stations ``a`` and ``b``.

    Returns
    -------
    ndarray
        The transfer matrix in the new basis, matching the input's batch shape.
    """
    Tb, was2d = _as_batch(T_char)
    Bb = np.asarray(Bb, dtype=complex)
    Ba_inv = np.linalg.inv(np.asarray(Ba, dtype=complex))
    out = Bb[None, ...] @ Tb @ Ba_inv[None, ...]
    return out[0] if was2d else out


# --------------------------------------------------------------------------
# Transfer <-> scattering (characteristic amplitudes, any n)
# --------------------------------------------------------------------------


def scattering_labels(ua, ca, ub, cb, n=3, u_floor=1e-8):
    """Ordered (station, char-index) tags of the incoming and outgoing waves.

    Parameters
    ----------
    ua, ca : float
        Mean velocity and sound speed at station ``a`` (the segment tail).
    ub, cb : float
        Mean velocity and sound speed at station ``b`` (the segment head).
    n : int, optional
        Characteristic count (``3`` for inert flow).
    u_floor : float, optional
        Speed below which a station is treated as quiescent.

    Returns
    -------
    incoming, outgoing : list of (str, int)
        Incoming = ``a``'s downstream-running waves then ``b``'s upstream-running waves;
        outgoing = ``a``'s upstream-running waves then ``b``'s downstream-running ones.
    """
    Ia, Oa = partition(ua, ca, "a", n, u_floor)
    Ib, Ob = partition(ub, cb, "b", n, u_floor)
    incoming = [("a", i) for i in Ia] + [("b", i) for i in Ib]
    outgoing = [("a", i) for i in Oa] + [("b", i) for i in Ob]
    return incoming, outgoing


def multiport_partition(stations, n=3, u_floor=1e-8):
    """Per-terminal incoming/outgoing characteristic split for a whole network.

    A multiport scattering matrix maps the *incoming* waves of every terminal (those
    propagating into the domain) to the *outgoing* ones, so each terminal edge is split
    with :func:`partition` according to its mean state and which face it is.

    Parameters
    ----------
    stations : sequence of (u, c, side)
        One entry per terminal: mean axial velocity ``u`` and sound speed ``c`` of its
        incident edge, and ``side`` -- ``'a'`` if the terminal is the edge *tail*
        (inflow) or ``'b'`` if the *head* (outflow).
    n : int, optional
        Characteristic count per edge (3 for inert flow).
    u_floor : float, optional
        Speed below which a station is treated as quiescent.

    Returns
    -------
    incoming, outgoing : list of (station_index, char_index)
        Terminal-major ordering of the network's incoming and outgoing waves.

    Notes
    -----
    A **quiescent** terminal (``|u| < u_floor``, e.g. the dead leg behind a wall) carries
    no convected-wave port: the entropy/scalar waves (indices ``>= 2``) neither enter nor
    leave when there is no mean flow, so they are dropped from both sets there.  The two
    acoustic waves always propagate and are kept.  (:func:`partition` itself must pin the
    convected waves downstream to stay square for the 2-port path, so the quiescent drop
    is applied here, where the rectangular multiport layout allows it.)
    """
    incoming, outgoing = [], []
    for k, (u, c, side) in enumerate(stations):
        inc, out = partition(u, c, side, n, u_floor)
        if abs(u) < u_floor:  # no convection -> convected waves have no port at this terminal
            inc = tuple(i for i in inc if i < 2)
            out = tuple(i for i in out if i < 2)
        incoming += [(k, int(i)) for i in inc]
        outgoing += [(k, int(i)) for i in out]
    return incoming, outgoing


def tm_to_sm(T_char, ua, ca, ub, cb, u_floor=1e-8):
    """Scattering matrix from a characteristic-basis transfer matrix.

    Given ``w_b = T w_a`` and the per-station wave split, returns ``S`` mapping the
    incoming amplitudes to the outgoing ones, ordered by :func:`scattering_labels`.

    Parameters
    ----------
    T_char : ndarray
        Characteristic-basis transfer matrix, a single ``(n, n)`` matrix or an
        ``(n_omega, n, n)`` stack.
    ua, ca, ub, cb : float
        Mean velocity and sound speed at stations ``a`` and ``b``.
    u_floor : float, optional
        Speed below which a station is treated as quiescent.

    Returns
    -------
    S : ndarray
        Scattering matrix, matching the input's batch shape.
    incoming, outgoing : list of (str, int)
        Wave ordering, as from :func:`scattering_labels`.
    """
    Tb, was2d = _as_batch(T_char)
    n = Tb.shape[-1]
    incoming, outgoing = scattering_labels(ua, ca, ub, cb, n, u_floor)
    n_in = len(incoming)
    if n_in != n:
        raise ValueError(
            f"non-square wave split: {n_in} incoming vs {n} characteristics "
            "(supersonic or degenerate station -- not supported)"
        )

    def row_of(tag):  # selector row in the [w_a; w_b] (2n) layout
        st, i = tag
        r = np.zeros(2 * n, dtype=complex)
        r[i if st == "a" else n + i] = 1.0
        return r

    S = np.empty_like(Tb)
    sel_out = np.array([row_of(t) for t in outgoing])
    sel_in = np.array([row_of(t) for t in incoming])
    for k in range(Tb.shape[0]):
        # constraints: [T | -I] z = 0  (n rows);  selection of incoming = identity
        M = np.empty((2 * n, 2 * n), dtype=complex)
        M[:n, :n] = Tb[k]
        M[:n, n:] = -np.eye(n)
        M[n:, :] = sel_in
        rhs = np.vstack([np.zeros((n, n)), np.eye(n)])
        z = np.linalg.solve(M, rhs)  # (2n, n_in): full state per unit incoming
        S[k] = sel_out @ z
    return (S[0] if was2d else S), incoming, outgoing


def sm_to_tm(S, ua, ca, ub, cb, u_floor=1e-8):
    """Characteristic transfer matrix from a scattering matrix (inverse of :func:`tm_to_sm`).

    Parameters
    ----------
    S : ndarray
        Scattering matrix, a single ``(n, n)`` matrix or an ``(n_omega, n, n)`` stack.
    ua, ca, ub, cb : float
        Mean velocity and sound speed at stations ``a`` and ``b``.
    u_floor : float, optional
        Speed below which a station is treated as quiescent.

    Returns
    -------
    ndarray
        Characteristic-basis transfer matrix, matching the input's batch shape.
    """
    Sb, was2d = _as_batch(S)
    n = Sb.shape[-1]
    incoming, outgoing = scattering_labels(ua, ca, ub, cb, n, u_floor)

    def emb(tags):  # 2n x n embedding of an ordered wave list into [w_a; w_b]
        E = np.zeros((2 * n, n), dtype=complex)
        for col, (st, i) in enumerate(tags):
            E[i if st == "a" else n + i, col] = 1.0
        return E

    Ein, Eout = emb(incoming), emb(outgoing)
    T = np.empty_like(Sb)
    for k in range(Sb.shape[0]):
        # full state z = Ein @ in + Eout @ out, with out = S @ in  -> z = (Ein+Eout S) in
        Z = Ein + Eout @ Sb[k]  # (2n, n): [w_a; w_b] per unit incoming
        Wa, Wb = Z[:n], Z[n:]
        T[k] = Wb @ np.linalg.inv(Wa)
    return T[0] if was2d else T


# --------------------------------------------------------------------------
# 2x2 acoustic helpers (entropy dropped) -- the classic conventions, kept for
# the "acoustics-only" preset and round-trips with external 2x2 data.
# --------------------------------------------------------------------------

_OMG = np.array([[0.5, 0.5], [0.5, -0.5]])  # (f, g) = OMG @ (p'/(rho c), u')


def tm_pu_to_fg(tm_pu):
    """2x2 acoustic TM from ``(p'/(rho c), u')`` to ``(f, g)`` coordinates.

    Both coordinate pairs follow this project's ordering: the state vector is
    ``(p'/(rho c), u')`` with the pressure component first and the velocity
    second, and the wave vector is ``(f, g)`` with the downstream acoustic wave
    ``f`` first and the upstream acoustic wave ``g`` second. The two are related
    by ``(f, g) = OMG @ (p'/(rho c), u')`` with ``OMG = [[0.5, 0.5], [0.5, -0.5]]``.

    Parameters
    ----------
    tm_pu : ndarray
        2x2 transfer matrix (or ``(n_omega, 2, 2)`` stack) in ``(p'/(rho c), u')`` coordinates.

    Returns
    -------
    ndarray
        The same map in ``(f, g)`` coordinates.
    """
    M, was2d = _as_batch(tm_pu)
    out = _OMG[None] @ M @ np.linalg.inv(_OMG)[None]
    return out[0] if was2d else out


def tm_fg_to_pu(tm_fg):
    """2x2 acoustic TM from ``(f, g)`` to ``(p'/(rho c), u')`` coordinates.

    Ordering matches :func:`tm_pu_to_fg`: the wave vector is ``(f, g)`` (downstream
    ``f`` first, upstream ``g`` second) and the state vector is ``(p'/(rho c), u')``
    (pressure first, velocity second).

    Parameters
    ----------
    tm_fg : ndarray
        2x2 transfer matrix (or ``(n_omega, 2, 2)`` stack) in ``(f, g)`` coordinates.

    Returns
    -------
    ndarray
        The same map in ``(p'/(rho c), u')`` coordinates.
    """
    M, was2d = _as_batch(tm_fg)
    out = np.linalg.inv(_OMG)[None] @ M @ _OMG[None]
    return out[0] if was2d else out


def tm_fg_to_sm2(tm_fg):
    """Classic 2x2 acoustic scattering matrix from a 2x2 ``(f, g)`` transfer matrix.

    The ordering is the classic duct-acoustics one, which differs from the
    station-major convention of :func:`scattering_labels`. Here the incoming
    waves are ``(f_a, g_b)`` (the downstream wave entering at the upstream face
    ``a`` and the upstream wave entering at the downstream face ``b``) and the
    outgoing waves are ``(f_b, g_a)`` (transmission out at ``b`` first, reflection
    back at ``a`` second)::

        (f_b, g_a) = S @ (f_a, g_b)

    So row 0 is the transmitted downstream wave ``f_b`` and row 1 is the reflected
    upstream wave ``g_a``; column 0 multiplies the upstream input ``f_a`` and
    column 1 the downstream input ``g_b``. The entries are the textbook
    ``[[t11 - t12 t21 / t22, t12 / t22], [-t21 / t22, 1 / t22]]``.

    Parameters
    ----------
    tm_fg : ndarray
        2x2 ``(f, g)`` transfer matrix (or ``(n_omega, 2, 2)`` stack).

    Returns
    -------
    ndarray
        The 2x2 acoustic scattering matrix in the ``(f_a, g_b) -> (f_b, g_a)`` ordering.
    """
    M, was2d = _as_batch(tm_fg)
    S = np.zeros_like(M)
    t11, t12, t21, t22 = M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1]
    S[:, 0, 0] = t11 - t12 * t21 / t22
    S[:, 0, 1] = t12 / t22
    S[:, 1, 0] = -t21 / t22
    S[:, 1, 1] = 1.0 / t22
    return S[0] if was2d else S
