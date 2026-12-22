"""Allometric trophic network (ATN) meta-food-web, after Ryser et al. (2021) Nat Commun 12:4716.

Constants follow the paper's Methods unless marked "my pick" (values the paper's text does not state).
Units: one time step = one hour; body masses in mg.
"""
import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

BETA_I, BETA_J = 0.47, 0.15   # my pick: attack-rate mass exponents (Brose-type ATN defaults)
GAMMA = 2.0                   # my pick: width exponent of the Ricker feeding kernel
Q = 0.2                       # my pick: Hill exponent ("slight nonlinearity" in the paper)
A_MAX = 0.05                  # max emigration rate (paper's two-patch value)
B_EM = 10.0                   # emigration steepness (paper)
D_TURN = 0.25                 # nutrient turnover (paper)
EXTINCT = 1e-20               # extinction threshold (paper)


def make_web(seed, n_pl=10, n_an=30):
    """Random allometric food web: 10 plants (log10 mass U(0,3)) and 30 animals (log10 mass U(2,6))."""
    rng = np.random.default_rng(seed)
    while True:
        m = np.concatenate([np.sort(10**rng.uniform(0, 3, n_pl)), np.sort(10**rng.uniform(2, 6, n_an))])
        S = n_pl + n_an
        plant = np.arange(S) < n_pl
        R = m[:, None] / (m[None, :] * 100.0)              # optimal predator:prey mass ratio 100
        L = (R * np.exp(1 - R))**GAMMA
        L[plant, :] = 0
        L[L < 0.01] = 0                                    # my pick: drop links below 1% of the maximum
        np.fill_diagonal(L, 0)
        if ((L[~plant] > 0).sum(1) > 0).all():             # my pick: redraw until every animal has food
            break
    ak = np.where(plant[None, :], 3500.0, 15.0)            # herbivory / carnivory attack levels
    mj = np.where(plant[None, :], 1.0, m[None, :]**BETA_J)
    b = ak * m[:, None]**BETA_I * mj * L
    h = 0.4 * m[:, None]**-0.48 * m[None, :]**-0.66        # handling time
    w = (b > 0) / np.maximum((b > 0).sum(1), 1)[:, None]   # omega = 1 / number of resources
    x = np.where(plant, 0.138 * m**-0.25, 0.141 * m**-0.305)
    e = np.where(plant, 0.545, 0.906)                       # assimilation, by resource type
    r = m**-0.25                                            # my pick: plant growth rate
    K = rng.uniform(0.1, 0.2, S)                            # nutrient half-saturation
    delta = 0.1256 * m**0.05                                # max dispersal distance
    return dict(m=m, S=S, plant=plant, b=b, h=h, w=w, x=x, e=e, r=r, K=K, delta=delta, seed=seed)


def make_landscape(seed, P, side=1.0):
    """Random geometric landscape: P patches uniform on a side x side square; returns coordinates and distances."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, side, (P, 2))
    return xy, np.sqrt(((xy[:, None] - xy[None])**2).sum(-1))


def dispersal_matrix(web, d, isolated=None):
    """T[s,q,p]: share of species s emigrants leaving patch q that arrive alive in patch p.
    Emigrants are split among reachable patches in proportion to (1 - d/delta); the same factor is the survival
    of the trip (linear loss with distance, as in the paper; the split rule is my pick)."""
    P = d.shape[0]
    conn = np.maximum(1 - d[None] / web["delta"][:, None, None], 0)
    idx = np.arange(P)
    conn[:, idx, idx] = 0
    if isolated is not None:
        conn[:, isolated, :] = 0
        conn[:, :, isolated] = 0
    tot = conn.sum(2)
    Wn = np.divide(conn, tot[:, :, None], out=np.zeros_like(conn), where=tot[:, :, None] > 0)
    return Wn * conn, (tot > 0).astype(np.float64)


@njit(cache=True)
def _rhs(y, S, P, wb, wbh, m, e, x, r, K, plant, T, has, Ssup, q, amax, bem, dn):
    B = np.empty((S, P))
    for i in range(S):
        for p in range(P):
            v = y[i * P + p]
            B[i, p] = v if v > 0 else 0.0
    N = np.empty(P)
    for p in range(P):
        v = y[S * P + p]
        N[p] = v if v > 0 else 0.0
    grow = np.zeros((S, P))
    upt_tot = np.zeros(P)
    Bq = np.empty(S)
    for p in range(P):
        for j in range(S):
            Bq[j] = B[j, p] ** (1.0 + q)
        for i in range(S):
            if plant[i]:
                g = r[i] * N[p] / (K[i] + N[p]) * B[i, p]
                grow[i, p] += g
                upt_tot[p] += g
                continue
            den = 1.0
            for j in range(S):
                den += wbh[i, j] * Bq[j]
            for j in range(S):
                if wb[i, j] > 0.0:
                    f = wb[i, j] * Bq[j] / den / m[i] * B[i, p]   # biomass of j eaten by i per hour
                    grow[i, p] += e[j] * f
                    grow[j, p] -= f
        for i in range(S):
            grow[i, p] -= x[i] * B[i, p]
    em = np.zeros((S, P))
    for i in range(S):
        for p in range(P):
            if B[i, p] > 0 and has[i, p] > 0:
                v = grow[i, p] / B[i, p]
                z = -bem * (x[i] - v)
                if z > 50.0:
                    z = 50.0
                elif z < -50.0:
                    z = -50.0
                val = amax / (1.0 + np.exp(z)) * B[i, p]
                if val >= 1e-10:                          # flows below 1e-10 set to zero (paper)
                    em[i, p] = val
    out = np.empty(S * P + P)
    for i in range(S):
        for p in range(P):
            imm = 0.0
            for qq in range(P):
                imm += T[i, qq, p] * em[i, qq]
            out[i * P + p] = grow[i, p] - em[i, p] + imm
    for p in range(P):
        out[S * P + p] = dn * (Ssup[p] - N[p]) - upt_tot[p]
    return out


def simulate(web, d, Ssup, y0, T_end=30000, chunks=3, rtol=1e-5, atol=1e-10, isolated=None, n_rec=300, q=Q):
    """Integrate with LSODA in chunks, applying the extinction threshold between chunks.
    Returns the final state and biomass records (S, P, n_rec) over the last chunk."""
    S, P = web["S"], d.shape[0]
    Tm, has = dispersal_matrix(web, d, isolated)
    wb = web["w"] * web["b"]
    args = (S, P, wb, wb * web["h"], web["m"], web["e"], web["x"], web["r"], web["K"], web["plant"],
            Tm, has, np.broadcast_to(np.asarray(Ssup, float), (P,)).copy(), q, A_MAX, B_EM, D_TURN)
    f = lambda t, y: _rhs(y, *args)
    y = y0.copy()
    dt = T_end / chunks
    rec = None
    for c in range(chunks):
        last = c == chunks - 1
        sol = solve_ivp(f, (0, dt), y, method="LSODA", rtol=rtol, atol=atol,
                        t_eval=np.linspace(0, dt, n_rec) if last else None)
        y = np.maximum(sol.y[:, -1], 0)
        Bv = y[:S * P]
        Bv[Bv < EXTINCT] = 0.0
        y[:S * P] = Bv
        if last:
            rec = np.maximum(sol.y[:S * P], 0).reshape(S, P, -1)
    return y, rec


def random_y0(web, P, Ssup, seed):
    """Initial biomasses U(0,10) (paper); nutrients start at supply (my pick)."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.uniform(0, 10, web["S"] * P),
                           np.broadcast_to(np.asarray(Ssup, float), (P,)).copy()])
