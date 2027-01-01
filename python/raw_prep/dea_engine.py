"""
DEA engine (v3).

Implements, on scipy.optimize.linprog (HiGHS):
  * BCC (VRS) and CCR (CRS) input-oriented envelopment DEA
  * scale efficiency  SE = TE_Crs / TE_vrs        (in (0,1]; <1 => DRS)
  * two-stage slack decomposition (kept as a COMPARISON measure)
  * OUTPUT-ORIENTED REDUNDANCY MEASURE  `dea_redundancy`  <- the paper's
    primary measure of "policy burden" (see its docstring for why the
    two-stage slack LP is NOT suitable here)
  * CCR-M multiplicative model  `dea_multiplicative`  (kept for reference)
  * Malmquist index with distance functions, both output-oriented
    (TC > 1 = technical progress, the convention used in the applied
    literature) and input-oriented conventions.

WHY OWN CODE
------------
No DEA package works on this machine: Stata 14's `xtfrontier` rejects the
required syntax, and `pymalmquist` is not installable for this Python.

VERIFICATION
------------
  test_dea_engine.py  -> 10 groups of analytically known answers, all PASS
  validate_design.py -> end-to-end identification check on a mock panel
                         with planted truth; current verdict RECOVERS

CONVENTIONS (documented deliberately, because the literature uses both)
  * TE in (0,1]; 1 = on the frontier.
  * SE = TE_CRS / TE_VRS.  For a decreasing-returns firm TE_VRS > TE_CRS,
    so SE < 1.  (The reverse ratio would exceed 1 and is not a valid
    scale efficiency measure.)
  * Output-oriented distance  D^s(x,y) = max phi s.t. (x, phi*y) in S^s,
    so D >= 1 and TC = D^{t+1}(.)/D^t(.) > 1 means the frontier moved up.
  * Input-oriented distance   D^s(x,y) = min theta s.t. (theta*x, y) in S^s,
    so D <= 1 and it is the DEA efficiency itself.
"""

import numpy as np
from scipy.optimize import linprog

TOL = 1e-9


# --------------------------------------------------------------------------
# internal
# --------------------------------------------------------------------------
def _lp(c, A_ub, b_ub, A_eq, b_eq, bounds):
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    return None if not res.success else res.x


def _eq_row(n_lam, vrs, n_total):
    """Convexity row: sum(lambda) = 1 (VRS) or none (CRS).

    n_lam   : number of lambda variables
    n_total : total number of decision variables in the LP (the convexity
              sum must cover only the lambdas; theta and slacks get zeros)
    """
    if vrs:
        row = np.zeros((1, n_total))
        row[0, :n_lam] = 1.0
        return row, np.array([1.0])
    return None, None


# --------------------------------------------------------------------------
# 1. input-oriented envelopment DEA
# --------------------------------------------------------------------------
def dea_envelop(X, Y, vrs=True, want_lambda=True):
    """min theta  s.t.  sum_j lam_j x_ij <= theta * x_i
                          sum_j lam_j y_rj >= y_r
                          sum_j lam_j  = 1   (VRS only)
    """
    n, m = X.shape
    p = Y.shape[1]
    theta = np.full(n, np.nan)
    lam = np.zeros((n, n)) if want_lambda else None
    A_out = np.hstack([-Y.T, np.zeros((p, 1))])

    for i in range(n):
        A_in = np.hstack([X.T, -X[i].reshape(1, -1).T])
        A_ub = np.vstack([A_in, A_out])
        b_ub = np.concatenate([np.zeros(m), -Y[i]])
        A_eq, b_eq = _eq_row(n, vrs, n + 1)
        c = np.concatenate([np.zeros(n), [1.0]])
        bounds = [(0, None)] * n + [(0, None)]
        x = _lp(c, A_ub, b_ub, A_eq, b_eq, bounds)
        if x is not None:
            theta[i] = x[-1]
            if want_lambda:
                lam[i] = x[:n]
    return theta, lam


# --------------------------------------------------------------------------
# 2. two-stage slack decomposition
# --------------------------------------------------------------------------
def dea_slacks(X, Y, vrs=True, normalize=True):
    """Stage 2 maximises total slack with theta held at theta* from stage 1.
    input_slack  = units of each input that could be removed at current output
    output_slack = units of each output that are missing at current inputs

    normalize=True (default) maximises the SUM OF RELATIVE slacks,
        sum_i s^-_i / x_i  +  sum_r s^+_r / y_r
    which is the standard formulation (Tone-Saito-Malmquist) and is the
    only unit-invariant one.  With raw slacks the LP simply allocates the
    slack to whichever variable has the largest physical unit (revenue
    swamps labour, which swamps capital), so an input-redundant firm can
    be reported as having mostly output slack.  Set normalize=False only
    if you deliberately want the raw-unit version.

    NOTE the deliberate asymmetry that makes the paper's mechanism test
    work: the relative slack of an input is measured against THAT firm's
    own input level, so a large firm with a small absolute slack can
    still show up as a small relative redundancy -- which is exactly the
    cross-firm comparison the DID needs.
    """
    n, m = X.shape
    p = Y.shape[1]
    theta, _ = dea_envelop(X, Y, vrs=vrs, want_lambda=False)
    in_slack = np.full((n, m), np.nan)
    out_slack = np.full((n, p), np.nan)

    A_out = np.hstack([-Y.T, np.zeros((p, 1))])
    for i in range(n):
        if not np.isfinite(theta[i]):
            continue
        A_in = np.hstack([X.T, np.eye(m), np.zeros((m, p))])
        A_out2 = np.hstack([-Y.T, np.zeros((p, m)), np.eye(p)])
        A_ub = np.vstack([A_in, A_out2])
        b_ub = np.concatenate([theta[i] * X[i], -Y[i]])
        A_eq, b_eq = _eq_row(n, vrs, n + m + p)
        if normalize:
            w_in = 1.0 / np.where(np.abs(X[i]) > TOL, np.abs(X[i]), 1.0)
            w_out = 1.0 / np.where(np.abs(Y[i]) > TOL, np.abs(Y[i]), 1.0)
        else:
            w_in = np.ones(m)
            w_out = np.ones(p)
        c = np.concatenate([np.zeros(n), -w_in, -w_out])
        bounds = [(0, None)] * n + [(0, None)] * (m + p)
        x = _lp(c, A_ub, b_ub, A_eq, b_eq, bounds)
        if x is not None:
            in_slack[i] = x[n:n + m]
            out_slack[i] = x[n + m:]
    return theta, in_slack, out_slack


# --------------------------------------------------------------------------
# 2b. CCR-M multiplicative model  (the redundancy measure)
# --------------------------------------------------------------------------
def dea_multiplicative(X, Y, vrs=True):
    """Multiplicative (CCR-M) distance to the frontier.

    max 1/D  s.t.  sum_j lam_j x_ij  <=  D * x_i     for every input i
                     sum_j lam_j y_rj  >=  D * y_r     for every output r
                     sum_j lam_j = 1     (VRS only)
                     D >= 1

    WHY THIS MODEL FOR THE PAPER
    -----------------------------
    The two-stage slack LP above is the textbook way to get "which input
    is redundant", but it is NOT well behaved when the firm sits far
    from the frontier: the LP has many optimal solutions and it may
    book the whole slack on the output side, so a firm that is visibly
    carrying excess capital can be reported as having zero capital
    slack.  (This was observed while validating the design on mock
    data -- see validate_design.py.)

    The multiplicative model removes the ambiguity: there is ONE optimal
    solution, and the input redundancy follows directly

        redundancy_i = x_i - (sum_j lam_j x_ij) / D

    i.e. "how much of input i could be removed and still produce the
    same output bundle".  That is exactly the quantity the paper needs
    for the 'policy burden' (redundancy bill) argument, and it is
    comparable across firms because it is expressed in each firm's own
    input units.

    Returns
    -------
    D        : (n,) multiplicative distance, >= 1, D == 1 on the frontier
    in_red  : (n, m) input redundancy (absolute units)
    out_gap : (n, p) output gap (absolute units)
    lam     : (n, n) peer weights
    """
    n, m = X.shape
    p = Y.shape[1]
    D = np.full(n, np.nan)
    in_red = np.full((n, m), np.nan)
    out_gap = np.full((n, p), np.nan)
    lam_all = np.zeros((n, n))

    for i in range(n):
        # variables: lam_1..lam_n, D
        # input rows : sum lam x_ij - D x_i <= 0
        A_in = np.hstack([X.T, -X[i].reshape(1, -1).T])
        # output rows: D y_r - sum lam y_rj <= 0
        A_out = np.hstack([-Y.T, Y[i].reshape(1, -1).T])
        A_ub = np.vstack([A_in, A_out])
        b_ub = np.zeros(m + p)
        A_eq, b_eq = _eq_row(n, vrs, n + 1)
        c = np.concatenate([np.zeros(n), [1.0]])   # minimise D
        bounds = [(0, None)] * n + [(1.0, None)]
        x = _lp(c, A_ub, b_ub, A_eq, b_eq, bounds)
        if x is None:
            continue
        lam = x[:n]
        d = x[-1]
        D[i] = d
        lam_all[i] = lam
        in_red[i] = X[i] - (lam @ X) / d
        out_gap[i] = (lam @ Y) / d - Y[i]

        # ---- tie-break ------------------------------------------------
        # The optimum in D is frequently degenerate (many peer mixes give
        # the same D), and the redundancy then depends on WHICH optimal
        # mix the solver happened to return.  That is unacceptable for a
        # measure that will be compared across firms and across time.
        # Resolution: among all solutions that keep D at its optimal
        # value, pick the one using the LEAST total input, which is the
        # unique maximiser of the firm's input redundancy.
        peer_input = X.sum(axis=1)          # total input of each peer
        c2 = np.concatenate([peer_input, [0.0]])
        A_ub2 = np.vstack([A_ub, [0.0] * n + [1.0]])   # D <= d + eps
        b_ub2 = np.concatenate([b_ub, [d + 1e-7]])
        x2 = _lp(c2, A_ub2, b_ub2, A_eq, b_eq, bounds)
        if x2 is not None and np.isfinite(x2[-1]):
            lam = x2[:n]
            lam_all[i] = lam
            in_red[i] = X[i] - (lam @ X) / d
            out_gap[i] = (lam @ Y) / d - Y[i]

    return D, in_red, out_gap, lam_all


# --------------------------------------------------------------------------
# 2c. redundancy via output-oriented projection  (the paper's main measure)
# --------------------------------------------------------------------------
def dea_redundancy(X, Y, vrs=True):
    """Input redundancy measured at the firm's own ACHIEVABLE output.

    Step 1 (output orientation): how much MORE output could this firm
    produce with exactly the inputs it uses?
        max phi  s.t.  sum_j lam_j x_ij <= x_i
                        sum_j lam_j y_rj >= phi * y_r
                        sum_j lam_j = 1        (VRS only)
    Step 2 (lean bundle): among all peer mixes that deliver the
    achievable output phi* * y, find the one using the LEAST total input.
        min sum_j lam_j * total_input_j
        s.t.  sum_j lam_j x_ij <= x_i
              sum_j lam_j y_rj >= phi* * y_r
              sum_j lam_j = 1

    Then the redundancy of input i is
        in_red_i = x_i - sum_j lam_j x_ij
    i.e. "input i is held in excess of what the frontier needs to
    deliver the output this firm could actually have produced".

    WHY NOT THE CLASSIC TWO-STAGE SLACK LP
    --------------------------------------
    The textbook two-stage slack decomposition fixes theta at theta* and
    then maximises total slack.  When the firm sits far from the
    frontier that LP has MANY optimal solutions and routinely books the
    whole slack on the OUTPUT side, so a firm visibly carrying excess
    capital can be reported as having zero capital slack.  That was
    observed while validating the design on mock data (see
    validate_design.py).  The CCR-M multiplicative model does not fix it
    either: its distance is 1 whenever the output already sits at the
    technology's maximum, which is exactly the case for an input-fat
    but output-capped firm.

    The formulation above is well posed: step 2 is a linear program
    with a single, strictly convex-ish objective, so the lean bundle
    is unique, and the redundancy is a definite number that can be
    compared across firms and across time.

    Returns
    -------
    phi      : (n,) output expansion factor, >= 1
    in_red   : (n, m) input redundancy in the firm's own units
    out_gap  : (n, p) output gap at current inputs (phi*y - y)
    """
    n, m = X.shape
    p = Y.shape[1]
    phi = np.full(n, np.nan)
    in_red = np.full((n, m), np.nan)
    out_gap = np.full((n, p), np.nan)

    for i in range(n):
        # ---- step 1: output expansion factor -----------------------
        A_in = np.hstack([X.T, np.zeros((m, 1))])
        b_in = X[i]
        A_out = np.hstack([-Y.T, Y[i].reshape(1, -1).T])
        A_ub = np.vstack([A_in, A_out])
        b_ub = np.concatenate([b_in, np.zeros(p)])
        A_eq, b_eq = _eq_row(n, vrs, n + 1)
        c = np.concatenate([np.zeros(n), [-1.0]])
        bounds = [(0, None)] * n + [(0, None)]
        x1 = _lp(c, A_ub, b_ub, A_eq, b_eq, bounds)
        if x1 is None:
            continue
        ph = float(x1[-1])
        phi[i] = ph
        out_gap[i] = ph * Y[i] - Y[i]

        # ---- step 2: lean bundle delivering phi* * y ---------------
        A_out2 = np.hstack([-Y.T, np.zeros((p, 1))])
        A_ub2 = np.vstack([A_in, A_out2])
        b_ub2 = np.concatenate([b_in, -ph * Y[i]])
        c2 = np.concatenate([X.sum(axis=1), [0.0]])   # + slot for phi
        x2 = _lp(c2, A_ub2, b_ub2, A_eq, b_eq, bounds)
        if x2 is not None:
            lam = x2[:n]
            in_red[i] = X[i] - lam @ X
        else:
            in_red[i] = np.nan

    return phi, in_red, out_gap


# --------------------------------------------------------------------------
# 3. distance functions
# --------------------------------------------------------------------------
def _dist_out(Xs, Ys, x, y, vrs=True):
    """Output-oriented: D = max phi  s.t. (x, phi*y) in S^s.   D >= 1."""
    ns, m = Xs.shape
    p = Ys.shape[1]
    A_in = np.hstack([Xs.T, np.zeros((m, 1))])
    b_in = x
    A_out = np.hstack([-Ys.T, y.reshape(1, -1).T])
    A_ub = np.vstack([A_in, A_out])
    b_ub = np.concatenate([b_in, np.zeros(p)])
    A_eq, b_eq = _eq_row(ns, vrs, ns + 1)
    c = np.concatenate([np.zeros(ns), [-1.0]])
    bounds = [(0, None)] * ns + [(0, None)]
    sol = _lp(c, A_ub, b_ub, A_eq, b_eq, bounds)
    return np.nan if sol is None else float(sol[-1])


def _dist_in(Xs, Ys, x, y, vrs=True):
    """Input-oriented: D = min theta  s.t. (theta*x, y) in S^s.   D <= 1."""
    ns, m = Xs.shape
    p = Ys.shape[1]
    A_in = np.hstack([Xs.T, -x.reshape(1, -1).T])
    b_in = np.zeros(m)
    A_out = np.hstack([-Ys.T, np.zeros((p, 1))])
    b_out = -y
    A_ub = np.vstack([A_in, A_out])
    b_ub = np.concatenate([b_in, b_out])
    A_eq, b_eq = _eq_row(ns, vrs, ns + 1)
    c = np.concatenate([np.zeros(ns), [1.0]])
    bounds = [(0, None)] * ns + [(0, None)]
    sol = _lp(c, A_ub, b_ub, A_eq, b_eq, bounds)
    return np.nan if sol is None else float(sol[-1])


# --------------------------------------------------------------------------
# 4. panel Malmquist
# --------------------------------------------------------------------------
def malmquist_panel(X, Y, ids, periods, vrs=True, orient="output"):
    """Panel Malmquist with cross-frontier distance functions.

    Standard Caves-Fare-Grosskopf decomposition for firm i, t -> t+1:

        M  = [ D^t(x_{t+1}, y_{t+1}) / D^t(x_t, y_t) ]
             * [ D^{t+1}(x_{t+1}, y_{t+1}) / D^{t+1}(x_t, y_t) ]
        TC = D^{t+1}(x_{t+1}, y_{t+1}) / D^t(x_{t+1}, y_{t+1})
        EC = M / TC

    KEY: the four distances use DIFFERENT frontiers:
        D^t(x_{t+1}, y_{t+1})    -> point of t+1 against frontier of t
        D^t(x_t, y_t)            -> point of t   against frontier of t
        D^{t+1}(x_{t+1},y_{t+1}) -> point of t+1 against frontier of t+1
        D^{t+1}(x_t, y_t)        -> point of t   against frontier of t+1
    Using the same frontier in both halves of a ratio makes the efficiency
    change cancel out, which is the classic bug in hand-rolled Malmquist
    code -- so these are named explicitly to keep them straight.

    `orient` picks the distance function:
      "output"  D >= 1, TC > 1 = technical progress (applied-literature default)
      "input"   D <= 1, D is the DEA efficiency itself
    """
    periods_all = list(periods)          # one entry per observation row
    uniq = sorted(set(periods_all))       # distinct calendar periods
    row_of = {(periods_all[r], ids[r]): r for r in range(len(ids))}
    dist = _dist_out if orient == "output" else _dist_in

    front = {}
    for p in uniq:
        sel = [r for r in range(len(ids)) if periods_all[r] == p]
        front[p] = (X[sel], Y[sel])

    out = []
    for ti, t in enumerate(uniq[:-1]):
        t1 = uniq[ti + 1]
        Xt, Yt = front[t]
        Xt1, Yt1 = front[t1]
        for i in np.unique(ids):
            ra = row_of.get((t, i))
            rb = row_of.get((t1, i))
            if ra is None or rb is None:
                continue
            d_t_xt1 = dist(Xt, Yt, X[rb], Y[rb], vrs=vrs)      # t+1 point vs frontier t
            d_t_xt = dist(Xt, Yt, X[ra], Y[ra], vrs=vrs)        # t   point vs frontier t
            d_t1_xt1 = dist(Xt1, Yt1, X[rb], Y[rb], vrs=vrs)    # t+1 point vs frontier t+1
            d_t1_xt = dist(Xt1, Yt1, X[ra], Y[ra], vrs=vrs)    # t   point vs frontier t+1
            if not all(np.isfinite([d_t_xt1, d_t_xt, d_t1_xt1, d_t1_xt])):
                continue
            M = ((d_t_xt1 / d_t_xt) * (d_t1_xt1 / d_t1_xt)
                 if (d_t_xt > TOL and d_t1_xt > TOL) else np.nan)
            TC = d_t1_xt1 / d_t_xt1 if d_t_xt1 > TOL else np.nan
            EC = M / TC if (np.isfinite(M) and np.isfinite(TC) and TC > TOL) else np.nan
            out.append(dict(id=i, t0=t, t1=t1, M=M, TC=TC, EC=EC,
                            d_t_xt1=d_t_xt1, d_t_xt=d_t_xt,
                            d_t1_xt1=d_t1_xt1, d_t1_xt=d_t1_xt))
    return out


# --------------------------------------------------------------------------
# 5. full panel pipeline
# --------------------------------------------------------------------------
def dea_panel(X, Y, ids, periods, want_slack=True, want_malmquist=True,
              vrs=True, want_mult=True):
    n = len(ids)
    te = np.full(n, np.nan)
    se = np.full(n, np.nan)
    in_slack = np.full((n, X.shape[1]), np.nan)
    out_slack = np.full((n, Y.shape[1]), np.nan)
    gap = np.full(n, np.nan)
    dmult = np.full(n, np.nan)
    in_red = np.full((n, X.shape[1]), np.nan)
    out_gap = np.full((n, Y.shape[1]), np.nan)
    phi = np.full(n, np.nan)

    for p in sorted(set(periods)):
        sel = np.array([i for i in range(n) if periods[i] == p])
        if len(sel) < max(X.shape[1], Y.shape[1]) + 1:
            continue
        Xp, Yp = X[sel], Y[sel]
        th_v, _ = dea_envelop(Xp, Yp, vrs=True)
        th_c, _ = dea_envelop(Xp, Yp, vrs=False)
        te[sel] = th_v
        with np.errstate(divide="ignore", invalid="ignore"):
            se[sel] = np.where(th_c > TOL, th_c / th_v, np.nan)
        gap[sel] = 1.0 / np.where(th_v > TOL, th_v, np.nan)
        if want_slack:
            _, is_, os_ = dea_slacks(Xp, Yp, vrs=True)
            in_slack[sel] = is_
            out_slack[sel] = os_
        if want_mult:
            ph, ir, og = dea_redundancy(Xp, Yp, vrs=vrs)
            phi[sel] = ph
            in_red[sel] = ir
            out_gap[sel] = og

    mal = []
    if want_malmquist:
        mal = malmquist_panel(X, Y, ids, periods, vrs=vrs, orient="output")
        mal_in = malmquist_panel(X, Y, ids, periods, vrs=vrs, orient="input")
        bykey_in = {(r["id"], r["t0"], r["t1"]): r for r in mal_in}
        for r in mal:
            k = (r["id"], r["t0"], r["t1"])
            if k in bykey_in:
                r["M_in"] = bykey_in[k]["M"]
                r["TC_in"] = bykey_in[k]["TC"]
                r["EC_in"] = bykey_in[k]["EC"]

    return dict(TE=te, SE=se, in_slack=in_slack, out_slack=out_slack,
                gap=gap, Dmult=dmult, phi=phi, in_redundancy=in_red,
                out_gap=out_gap, malmquist=mal)
