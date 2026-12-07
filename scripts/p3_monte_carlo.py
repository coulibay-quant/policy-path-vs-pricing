"""P3 - Monte Carlo check of the evaluation protocol.

Simulates a policy rate set by a smoothed forward-looking rule, a market that
prices the rate path in one of three ways, and runs the three pre-registered
criteria exactly as the real protocol will:

  (a) efficient market, no term premium  -> criterion 1 should reject ~10% of the time (size)
  (b) efficient market + time-varying term premium -> the gap predicts repricing (premium channel)
  (c) market under-reacts to macro news (prices 70% of last month's news) -> the gap predicts repricing
  (d) efficient market, but policy also reacts to a factor the rule omits -> realistic null

Monthly frequency. Rates in percent. Run:  python p3_monte_carlo.py
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict

import numpy as np

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------


@dataclass
class Params:
    a: float = 0.95        # persistence of expected inflation gap (pi^e - 2)
    s_pi: float = 0.15     # monthly shock to expected inflation, pp
    b: float = 0.90        # persistence of growth gap
    s_g: float = 0.30      # monthly shock to growth gap, pp
    c: float = 2.50        # neutral nominal rate, %
    phi_pi: float = 1.50   # long-run response to expected inflation gap
    phi_y: float = 0.50    # long-run response to growth gap
    rho: float = 0.90      # monthly smoothing
    s_i: float = 0.05      # policy shock, pp (5 bp)
    tp_phi: float = 0.80   # term-premium factor persistence (scenario b)
    tp_s: float = 0.05     # term-premium factor shock, pp
    kappa: float = 0.30    # share of last month's news not yet priced (scenario c)
    z_phi: float = 0.95    # persistence of a factor the market sees but the rule omits (scenario d)
    z_s: float = 0.10      # its monthly shock, pp
    phi_z: float = 1.00    # long-run policy response to that factor (scenario d)
    n_months: int = 300    # 25 years kept after burn-in
    burn: int = 100
    h: int = 6             # target date T = t + h months
    t0_rule: int = 60      # first month the rule is estimated
    t0_oos: int = 120      # first out-of-sample forecast month
    min_pairs: int = 36    # min pairs for the forecast regression
    gap_threshold: float = 0.15   # 15 bp trading threshold
    cost_bp: float = 1.0          # cost per unit change of position, bp
    n_rep: int = 500
    seed: int = 20261124


P = Params()


# ----------------------------------------------------------------------------
# Simulation of the economy
# ----------------------------------------------------------------------------


def simulate_states(p: Params, rng: np.random.Generator):
    """Two economies on the same shocks: base (rule is correct) and one where policy
    also reacts to a factor z the market sees but the rule omits."""
    n = p.n_months + p.burn
    pi, g, i, x, z, iz = (np.zeros(n) for _ in range(6))
    i[0] = iz[0] = p.c
    e_pi = rng.standard_normal(n) * p.s_pi
    e_g = rng.standard_normal(n) * p.s_g
    e_i = rng.standard_normal(n) * p.s_i
    e_x = rng.standard_normal(n) * p.tp_s
    e_z = rng.standard_normal(n) * p.z_s
    for t in range(1, n):
        pi[t] = p.a * pi[t - 1] + e_pi[t]
        g[t] = p.b * g[t - 1] + e_g[t]
        x[t] = p.tp_phi * x[t - 1] + e_x[t]
        z[t] = p.z_phi * z[t - 1] + e_z[t]
        target = p.c + p.phi_pi * pi[t] + p.phi_y * g[t]
        i[t] = p.rho * i[t - 1] + (1 - p.rho) * target + e_i[t]
        iz[t] = p.rho * iz[t - 1] + (1 - p.rho) * (target + p.phi_z * z[t]) + e_i[t]
    s = slice(p.burn, None)
    return pi[s], g[s], i[s], x[s], z[s], iz[s]


def expected_path(i_now, pi_now, g_now, k, alpha, rho, b_pi, b_y, a, b,
                  z_now=0.0, b_z=0.0, z_phi=0.0):
    """E[i_{t+k}] under the rule i = alpha + rho i(-1) + b_pi pi + b_y g (+ b_z z), AR inputs.

    All arguments can be arrays (vectorised over t)."""
    e = i_now.copy()
    for j in range(1, k + 1):
        e = (alpha + rho * e + b_pi * (a ** j) * pi_now + b_y * (b ** j) * g_now
             + b_z * (z_phi ** j) * z_now)
    return e


def market_curve(p, pi, g, i, x, scenario, z=None):
    """Market-implied rate for date t+k, seen at t, for k = 0..h. Shape (n, h+1).

    a: rational expectations, no premium
    b: rational expectations + a premium proportional to residual maturity
    c: prices only (1 - kappa) of last month's macro news; catches up a month later
    d: rational expectations in the economy with the omitted factor z (i is then iz)"""
    n = len(i)
    alpha = (1 - p.rho) * p.c
    b_pi = (1 - p.rho) * p.phi_pi
    b_y = (1 - p.rho) * p.phi_y
    m = np.empty((n, p.h + 1))
    for k in range(p.h + 1):
        if scenario == "d":
            m[:, k] = expected_path(i, pi, g, k, alpha, p.rho, b_pi, b_y, p.a, p.b,
                                    z_now=z, b_z=(1 - p.rho) * p.phi_z, z_phi=p.z_phi)
            continue
        full = expected_path(i, pi, g, k, alpha, p.rho, b_pi, b_y, p.a, p.b)
        m[:, k] = full
        if scenario == "b":
            m[:, k] += (k / p.h) * x     # premium grows with residual maturity
        if scenario == "c":
            pi_old = np.r_[0.0, p.a * pi[:-1]]
            g_old = np.r_[0.0, p.b * g[:-1]]
            stale = expected_path(i, pi_old, g_old, k, alpha, p.rho, b_pi, b_y, p.a, p.b)
            m[:, k] = full - p.kappa * (full - stale)
    return m


# ----------------------------------------------------------------------------
# Recursive rule estimation (expanding window, OLS via cumulative moments)
# ----------------------------------------------------------------------------


def recursive_rule(p, pi, g, i):
    """theta_t = OLS of i_s on [1, i_{s-1}, pi_s, g_s] for s <= t. Returns (n, 4)."""
    n = len(i)
    X = np.column_stack([np.ones(n - 1), i[:-1], pi[1:], g[1:]])
    y = i[1:]
    XtX = np.cumsum(X[:, :, None] * X[:, None, :], axis=0)
    Xty = np.cumsum(X * y[:, None], axis=0)
    theta = np.full((n, 4), np.nan)
    ok = np.arange(1, n) >= p.t0_rule
    theta[1:][ok] = np.linalg.solve(XtX[ok], Xty[ok][:, :, None])[:, :, 0]
    return theta


def model_path(p, pi, g, i, theta, k):
    alpha, rho, b_pi, b_y = theta.T
    return expected_path(i, pi, g, k, alpha, rho, b_pi, b_y, p.a, p.b)


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------


def newey_west_var(u, lags):
    u = u - u.mean()
    n = len(u)
    v = u @ u / n
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        v += 2 * w * (u[L:] @ u[:-L]) / n
    return v / n


def clark_west(y, f_model, f_bench, lags):
    e0 = y - f_bench
    e1 = y - f_model
    adj = e0 ** 2 - (e1 ** 2 - (f_bench - f_model) ** 2)
    tstat = adj.mean() / np.sqrt(newey_west_var(adj, lags))
    r2 = 1 - (e1 @ e1) / (e0 @ e0)
    return tstat, r2


def diebold_mariano(e_rule, e_mkt, lags):
    d = e_rule ** 2 - e_mkt ** 2          # > 0 means the rule is worse
    return d.mean() / np.sqrt(newey_west_var(d, lags))


def criterion1(p, G, m, delta):
    """Out-of-sample: does G_t predict m_{t+delta}(T) - m_t(T), T = t + h?"""
    n = len(G)
    t_idx = np.arange(n - delta)
    y = m[t_idx + delta, p.h - delta] - m[t_idx, p.h]
    Gt = G[t_idx]
    f_model, f_bench, y_out = [], [], []
    for t in range(p.t0_oos, n - delta):
        # pairs whose outcome is known at t: s + delta <= t, and G_s defined
        s = np.arange(p.t0_rule + 1, t - delta + 1)
        s = s[~np.isnan(Gt[s])]
        if len(s) < p.min_pairs:
            continue
        Z = np.column_stack([np.ones(len(s)), Gt[s]])
        coef = np.linalg.lstsq(Z, y[s], rcond=None)[0]
        f_model.append(coef[0] + coef[1] * Gt[t])
        f_bench.append(0.0)
        y_out.append(y[t])
    y_out, f_model, f_bench = map(np.asarray, (y_out, f_model, f_bench))
    tstat, r2 = clark_west(y_out, f_model, f_bench, lags=max(delta - 1, 0) + 1)
    return tstat, r2, len(y_out), coef[1]


def criterion2(p, i, path_rule, m):
    n = len(i)
    t_idx = np.arange(p.t0_oos, n - p.h)
    e_rule = i[t_idx + p.h] - path_rule[t_idx]
    e_mkt = i[t_idx + p.h] - m[t_idx, p.h]
    return diebold_mariano(e_rule, e_mkt, lags=p.h)


def criterion3(p, G, m, mode="threshold"):
    """Pay (receive) the fixed-date forward; hold one month, roll.

    threshold: +1 / -1 when G >= +15 bp / <= -15 bp, else 0
    scaled:    clip(G_t / sd_t(G), -1, 1), sd_t from G's own past (expanding window)"""
    n = len(G)
    t_idx = np.arange(p.t0_oos, n - 1)
    if mode == "threshold":
        pos = np.where(G[t_idx] >= p.gap_threshold, 1.0,
                       np.where(G[t_idx] <= -p.gap_threshold, -1.0, 0.0))
    else:
        sd = np.array([np.nanstd(G[p.t0_rule:t + 1]) for t in t_idx])
        pos = np.clip(G[t_idx] / sd, -1.0, 1.0)
    move = m[t_idx + 1, p.h - 1] - m[t_idx, p.h]          # change of the same-date forward
    pnl_bp = 100 * pos * move - p.cost_bp * np.abs(np.diff(np.r_[0.0, pos]))
    sd = pnl_bp.std(ddof=1)
    sharpe = np.sqrt(12) * pnl_bp.mean() / sd if sd > 0 else 0.0
    return pnl_bp.sum(), sharpe, np.mean(pos != 0)


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------


def one_replication(p, rng):
    pi, g, i, x, z, iz = simulate_states(p, rng)
    theta = recursive_rule(p, pi, g, i)
    path = model_path(p, pi, g, i, theta, p.h)
    theta_z = recursive_rule(p, pi, g, iz)                # the rule omits z
    path_z = model_path(p, pi, g, iz, theta_z, p.h)
    out = {"theta_end": theta[-1]}
    for sc in ("a", "b", "c", "d"):
        if sc == "d":
            ii, pp = iz, path_z
            m = market_curve(p, pi, g, iz, x, sc, z=z)
        else:
            ii, pp = i, path
            m = market_curve(p, pi, g, i, x, sc)
        G = pp - m[:, p.h]
        t1, r2_1, nf1, b1 = criterion1(p, G, m, delta=1)
        t3, r2_3, nf3, b3 = criterion1(p, G, m, delta=3)
        dm = criterion2(p, ii, pp, m)
        pnl, sr, active = criterion3(p, G, m, "threshold")
        pnl_s, sr_s, _ = criterion3(p, G, m, "scaled")
        out[sc] = dict(cw1=t1, r2_1=r2_1, cw3=t3, r2_3=r2_3, b1=b1, b3=b3, dm=dm,
                       pnl=pnl, sharpe=sr, active=active, pnl_s=pnl_s, sharpe_s=sr_s,
                       gap_sd=np.nanstd(G[p.t0_oos:]))
    return out


def main(p: Params = P):
    rng = np.random.default_rng(p.seed)
    t_start = time.time()
    reps = [one_replication(p, rng) for _ in range(p.n_rep)]
    z10 = 1.2816
    summary = {"params": asdict(p), "scenarios": {}}
    for sc, label in (("a", "efficient, no premium, correct rule"),
                      ("d", "efficient, rule omits a factor the market sees"),
                      ("b", "efficient + term premium"),
                      ("c", "under-reaction: 30% of last month's news unpriced")):
        get = lambda k: np.array([r[sc][k] for r in reps])
        cw1, cw3, dm = get("cw1"), get("cw3"), get("dm")
        cw_any = np.maximum(cw1, cw3)
        summary["scenarios"][sc] = {
            "label": label,
            "reject_cw_delta1": float(np.mean(cw1 > z10)),
            "reject_cw_delta3": float(np.mean(cw3 > z10)),
            "reject_cw_either": float(np.mean(cw_any > z10)),
            "median_oos_r2_delta1": float(np.median(get("r2_1"))),
            "median_oos_r2_delta3": float(np.median(get("r2_3"))),
            "median_slope_delta3": float(np.median(get("b3"))),
            "rule_not_worse_dm": float(np.mean(dm <= z10)),
            "rule_better_dm": float(np.mean(dm < -z10)),
            "median_sharpe": float(np.median(get("sharpe"))),
            "share_sharpe_above_0.3": float(np.mean(get("sharpe") > 0.3)),
            "median_pnl_bp": float(np.median(get("pnl"))),
            "median_sharpe_scaled": float(np.median(get("sharpe_s"))),
            "share_sharpe_scaled_above_0.3": float(np.mean(get("sharpe_s") > 0.3)),
            "median_pnl_scaled_bp": float(np.median(get("pnl_s"))),
            "median_active_share": float(np.median(get("active"))),
            "median_gap_sd_bp": float(100 * np.median(get("gap_sd"))),
        }
    th = np.array([r["theta_end"] for r in reps])
    alpha, rho, b_pi, b_y = th.T
    summary["rule_recovery"] = {
        "rho": [float(np.mean(rho)), float(np.std(rho))],
        "phi_pi": [float(np.mean(b_pi / (1 - rho))), float(np.std(b_pi / (1 - rho)))],
        "phi_y": [float(np.mean(b_y / (1 - rho))), float(np.std(b_y / (1 - rho)))],
        "c": [float(np.mean(alpha / (1 - rho))), float(np.std(alpha / (1 - rho)))],
    }
    summary["seconds"] = round(time.time() - t_start, 1)
    # keep raw CW statistics for the figure
    summary["raw_cw1"] = {sc: [float(r[sc]["cw1"]) for r in reps] for sc in ("a", "d", "b", "c")}
    summary["raw_cw3"] = {sc: [float(r[sc]["cw3"]) for r in reps] for sc in ("a", "d", "b", "c")}
    return summary


if __name__ == "__main__":
    res = main()
    with open("mc_results.json", "w") as fh:
        json.dump(res, fh, indent=1)
    show = {k: v for k, v in res.items() if not k.startswith("raw_")}
    print(json.dumps(show, indent=1))
