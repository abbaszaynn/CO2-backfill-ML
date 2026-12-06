"""Reanalysis of the measured data of Hussain et al. (2025): every number, table and figure input of the paper.

Run from the repository root, after paper/digitize_jcp2025.py:
    python paper/analysis_jcp2025.py            (about 10-15 minutes)
Outputs in paper/outputs_measured/: results.xlsx (tables), numbers.json (values quoted in the text) and
arrays.npz (curves and draws used by manuscript/make_figures.py). The analysis plan is paper/ANALYSIS_PLAN.md.
Seeds are fixed throughout.
"""
import os, json, time, warnings
import numpy as np, pandas as pd
from scipy import stats, optimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "paper", "outputs_measured")
os.makedirs(OUT, exist_ok=True)
GRID = np.round(np.arange(0, 20.0001, 0.05), 2)
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)

# ============================== data ==============================
ucs = pd.read_csv(os.path.join(DATA, "jcp2025_ucs_specimens.csv"))
fresh = pd.read_csv(os.path.join(DATA, "jcp2025_fresh_and_depth.csv"))
tga = pd.read_csv(os.path.join(DATA, "jcp2025_tga_curves.csv"))
t_all, y_all = ucs.co2_time_min.values.astype(float), ucs.ucs_mpa.values.astype(float)
TIMES = np.sort(ucs.co2_time_min.unique())

def pooled_var(t, y):
    d = pd.DataFrame({"t": t, "y": y}); g = d.groupby("t").y
    ss = ((d.y - g.transform("mean")) ** 2).sum(); return ss / (len(d) - g.ngroups), len(d) - g.ngroups

# ============================== GP (universal kriging, Matern 5/2) ==============================
def matern52(a, b, ell, sf2):
    r = np.abs(a[:, None] - b[None, :]) / ell
    return sf2 * (1 + np.sqrt(5) * r + 5 / 3 * r ** 2) * np.exp(-np.sqrt(5) * r)

class GP:
    """GP with a linear-in-parameters mean (flat prior on its coefficients), i.e. universal kriging.
    trend='const' is an ordinary GP with constant mean; trend='quad' adds t and t^2.
    Hyperparameters (signal variance, length scale, noise variance) maximise the restricted marginal
    likelihood, with bounds fixed in advance: noise >= noise_frac x pooled replicate variance, length >= ell_min."""
    def __init__(self, trend="const", ell_min=2.0, noise_frac=0.5, noise_fixed=None, restarts=12, seed=0):
        self.trend, self.ell_min, self.noise_frac, self.noise_fixed = trend, ell_min, noise_frac, noise_fixed
        self.restarts, self.seed = restarts, seed
    def H(self, t):
        t = np.asarray(t, float) / 20.0
        return np.vstack([np.ones_like(t)] + ([t, t ** 2] if self.trend == "quad" else []))
    def _parts(self, th, t, y):
        sf2, ell, sn2 = np.exp(th)
        K = matern52(t, t, ell, sf2) + (sn2 + 1e-8) * np.eye(len(t))
        L = np.linalg.cholesky(K); H = self.H(t)
        Ki = lambda v: np.linalg.solve(L.T, np.linalg.solve(L, v))
        KiH, Kiy = Ki(H.T), Ki(y)
        A = H @ KiH; LA = np.linalg.cholesky(A)
        beta = np.linalg.solve(A, H @ Kiy)
        return L, LA, KiH, Kiy, beta, A
    def nlml(self, th, t, y):
        try: L, LA, KiH, Kiy, beta, A = self._parts(th, t, y)
        except np.linalg.LinAlgError: return 1e10
        r = y - self.H(t).T @ beta
        quad = r @ np.linalg.solve(L.T, np.linalg.solve(L, r))
        n, m = len(t), A.shape[0]
        return 0.5 * quad + np.log(np.diag(L)).sum() + np.log(np.diag(LA)).sum() + 0.5 * (n - m) * np.log(2 * np.pi)
    def fit(self, t, y, pooled=None):
        t, y = np.asarray(t, float), np.asarray(y, float)
        self.mu, self.sd = y.mean(), y.std()
        z = (y - self.mu) / self.sd
        if pooled is None: pooled = pooled_var(t, y)[0]
        nmin = max(self.noise_frac * pooled / self.sd ** 2, 1e-4)
        if self.noise_fixed is not None:
            lo_n = hi_n = np.log(self.noise_fixed / self.sd ** 2)
        else:
            lo_n, hi_n = np.log(nmin), np.log(2.0)
        bounds = [(np.log(0.01), np.log(25.0)), (np.log(self.ell_min), np.log(60.0)), (lo_n, hi_n + 1e-9)]
        rng = np.random.default_rng(self.seed)
        best = None
        for k in range(self.restarts):
            x0 = [rng.uniform(*b) for b in bounds]
            res = optimize.minimize(self.nlml, x0, args=(t, z), method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun: best = res
        self.th, self.t, self.z = best.x, t, z
        self.L, self.LA, self.KiH, self.Kiz, self.beta, self.A = self._parts(best.x, t, z)
        self.nll = best.fun
        return self
    @property
    def hyper(self):
        sf2, ell, sn2 = np.exp(self.th)
        return {"signal_sd_MPa": np.sqrt(sf2) * self.sd, "length_min": ell, "noise_sd": np.sqrt(sn2) * self.sd}
    def posterior(self, ts, full=False):
        ts = np.asarray(ts, float); sf2, ell, sn2 = np.exp(self.th)
        ks = matern52(self.t, ts, ell, sf2); Hs = self.H(ts); H = self.H(self.t)
        Ki = lambda v: np.linalg.solve(self.L.T, np.linalg.solve(self.L, v))
        Kiks = Ki(ks)
        mean = ks.T @ (self.Kiz - self.KiH @ self.beta) + Hs.T @ self.beta
        R = Hs - H @ Kiks
        if full:
            cov = matern52(ts, ts, ell, sf2) - ks.T @ Kiks + R.T @ np.linalg.solve(self.A, R)
            return mean * self.sd + self.mu, cov * self.sd ** 2
        var = sf2 - np.sum(ks * Kiks, 0) + np.sum(R * np.linalg.solve(self.A, R), 0)
        return mean * self.sd + self.mu, np.maximum(var, 1e-12) * self.sd ** 2
    def noise_var(self): return np.exp(self.th[2]) * self.sd ** 2
    def predict(self, ts):
        m, v = self.posterior(ts); return m, np.sqrt(v + self.noise_var())
    def draws(self, ts, n, rng):
        m, C = self.posterior(ts, full=True)
        Lc = np.linalg.cholesky(C + 1e-9 * np.eye(len(ts)) * max(C.diagonal().mean(), 1e-12))
        return m[None, :] + (Lc @ rng.standard_normal((len(ts), n))).T

FLOORS = [1.0, 2.0, 3.0, 5.0]
def select_floor(t, y, trend, noise_frac=0.5):
    """Length-scale floor chosen by inner leave-one-time-out log predictive density (training data only)."""
    best, scores = None, {}
    for f in FLOORS:
        lpd = 0.0
        for tt in np.unique(t):
            tr = t != tt
            g = GP(trend, f, noise_frac, restarts=4).fit(t[tr], y[tr])
            m, s = g.predict(t[~tr]); lpd += stats.norm.logpdf(y[~tr], m, s).sum()
        scores[f] = lpd
        if best is None or lpd > scores[best]: best = f
    return best, scores

class GPModel:
    def __init__(self, trend): self.trend = trend
    def fit(self, t, y):
        self.floor, _ = select_floor(t, y, self.trend)
        self.g = GP(self.trend, self.floor).fit(t, y); return self
    def predict(self, ts): return self.g.predict(ts)
    def curve(self, ts): return self.g.posterior(ts)[0]

# ============================== curve fits ==============================
class Poly:
    def __init__(self, deg): self.deg = deg
    def X(self, t): return np.vander(np.asarray(t, float) / 20.0, self.deg + 1)
    def fit(self, t, y):
        X = self.X(t); self.b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ self.b; self.dof = len(y) - X.shape[1]; self.s2 = r @ r / self.dof
        self.XtXi = np.linalg.inv(X.T @ X); return self
    def curve(self, ts): return self.X(ts) @ self.b
    def predict(self, ts):
        X = self.X(ts); v = self.s2 * (1 + np.sum(X @ self.XtXi * X, 1))
        return X @ self.b, np.sqrt(v)

def gauss_f(t, a, b, c, w): return a + b * np.exp(-(t - c) ** 2 / (2 * w ** 2))
class GaussPeak:
    """Peak function used by Hussain et al. (2026b): baseline plus a Gaussian bump."""
    def fit(self, t, y):
        g = pd.Series(y).groupby(t).mean()
        p0 = [g.min(), g.max() - g.min(), g.idxmax(), 5.0]
        bnds = ([-5, 0, -10, 0.3], [10, 10, 30, 40])
        self.p, cov = optimize.curve_fit(gauss_f, t, y, p0=p0, bounds=bnds, maxfev=20000)
        r = y - gauss_f(t, *self.p); self.dof = len(y) - 4; self.s2 = r @ r / self.dof
        J = self.jac(t); self.JtJi = np.linalg.pinv(J.T @ J); return self
    def jac(self, t, eps=1e-6):
        t = np.asarray(t, float)
        return np.column_stack([(gauss_f(t, *(self.p + eps * np.eye(4)[k])) - gauss_f(t, *(self.p - eps * np.eye(4)[k]))) / (2 * eps) for k in range(4)])
    def curve(self, ts): return gauss_f(np.asarray(ts, float), *self.p)
    def predict(self, ts):
        J = self.jac(ts); v = self.s2 * (1 + np.sum(J @ self.JtJi * J, 1)); return self.curve(ts), np.sqrt(v)

# ============================== learned benchmarks (one input: t) ==============================
def tuned(make, grid):
    class M:
        def fit(self, t, y):
            best = None
            for p in grid:
                err = 0.0
                for tt in np.unique(t):
                    tr = t != tt
                    m = make(**p).fit(t[tr, None] / 20, y[tr]); err += np.sum((y[~tr] - m.predict(t[~tr, None] / 20)) ** 2)
                if best is None or err < best[0]: best = (err, p)
            self.p = best[1]; self.m = make(**self.p).fit(t[:, None] / 20, y); return self
        def curve(self, ts): return self.m.predict(np.asarray(ts, float)[:, None] / 20)
        predict = None
    return M

class Scaled:
    def __init__(self, base): self.base = base
    def fit(self, X, y): self.a, self.s = y.mean(), y.std(); self.base.fit(X, (y - self.a) / self.s); return self
    def predict(self, X): return self.base.predict(X) * self.s + self.a

class Linear:
    def fit(self, t, y): self.p = Poly(1).fit(t, y); return self
    def curve(self, ts): return self.p.curve(ts)
    def predict(self, ts): return self.p.predict(ts)

def model_set():
    return {
        "Linear regression": lambda: Linear(),
        "Quadratic fit": lambda: Poly(2),
        "Cubic fit": lambda: Poly(3),
        "Gaussian-peak fit": lambda: GaussPeak(),
        "Random forest": lambda: tuned(lambda **p: RandomForestRegressor(n_estimators=300, random_state=0, **p),
                                       [{"min_samples_leaf": l, "max_depth": d} for l in (1, 3, 6) for d in (None, 3)])(),
        "XGBoost": lambda: tuned(lambda **p: XGBRegressor(random_state=0, verbosity=0, **p),
                                 [{"learning_rate": lr, "max_depth": d, "n_estimators": n} for lr in (0.05, 0.2) for d in (2, 3) for n in (100, 300)])(),
        "SVR": lambda: tuned(lambda **p: Scaled(SVR(kernel="rbf", epsilon=0.05, **p)),
                             [{"C": c, "gamma": g} for c in (1, 10, 100) for g in (0.3, 3, 30)])(),
        "MLP": lambda: tuned(lambda **p: Scaled(MLPRegressor(solver="lbfgs", max_iter=5000, random_state=0, **p)),
                             [{"hidden_layer_sizes": h, "alpha": a} for h in ((16,), (32, 16)) for a in (1e-3, 1e-1)])(),
        "GP": lambda: GPModel("const"),
        "GP with quadratic trend": lambda: GPModel("quad"),
    }

def metrics(y, p, lo=None, hi=None, alpha=0.05):
    yb = y.mean()
    d = {"R2": 1 - np.sum((y - p) ** 2) / np.sum((y - yb) ** 2), "RMSE": np.sqrt(np.mean((y - p) ** 2)),
         "MAE": np.mean(np.abs(y - p)),
         "IA": 1 - np.sum((y - p) ** 2) / np.sum((np.abs(p - yb) + np.abs(y - yb)) ** 2)}
    if lo is not None:
        d["PICP95"] = np.mean((y >= lo) & (y <= hi)); d["MPIW95"] = np.mean(hi - lo)
        d["IS95"] = np.mean((hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi))
    return d

def peak_of(m):
    c = m.curve(GRID); return GRID[np.argmax(c)], c

# ============================== analyses ==============================
def audit():
    g = ucs.groupby("co2_time_min").ucs_mpa
    tab = pd.DataFrame({"n": g.size(), "mean_MPa": g.mean(), "SD_MPa": g.std(ddof=1)})
    tab["CV_pct"] = 100 * tab.SD_MPa / tab.mean_MPa
    sp2, dof = pooled_var(t_all, y_all)
    groups = [g.get_group(t).values for t in TIMES]
    F, pF = stats.f_oneway(*groups)
    lof = {}
    for name, m in [("Quadratic fit", Poly(2)), ("Cubic fit", Poly(3)), ("Gaussian-peak fit", GaussPeak())]:
        m.fit(t_all, y_all)
        ss_res = np.sum((y_all - m.curve(t_all)) ** 2); ss_pe = sp2 * dof
        p = {"Quadratic fit": 3, "Cubic fit": 4, "Gaussian-peak fit": 4}[name]
        df_lof = len(TIMES) - p; Flof = ((ss_res - ss_pe) / df_lof) / sp2
        lof[name] = {"F_lack_of_fit": Flof, "df": f"{df_lof},{dof}", "p": 1 - stats.f.cdf(Flof, df_lof, dof),
                     "R2_specimens": 1 - ss_res / np.sum((y_all - y_all.mean()) ** 2)}
    welch = {}
    for a, b in [(10, 8), (10, 5), (10, 15), (10, 2)]:
        r = stats.ttest_ind(g.get_group(a), g.get_group(b), equal_var=False)
        welch[f"{a} vs {b} min"] = {"diff_MPa": g.get_group(a).mean() - g.get_group(b).mean(), "p": r.pvalue}
    flags = []
    for t in TIMES:
        v = g.get_group(t).values
        for i, x in enumerate(v):
            others = np.delete(v, i)
            if abs(x - v.mean()) > 2 * np.sqrt(sp2): flags.append((t, i + 1, x))
    return tab, sp2, dof, F, pF, pd.DataFrame(lof).T, pd.DataFrame(welch).T, flags

def loto(t, y, names=None):
    rows, preds = [], {}
    for name, make in model_set().items():
        if names and name not in names: continue
        p, lo, hi = np.zeros(len(y)), np.full(len(y), np.nan), np.full(len(y), np.nan)
        for tt in np.unique(t):
            te = t == tt
            m = make().fit(t[~te], y[~te])
            if m.predict is not None:
                mu, s = m.predict(t[te]); p[te] = mu
                lo[te], hi[te] = mu - 1.96 * s, mu + 1.96 * s
            else:
                p[te] = m.curve(t[te])
        has = not np.isnan(lo).any()
        inner = (t > 0) & (t < 20)
        r = {"model": name, **metrics(y, p, lo if has else None, hi if has else None),
             "RMSE interior": np.sqrt(np.mean((y[inner] - p[inner]) ** 2))}
        rows.append(r); preds[name] = (p, lo, hi)
        log(f"LOTO {name}: RMSE {r['RMSE']:.3f}")
    return pd.DataFrame(rows).set_index("model"), preds

def random_split(t, y):
    out = []
    fixed = {"Quadratic fit": lambda: Poly(2), "Cubic fit": lambda: Poly(3), "Gaussian-peak fit": lambda: GaussPeak(),
             "Linear regression": lambda: Linear(),
             "Random forest": lambda: _Fixed(RandomForestRegressor(n_estimators=300, min_samples_leaf=1, random_state=0)),
             "XGBoost": lambda: _Fixed(XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, verbosity=0)),
             "SVR": lambda: _Fixed(Scaled(SVR(C=10, gamma=3, epsilon=0.05))),
             "MLP": lambda: _Fixed(Scaled(MLPRegressor(hidden_layer_sizes=(16,), solver="lbfgs", alpha=1e-3, max_iter=5000, random_state=0))),
             "GP": lambda: _GPfixed("const"), "GP with quadratic trend": lambda: _GPfixed("quad")}
    for name, make in fixed.items():
        r2 = []
        for seed in range(10):
            p = np.zeros(len(y))
            for tr, te in KFold(5, shuffle=True, random_state=seed).split(t):
                p[te] = make().fit(t[tr], y[tr]).curve(t[te])
            r2.append(metrics(y, p)["R2"])
        out.append({"model": name, "R2 random split (mean)": np.mean(r2), "R2 random split (SD)": np.std(r2)})
    return pd.DataFrame(out).set_index("model")

class _Fixed:
    def __init__(self, m): self.m = m
    def fit(self, t, y): self.m.fit(t[:, None] / 20, y); return self
    def curve(self, ts): return self.m.predict(np.asarray(ts, float)[:, None] / 20)
class _GPfixed:
    def __init__(self, trend): self.trend = trend
    def fit(self, t, y): self.g = GP(self.trend, 2.0, restarts=6).fit(t, y); return self
    def curve(self, ts): return self.g.posterior(ts)[0]

def peak_tests(t, y):
    rows, curves = [], {}
    for name, make in model_set().items():
        r = {"model": name}
        for label, hide in [("hide 10", [10]), ("hide 8+10", [8, 10]), ("hide 10+15", [10, 15])]:
            keep = ~np.isin(t, hide)
            tp, c = peak_of(make().fit(t[keep], y[keep]))
            r[label] = tp; curves[(name, label)] = c
        rows.append(r); log(f"peak test {name}")
    return pd.DataFrame(rows).set_index("model"), curves

def boot_tstar(make, t, y, B=2000, seed=1):
    rng = np.random.default_rng(seed); out = []
    idx = {tt: np.where(t == tt)[0] for tt in np.unique(t)}
    for b in range(B):
        sel = np.concatenate([rng.choice(v, len(v), replace=True) for v in idx.values()])
        try: out.append(peak_of(make().fit(t[sel], y[sel]))[0])
        except Exception: pass
    return np.array(out)

def summ(d):
    return {"median": float(np.median(d)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}

def main():
    rng = np.random.default_rng(42)
    R, NUM, ARR = {}, {}, {}

    # ---- 1. audit ----
    tab, sp2, dof, F, pF, lof, welch, flags = audit()
    R["UCS by time"], R["Lack of fit"], R["Welch tests"] = tab, lof, welch
    NUM.update({"n_specimens": len(y_all), "n_times": len(TIMES), "pooled_sd": float(np.sqrt(sp2)), "pooled_dof": int(dof),
                "anova_F": float(F), "anova_p": float(pF), "cv_min": float(tab.CV_pct.min()), "cv_max": float(tab.CV_pct.max()),
                "cv_median": float(tab.CV_pct.median()), "flags": [list(map(float, f)) for f in flags],
                "pure_error_rmse": float(np.sqrt(sp2 * dof / len(y_all)))})
    log("audit done")

    # ---- 2. validation ----
    cache_csv, cache_npz = os.path.join(OUT, "_loto_cache.csv"), os.path.join(OUT, "_loto_cache.npz")
    import hashlib  # the cache is reused only for identical data; delete both files after changing a model setting
    key = hashlib.sha1(t_all.tobytes() + y_all.tobytes()).hexdigest()
    C = np.load(cache_npz) if os.path.exists(cache_npz) and os.path.exists(cache_csv) else None
    if C is not None and "key" in C and str(C["key"]) == key:
        lt = pd.read_csv(cache_csv, index_col=0)
        preds = {n: (C["pred"][i], C["lo"][i], C["hi"][i]) for i, n in enumerate(C["names"])}
        log("LOTO loaded from cache")
    else:
        lt, preds = loto(t_all, y_all)
        lt.to_csv(cache_csv)
        np.savez(cache_npz, key=np.array(key), names=np.array(list(preds)), pred=np.array([preds[k][0] for k in preds]),
                 lo=np.array([preds[k][1] for k in preds]), hi=np.array([preds[k][2] for k in preds]))
    rs = random_split(t_all, y_all)
    lt = lt.join(rs)
    R["LOTO"] = lt
    ARR["loto_names"] = np.array(list(preds)); ARR["loto_pred"] = np.array([preds[k][0] for k in preds])
    ARR["loto_lo"] = np.array([preds[k][1] for k in preds]); ARR["loto_hi"] = np.array([preds[k][2] for k in preds])

    pk, pcurves = peak_tests(t_all, y_all)
    R["Peak hold-out"] = pk
    for (name, label), c in pcurves.items():
        if name in ("Quadratic fit", "Gaussian-peak fit", "GP", "GP with quadratic trend", "SVR", "Random forest"):
            ARR[f"peak|{name}|{label}"] = c

    # ---- 3. final models and optimum ----
    gp_choice = min(["GP", "GP with quadratic trend"], key=lambda k: lt.loc[k, "IS95"])
    NUM["gp_choice"] = gp_choice
    trend = "quad" if gp_choice != "GP" else "const"
    finals, tstar = {}, {}
    for name, tr in [("GP", "const"), ("GP with quadratic trend", "quad")]:
        floor, sc = select_floor(t_all, y_all, tr)
        g = GP(tr, floor, restarts=20).fit(t_all, y_all)
        finals[name] = g
        D = g.draws(GRID, 4000, rng)
        tstar[name] = GRID[np.argmax(D, 1)]
        NUM[f"hyper|{name}"] = {**g.hyper, "floor_min": floor, "floor_scores": sc}
        m, v = g.posterior(GRID); ARR[f"final_mean|{name}"] = m; ARR[f"final_sd|{name}"] = np.sqrt(v)
        Dt = g.draws(TIMES, 4000, rng)
        NUM[f"p_best|{name}"] = {f"{tt:g}": float(np.mean(np.argmax(Dt, 1) == i)) for i, tt in enumerate(TIMES)}
        ARR[f"tstar|{name}"] = tstar[name]
    for name, make in [("Quadratic fit", lambda: Poly(2)), ("Cubic fit", lambda: Poly(3)), ("Gaussian-peak fit", lambda: GaussPeak())]:
        m = make().fit(t_all, y_all); ARR[f"final_mean|{name}"] = m.curve(GRID)
        tstar[name] = boot_tstar(make, t_all, y_all); ARR[f"tstar|{name}"] = tstar[name]
        log(f"bootstrap {name}")
    opt = pd.DataFrame({k: {**summ(v), "width": summ(v)["hi"] - summ(v)["lo"],
                            "P(8<=t*<=12)": float(np.mean((v >= 8) & (v <= 12)))} for k, v in tstar.items()}).T
    for k in ["Quadratic fit", "Cubic fit", "Gaussian-peak fit"]:
        opt.loc[k, "point"] = peak_of({"Quadratic fit": Poly(2), "Cubic fit": Poly(3), "Gaussian-peak fit": GaussPeak()}[k].fit(t_all, y_all))[0]
    for k in ["GP", "GP with quadratic trend"]:
        opt.loc[k, "point"] = GRID[np.argmax(ARR[f"final_mean|{k}"])]
        opt.loc[k, "UCS at point"] = float(ARR[f"final_mean|{k}"].max())
    R["Optimum"] = opt
    G = finals[gp_choice]
    gm, gv = G.posterior(GRID)
    NUM["ucs_max_pred"] = float(gm.max()); NUM["ucs_max_pred_sd"] = float(np.sqrt(gv[np.argmax(gm)]))
    log("optimum done")

    # sensitivity of t* for the chosen GP
    sens = []
    def add(label, t, y, floor=None, nf=0.5):
        f = floor if floor is not None else select_floor(t, y, trend, nf)[0]
        g = GP(trend, f, nf, restarts=12).fit(t, y)
        d = GRID[np.argmax(g.draws(GRID, 3000, np.random.default_rng(7)), 1)]
        s = summ(d); sens.append({"case": label, "floor_min": f, **s, "width": s["hi"] - s["lo"]})
    add("Primary data", t_all, y_all)
    alt = ucs.ucs_mpa.where(ucs.co2_time_min != 20, ucs.ucs_mpa_fig10_top).values
    add("20 min: top-panel values of Fig. 10", t_all, alt)
    k = t_all != 20; add("20 min excluded", t_all[k], y_all[k])
    k = t_all != 0; add("0 min (no CO2) excluded", t_all[k], y_all[k])
    for f in FLOORS: add(f"length-scale floor {f:g} min", t_all, y_all, floor=f)
    for nf in (0.25, 1.0): add(f"noise floor {nf:g} x pooled variance", t_all, y_all, nf=nf)
    R["Optimum sensitivity"] = pd.DataFrame(sens).set_index("case")
    log("sensitivity done")

    # ---- 4. feasibility: UCS requirement and initial setting time >= 120 min ----
    f2 = fresh[fresh.co2_time_min > 0]
    ctrl = fresh[fresh.co2_time_min == 0].initial_setting_min.values
    ist_noise = float(np.var(ctrl, ddof=1))
    gi = GP("const", 2.0, noise_fixed=ist_noise, restarts=20).fit(f2.co2_time_min.values.astype(float), f2.initial_setting_min.values.astype(float))
    tg = GRID[GRID >= 0.5]
    im, iv = gi.posterior(tg)
    p_ist = stats.norm.sf(120, im, np.sqrt(iv))
    um, uv = G.posterior(tg)
    reqs = np.round(np.arange(1.0, 2.601, 0.05), 2)
    p_ucs = np.array([stats.norm.sf(r, um, np.sqrt(uv)) for r in reqs])
    ARR.update({"feas_t": tg, "ist_mean": im, "ist_sd": np.sqrt(iv), "p_ist": p_ist, "feas_req": reqs, "p_ucs": p_ucs,
                "ucs_mean_feas": um, "ucs_sd_feas": np.sqrt(uv)})
    NUM["ist_noise_sd"] = float(np.sqrt(ist_noise)); NUM["ist_hyper"] = gi.hyper
    NUM["p_ist_at"] = {f"{x:g}": float(p_ist[np.argmin(abs(tg - x))]) for x in (2, 5, 8, 9, 10, 11, 12, 15)}
    rows = []
    for r in (1.0, 1.5, 2.0, 2.1, 2.2, 2.3):
        ok = (stats.norm.sf(r, um, np.sqrt(uv)) >= 0.95) & (p_ist >= 0.95)
        okc = ok
        if ok.any():
            seg = tg[ok]
            best = tg[ok][np.argmax(um[ok])]
            rows.append({"UCS_req_MPa": r, "feasible_from": seg.min(), "feasible_to": seg.max(), "feasible_minutes": ok.sum() * 0.05,
                         "best_t": best, "UCS_at_best": um[tg == best][0], "P_UCS_at_best": stats.norm.sf(r, um[tg == best], np.sqrt(uv[tg == best]))[0],
                         "P_IST_at_best": p_ist[tg == best][0]})
        else:
            rows.append({"UCS_req_MPa": r, "feasible_from": np.nan})
    R["Feasible window"] = pd.DataFrame(rows).set_index("UCS_req_MPa")
    log("feasibility done")

    # ---- 5. carbon accounting ----
    rho_t, rho_c, solids = 2.65, 3.10, 0.75            # tailings SG (source); WPC SG (assumed); solids mass fraction
    cf = 1 / 9                                          # cement fraction of solids at c/t 1:8
    rho_s = 1 / (cf / rho_c + (1 - cf) / rho_t)
    rho_slurry = 1 / (solids / rho_s + (1 - solids) / 1.0)
    vol = np.pi * 2.5 ** 2 * 10.0                       # cm3, phi 50 x 100 mm
    m_cyl, m_cyl_solids = rho_slurry * vol, rho_slurry * vol * solids
    def step(name, a=550, b=750): return float(np.interp(a, tga.temperature_C, tga[name]) - np.interp(b, tga.temperature_C, tga[name]))
    unc = float(tga[["B-0_line_px", "B-5_line_px", "B-10_line_px"]].median().mean())
    rows = []
    for tt, name, rep in [(0, "B-0", 4.2), (5, "B-5", 5.8), (10, "B-10", 6.5)]:
        mdel = 1.80 * 1.0 * tt
        rows.append({"t_inj_min": tt, "CO2_delivered_g": mdel, "reported_uptake_wt": rep, "reported_net_wt": rep - 4.2,
                     "TGA_step_550_750_wt": step(name), "TGA_net_wt": step(name) - step("B-0"),
                     "TGA_step_500_750_wt": step(name, 500), "max_uptake_1cyl_wt": 100 * mdel / m_cyl_solids,
                     "max_uptake_3cyl_wt": 100 * mdel / (3 * m_cyl_solids), "max_uptake_6cyl_wt": 100 * mdel / (6 * m_cyl_solids)})
    cb = pd.DataFrame(rows).set_index("t_inj_min")
    for n in (1, 3, 6):
        cb[f"eta_reported_net_{n}cyl_pct"] = np.where(cb.CO2_delivered_g > 0, cb.reported_net_wt / 100 * n * m_cyl_solids / cb.CO2_delivered_g.replace(0, np.nan) * 100, np.nan)
        cb[f"eta_TGA_net_{n}cyl_pct"] = np.where(cb.CO2_delivered_g > 0, cb.TGA_net_wt / 100 * n * m_cyl_solids / cb.CO2_delivered_g.replace(0, np.nan) * 100, np.nan)
    full = pd.DataFrame({"t_inj_min": TIMES, "CO2_delivered_g": 1.80 * TIMES})
    for n in (1, 3, 6): full[f"max_uptake_{n}cyl_wt"] = 100 * full.CO2_delivered_g / (n * m_cyl_solids)
    R["Carbon (TGA times)"], R["Carbon (all times)"] = cb, full.set_index("t_inj_min")
    cao_c, so3_c, cao_t = 57.5, 4.4, 5.3
    stein_c = 0.785 * (cf * cao_c - 0.7 * cf * so3_c)
    stein_ct = stein_c + 0.785 * (1 - cf) * cao_t
    NUM.update({"rho_slurry": rho_slurry, "m_cyl_g": m_cyl, "m_cyl_solids_g": m_cyl_solids, "steinour_cement": stein_c,
                "steinour_cement_tailings": stein_ct, "tga_line_wt": unc / abs(1 / (5 / 205.83)) if False else None})
    ppp = 205.83 / 5.0
    NUM["tga_read_unc_wt"] = float(unc / ppp / 2)            # half the line thickness, in wt%
    depth = fresh.dropna(subset=["carbonation_depth_mm"])
    depth = depth.assign(shell_fraction=1 - ((25 - depth.carbonation_depth_mm) / 25) ** 2)
    R["Carbonation depth"] = depth.set_index("sample")[["co2_time_min", "carbonation_depth_mm", "carbonation_depth_sd_mm", "shell_fraction"]]
    log("carbon done")

    # ---- 6. value of information ----
    base = GP(trend, NUM[f"hyper|{gp_choice}"]["floor_min"], restarts=1)
    base.th, base.mu, base.sd = G.th.copy(), G.mu, G.sd
    VG = np.round(np.arange(0, 20.0001, 0.1), 2)
    def width_after(extra_t, extra_y_sets, S=500, seed=3):
        ws = []
        for ey in extra_y_sets:
            g = GP(trend, 1.0); g.th = G.th
            t2 = np.concatenate([t_all, extra_t]); y2 = np.concatenate([y_all, ey])
            g.t, g.mu, g.sd = t2, G.mu, G.sd; g.z = (y2 - g.mu) / g.sd
            g.L, g.LA, g.KiH, g.Kiz, g.beta, g.A = g._parts(g.th, t2, g.z)
            d = VG[np.argmax(g.draws(VG, S, np.random.default_rng(seed)), 1)]
            ws.append(np.percentile(d, 97.5) - np.percentile(d, 2.5))
        return float(np.mean(ws))
    d0 = VG[np.argmax(G.draws(VG, 500, np.random.default_rng(3)), 1)]
    w0 = float(np.percentile(d0, 97.5) - np.percentile(d0, 2.5))
    sn = np.sqrt(G.noise_var()); vrng = np.random.default_rng(11)
    cands = np.round(np.arange(0.5, 20.0001, 0.5), 2)
    def sims(ts, M=60):
        m, C = G.posterior(np.array(ts), full=True)
        Lc = np.linalg.cholesky(C + 1e-10 * np.eye(len(ts)))
        out = []
        for _ in range(M):
            f = m + Lc @ vrng.standard_normal(len(ts))
            out.append(np.repeat(f, 3) + sn * vrng.standard_normal(3 * len(ts)))
        return out
    vw = []
    for c in cands:
        vw.append(width_after(np.repeat([c], 3), sims([c])))
    vw = np.array(vw)
    ARR.update({"voi_t": cands, "voi_width": vw, "voi_w0": w0})
    batch = []
    chosen = []
    for k in range(3):
        best = None
        for c in cands:
            if c in chosen: continue
            ts = chosen + [c]
            w = width_after(np.repeat(ts, 3), sims(ts, 40))
            if best is None or w < best[1]: best = (c, w)
        chosen.append(best[0]); batch.append({"step": k + 1, "added_time_min": best[0], "expected_width_min": best[1]})
        log(f"VOI batch step {k + 1}: {best}")
    R["Next experiments"] = pd.DataFrame(batch).set_index("step")
    NUM["voi_w0"] = w0; NUM["voi_best_single"] = {"t": float(cands[np.argmin(vw)]), "width": float(vw.min())}
    NUM["voi_at"] = {f"{c:g}": float(w) for c, w in zip(cands, vw)}
    log("VOI done")

    # ---- save ----
    json.dump(NUM, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=float)
    np.savez(os.path.join(OUT, "arrays.npz"), **ARR)
    with pd.ExcelWriter(os.path.join(OUT, "results.xlsx")) as xw:
        for k, v in R.items(): v.to_excel(xw, sheet_name=k[:31])
    for k, v in R.items():
        print(f"\n=== {k} ===\n{v.round(4).to_string()}")
    print(json.dumps({k: v for k, v in NUM.items() if not k.startswith("voi_at")}, indent=1, default=float))
    log("finished")

if __name__ == "__main__":
    main()
