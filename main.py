import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT_DIR, exist_ok=True)
from scipy.optimize import minimize
from scipy.signal import find_peaks


G, RHO = 9.81, 1.2

CAR = dict(
    mass=800.0,
    CdA=1.1,
    b_max=4.5 * G,
    a_trac=1.3 * G,
    crr=0.015,
)

P_TOTAL_REAL = 740e3

PU26 = dict(
    P_ice=400e3,
    P_k_max=350e3,
    taper_start=290 / 3.6,
    taper_end=355 / 3.6,
    E_harvest_max=8.5e6,
    soc_max=4.0e6,
    soc_start=2.0e6,
    eta=0.9,
)

DS = 5.0


TI_BASE = "https://raw.githubusercontent.com/TracingInsights/{year}/main/{gp} Grand Prix/{session}/"

def load_track_tracinginsights(year, gp, session="Qualifying"):
    """Fastest lap of the session from the free TracingInsights GitHub archive.
    (FastF1 itself now needs a paid F1TV login, so we use this public mirror instead.)
    Data is unofficial - personal / research use only."""
    import requests
    from urllib.parse import quote
    base = TI_BASE.format(year=year, gp=gp, session=session)
    get = lambda path: requests.get(quote(base + path, safe=":/"), timeout=30).json()

    best = (np.inf, None, None)
    for drv in get("drivers.json")["drivers"]:
        code = drv["driver"]
        try:
            lt = get(f"{code}/laptimes.json")
        except Exception:
            continue
        deleted = lt.get("del", [False] * len(lt["lap"]))
        for t, lap, dl in zip(lt["time"], lt["lap"], deleted):
            if isinstance(t, (int, float)) and not dl and t < best[0]:
                best = (t, code, lap)

    lap_time, code, lap = best
    tel = get(f"{code}/{lap}_tel.json")["tel"]
    d_raw = np.array(tel["distance"], dtype=float)
    v_raw = np.array(tel["speed"], dtype=float) / 3.6
    keep = np.r_[True, np.diff(d_raw) > 0]
    d_raw, v_raw = d_raw[keep], v_raw[keep]
    thr_raw = np.array(tel["throttle"], dtype=float)[keep]
    d = np.arange(0, d_raw[-1], DS)
    v = np.interp(d, d_raw, v_raw)
    thr = np.interp(d, d_raw, thr_raw)
    return dict(name=f"{gp} {year} ({code} lap {lap})", d=d, v_real=v,
                throttle=thr, lap_time_real=lap_time)


def make_synthetic_track(name, pieces, seed=0):
    """pieces = list of (straight length m, apex speed km/h). Creates fake 'telemetry'."""
    length = sum(p[0] for p in pieces)
    d = np.arange(0, length, DS)
    v_lim = np.full(len(d), np.inf)
    pos = 0
    for L, apex in pieces:
        pos += L
        v_lim[min(int(pos / DS), len(d) - 1)] = apex / 3.6
    track = dict(name=name + " (synthetic)", d=d, v_lim=v_lim, v0=pieces[-1][1] / 3.6)
    v, t, _ = simulate_power_only(track, CAR, P_TOTAL_REAL)
    rng = np.random.default_rng(seed)
    track["v_real"] = v + rng.normal(0, 0.5, len(v))
    track["lap_time_real"] = t
    return track


def find_corners(track, prominence=4.0, full_throttle=95.0):
    """Speed limits for the simulation.
    * Real data: wherever the real driver was NOT at full throttle (braking or cornering),
      the car was grip-limited, so we use the real speed as the limit there.
      Only full-throttle (power-limited) sections are simulated - that is where
      engine + electric power decide the speed, so that is where deployment matters.
    * Synthetic data (no throttle channel): only the corner apex speeds are limits.
    Corner apexes (local minima of speed) are also used to split the lap into zones."""
    v = track["v_real"]
    apex, _ = find_peaks(-v, prominence=prominence)
    v_lim = np.full(len(v), np.inf)
    if "throttle" in track:
        part = track["throttle"] < full_throttle
        v_lim[part] = v[part]
    v_lim[apex] = v[apex]
    track["v_lim"] = v_lim
    track["apex"] = apex
    track["v0"] = v[0]
    return track


def braking_curve(track, car):
    v_lim, n = track["v_lim"], len(track["d"])
    vb = v_lim.copy()
    vb[-1] = min(vb[-1], 400 / 3.6)
    for i in range(n - 2, -1, -1):
        drag = 0.5 * RHO * car["CdA"] * vb[i + 1] ** 2 / car["mass"]
        vb[i] = min(v_lim[i], np.sqrt(vb[i + 1] ** 2 + 2 * (car["b_max"] + drag) * DS))
    return vb


def accel(v, power, car):
    v = max(v, 5.0)
    force = min(power / v, car["mass"] * car["a_trac"])
    resist = 0.5 * RHO * car["CdA"] * v ** 2 + car["crr"] * car["mass"] * G
    return (force - resist) / car["mass"]


def simulate_power_only(track, car, power):
    """Pre-2026 car: constant total power. Used for calibration."""
    vb = braking_curve(track, car)
    n = len(track["d"])
    v = np.empty(n)
    v[0] = min(track["v0"], vb[0])
    for i in range(n - 1):
        a = accel(v[i], power, car)
        v[i + 1] = min(np.sqrt(max(v[i] ** 2 + 2 * a * DS, 1.0)), vb[i + 1])
    t = np.sum(2 * DS / (v[:-1] + v[1:]))
    return v, t, vb


def calibrate(track, car):
    def rmse(x):
        c = dict(car, CdA=x[0], b_max=x[1] * G)
        v, _, _ = simulate_power_only(track, c, P_TOTAL_REAL)
        return np.sqrt(np.mean((v - track["v_real"]) ** 2))

    res = minimize(rmse, x0=[car["CdA"], car["b_max"] / G], method="Powell",
                   bounds=[(0.7, 2.0), (3.0, 6.0)], options=dict(xtol=1e-3, ftol=1e-4))
    car_cal = dict(car, CdA=res.x[0], b_max=res.x[1] * G)
    v, t, _ = simulate_power_only(track, car_cal, P_TOTAL_REAL)
    print(f"  calibrated CdA={res.x[0]:.2f} m^2, braking={res.x[1]:.2f} g | "
          f"speed RMSE={res.fun * 3.6:.1f} km/h | lap sim {t:.2f}s vs real {track['lap_time_real']:.2f}s")
    return car_cal


def k_limit(v, pu):
    """MGU-K power limit, fading out at very high speed."""
    if v <= pu["taper_start"]:
        return pu["P_k_max"]
    frac = (pu["taper_end"] - v) / (pu["taper_end"] - pu["taper_start"])
    return pu["P_k_max"] * max(frac, 0.0)


def simulate_2026(track, car, pu, u, vb=None):
    if vb is None:
        vb = braking_curve(track, car)
    n = len(track["d"])
    v = np.empty(n); soc = np.empty(n)
    v[0] = min(track["v0"], vb[0]); soc[0] = pu["soc_start"]
    harvested = 0.0
    for i in range(n - 1):
        dt_est = DS / max(v[i], 5.0)
        p_elec = u[i] * k_limit(v[i], pu)
        p_elec = min(p_elec, soc[i] * pu["eta"] / dt_est)
        a = accel(v[i], pu["P_ice"] + p_elec, car)
        v_next = np.sqrt(max(v[i] ** 2 + 2 * a * DS, 1.0))

        if v_next >= vb[i + 1]:
            v[i + 1] = vb[i + 1]
            dt = 2 * DS / (v[i] + v[i + 1])
            braking = v[i] > v[i + 1] + 1e-6
            p_brake = car["mass"] * car["b_max"] * v[i] if braking else 0.0
            e_in = min(pu["P_k_max"], p_brake) * dt * pu["eta"]
            e_in = min(e_in, pu["E_harvest_max"] - harvested, pu["soc_max"] - soc[i])
            harvested += e_in
            soc[i + 1] = soc[i] + e_in
        else:
            v[i + 1] = v_next
            dt = 2 * DS / (v[i] + v[i + 1])
            soc[i + 1] = max(soc[i] - p_elec * dt / pu["eta"], 0.0)
    t = np.sum(2 * DS / (v[:-1] + v[1:]))
    return dict(v=v, soc=soc, lap_time=t, harvested=harvested,
                soc_end=soc[-1], net=soc[-1] - pu["soc_start"])


def zones_from_apex(track):
    edges = np.r_[0, track["apex"], len(track["d"])]
    return [(edges[k], edges[k + 1]) for k in range(len(edges) - 1) if edges[k + 1] > edges[k]]


def u_from_zones(levels, zones, n):
    u = np.zeros(n)
    for lv, (a, b) in zip(levels, zones):
        u[a:b] = lv
    return u


def strategy_flat(track, car, pu, zones, vb):
    """Rule 1: same deployment level everywhere, as high as the energy budget allows."""
    n = len(track["d"])
    lo, hi = 0.0, 1.0
    for _ in range(25):
        mid = (lo + hi) / 2
        r = simulate_2026(track, car, pu, np.full(n, mid), vb)
        lo, hi = (mid, hi) if r["net"] >= 0 else (lo, mid)
    return np.full(len(zones), lo)


def strategy_longest_straights(track, car, pu, zones, vb):
    """Rule 2: full power on the longest straights first, until energy runs out."""
    n = len(track["d"])
    order = np.argsort([-(b - a) for a, b in zones])
    levels = np.zeros(len(zones))
    for z in order:
        trial = levels.copy(); trial[z] = 1.0
        if simulate_2026(track, car, pu, u_from_zones(trial, zones, n), vb)["net"] >= 0:
            levels = trial
        else:
            lo, hi = 0.0, 1.0
            for _ in range(15):
                mid = (lo + hi) / 2; trial[z] = mid
                ok = simulate_2026(track, car, pu, u_from_zones(trial, zones, n), vb)["net"] >= 0
                lo, hi = (mid, hi) if ok else (lo, mid)
            levels[z] = lo
            break
    return levels


def strategy_optimised(track, car, pu, zones, vb, x0):
    """Numerical optimisation: minimise lap time s.t. battery ends >= start."""
    n = len(track["d"])
    sim = lambda x: simulate_2026(track, car, pu, u_from_zones(x, zones, n), vb)
    res = minimize(
        lambda x: sim(x)["lap_time"], x0,
        method="SLSQP",
        bounds=[(0, 1)] * len(zones),
        constraints=[{"type": "ineq", "fun": lambda x: sim(x)["net"] / 1e6}],
        options=dict(maxiter=200, ftol=1e-6, eps=1e-3),
    )
    x = np.clip(res.x, 0, 1)
    if sim(x)["net"] < 0:
        lo, hi = 0.0, 1.0
        for _ in range(25):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if sim(x * mid)["net"] >= 0 else (lo, mid)
        x = x * lo
    return x if sim(x)["lap_time"] <= sim(x0)["lap_time"] else np.asarray(x0)


TRACKS = [(2024, "Italian"), (2024, "Monaco"), (2024, "British")]

SYNTHETIC = {
    "Italian":      [(1100, 80), (600, 120), (900, 200), (500, 110), (350, 180), (1000, 190), (1000, 200)],
    "Monaco":      [(500, 110), (250, 70), (300, 90), (200, 50), (600, 100), (300, 60), (250, 80), (400, 70), (300, 90), (200, 60), (400, 120)],
    "British": [(700, 170), (400, 260), (600, 140), (500, 230), (900, 90), (300, 150), (800, 120), (400, 220), (300, 190)],
}

def get_track(year, gp):
    try:
        tr = load_track_tracinginsights(year, gp)
        print(f"\n=== {tr['name']} (real telemetry) ===")
    except Exception as e:
        print(f"\n[Real data failed for {gp}: {type(e).__name__}: {e}] using synthetic {gp}")
        tr = make_synthetic_track(gp, SYNTHETIC[gp])
        print(f"=== {tr['name']} ===")
    return find_corners(tr)


results = []
for year, gp in TRACKS:
    track = get_track(year, gp)
    car = calibrate(track, CAR)
    vb = braking_curve(track, car)
    zones = zones_from_apex(track)
    n = len(track["d"])

    strategies = {}
    strategies["Rule: flat"] = strategy_flat(track, car, PU26, zones, vb)
    strategies["Rule: longest straights"] = strategy_longest_straights(track, car, PU26, zones, vb)
    best_rule = min(strategies, key=lambda k: simulate_2026(
        track, car, PU26, u_from_zones(strategies[k], zones, n), vb)["lap_time"])
    strategies["Optimised"] = strategy_optimised(track, car, PU26, zones, vb, strategies[best_rule])

    sims = {k: simulate_2026(track, car, PU26, u_from_zones(x, zones, n), vb) for k, x in strategies.items()}
    for k, r in sims.items():
        print(f"  {k:<25} lap {r['lap_time']:.3f}s | harvested {r['harvested']/1e6:.2f} MJ | "
              f"net SoC {r['net']/1e6:+.2f} MJ")
    gain = sims[best_rule]["lap_time"] - sims["Optimised"]["lap_time"]
    print(f"  -> optimised gain vs best rule ({best_rule}): {gain:.3f} s/lap")
    results.append((track["name"], gain))

    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    d = track["d"]
    ax[0].plot(d, track["v_real"] * 3.6, "k", lw=1, alpha=.5, label="real telemetry")
    for k, r in sims.items():
        ax[0].plot(d, r["v"] * 3.6, lw=1, label=k)
        ax[1].plot(d, r["soc"] / 1e6, lw=1, label=k)
    for k, x in strategies.items():
        ax[2].plot(d, u_from_zones(x, zones, n), lw=1, label=k)
    ax[0].set_ylabel("speed km/h"); ax[1].set_ylabel("battery MJ"); ax[2].set_ylabel("deploy u")
    ax[2].set_xlabel("distance m"); ax[0].legend(fontsize=8); ax[0].set_title(track["name"])
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"{gp}_{year}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved plot -> {out_path}")

print("\nSummary: optimised gain vs best rule-based strategy")
for name, g in results:
    print(f"  {name:<30} {g:.3f} s/lap")