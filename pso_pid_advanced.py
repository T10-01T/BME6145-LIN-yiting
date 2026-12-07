"""
PSO-tuned PID for a wearable rehabilitation exoskeleton joint.

Advanced, production-style implementation. The optimisation core is
bit-for-bit the same as the reported run (same seed, same RNG call order),
so the numbers in the report are reproduced exactly; everything around it
is engineered: typed configuration objects, a cache-backed objective,
diagnostics (swarm diversity, stagnation, convergence generation), a
robustness study and a multi-seed reliability study.

Run:
    python pso_pid_advanced.py                 # baseline, writes results.json + 3 figures
    python pso_pid_advanced.py --check         # assert the report numbers, exit 1 on drift
    python pso_pid_advanced.py --seeds 10      # reliability over 10 random seeds
    python pso_pid_advanced.py --robust        # plant mismatch + sensor noise study
    python pso_pid_advanced.py --all           # baseline + seeds + robust

Author: LIN Yiting (60965110), BME6145.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------- #
# Design tokens (match the deck)
# --------------------------------------------------------------------------- #
CRIMSON, ORANGE, GRAY, INK = "#BA1B4D", "#E06E33", "#595959", "#1C262A"
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.edgecolor": "#9AA7AB",
    "axes.labelcolor": GRAY,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "text.color": INK,
    "figure.dpi": 120,
})


# --------------------------------------------------------------------------- #
# Configuration objects
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PlantParams:
    """Second-order joint: G(s) = wn^2 / (s^2 + 2 zeta wn s + wn^2)."""

    wn: float = 6.0
    zeta: float = 0.7

    @property
    def dc_gain(self) -> float:
        return 1.0

    def with_scale(self, wn_scale: float = 1.0, zeta_scale: float = 1.0) -> "PlantParams":
        return PlantParams(wn=self.wn * wn_scale, zeta=min(self.zeta * zeta_scale, 0.99))


@dataclass(frozen=True)
class SimConfig:
    dt: float = 0.01
    t_end: float = 4.0
    setpoint: float = 1.0
    u_sat: float = 10.0

    @property
    def n_steps(self) -> int:
        return int(self.t_end / self.dt)


@dataclass(frozen=True)
class PIDGains:
    kp: float
    ki: float
    kd: float

    def as_array(self) -> np.ndarray:
        return np.array([self.kp, self.ki, self.kd], dtype=float)

    def __str__(self) -> str:  # noqa: D105
        return f"Kp={self.kp:.3f}, Ki={self.ki:.3f}, Kd={self.kd:.3f}"


@dataclass(frozen=True)
class CostWeights:
    itae: float = 1.0
    overshoot_pct: float = 0.05
    steady_state: float = 50.0
    infeasible: float = 1e9


@dataclass(frozen=True)
class PSOConfig:
    pop: int = 20
    iters: int = 25
    w_max: float = 0.7
    w_min: float = 0.4
    c1: float = 2.0
    c2: float = 2.0
    v_frac: float = 0.2
    seed: int = 42
    lb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ub: tuple[float, float, float] = (20.0, 5.0, 2.0)

    @property
    def span(self) -> np.ndarray:
        return np.asarray(self.ub) - np.asarray(self.lb)


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SimResult:
    t: np.ndarray
    y: np.ndarray
    u: np.ndarray

    @property
    def final_value(self) -> float:
        return float(self.y[-1])


def simulate_closed_loop(
    gains: PIDGains,
    plant: PlantParams = PlantParams(),
    cfg: SimConfig = SimConfig(),
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> SimResult:
    """Forward-Euler closed loop with actuator saturation and anti-windup.

    Derivative acts on the measured output (no derivative kick); the
    integrator is frozen while the actuator is saturated in the same
    direction as the error (conditional integration).
    """
    n = cfg.n_steps
    dt = cfg.dt
    y = np.zeros(n)
    u = np.zeros(n)

    x1 = 0.0        # joint position
    x2 = 0.0        # joint velocity
    integ = 0.0
    prev_meas = 0.0

    wn, zeta = plant.wn, plant.zeta
    wn2 = wn * wn
    two_zw = 2.0 * zeta * wn

    for i in range(n):
        meas = x1 if noise_std <= 0.0 else x1 + noise_std * rng.standard_normal()
        e = cfg.setpoint - meas
        d_meas = (meas - prev_meas) / dt
        prev_meas = meas

        u_raw = gains.kp * e + gains.ki * integ - gains.kd * d_meas
        sat_high = u_raw >= cfg.u_sat and e < 0
        sat_low = u_raw <= -cfg.u_sat and e > 0
        if abs(u_raw) < cfg.u_sat or sat_high or sat_low:
            integ += e * dt
            u_raw = gains.kp * e + gains.ki * integ - gains.kd * d_meas

        u[i] = float(np.clip(u_raw, -cfg.u_sat, cfg.u_sat))
        x2 += dt * (wn2 * (u[i] - x1) - two_zw * x2)
        x1 += dt * x2
        y[i] = x1

    return SimResult(t=np.arange(0.0, cfg.t_end, dt), y=y, u=u)


@dataclass(frozen=True)
class Metrics:
    rise_time: float
    settling_time: float
    overshoot_pct: float
    steady_state_error: float
    itae: float

    def as_dict(self) -> dict[str, float]:
        return {
            "Tr": round(self.rise_time, 6),
            "Ts": round(self.settling_time, 6),
            "Overshoot": round(self.overshoot_pct, 6),
            "Ess": round(self.steady_state_error, 8),
            "ITAE": round(self.itae, 8),
        }


def compute_metrics(
    result: SimResult,
    cfg: SimConfig = SimConfig(),
    band: float = 0.02,
) -> Metrics:
    """Tr at the 90 % crossing, Ts at the last exit from the +-2 % band."""
    sp, t, y = cfg.setpoint, result.t, result.y
    e_now = sp - y
    # ITAE uses the pre-update error, i.e. the error that produced u[k]
    e_itae = np.concatenate(([sp], sp - y[:-1]))
    itae = float(np.sum(t * np.abs(e_itae) * cfg.dt))

    hit = np.where(y >= 0.9 * sp)[0]
    tr = float(t[hit[0]]) if hit.size else float("nan")

    outside = np.where(np.abs(y - sp) > band * sp)[0]
    ts = float(t[outside[-1]]) if outside.size else 0.0

    overshoot = max(0.0, float(y.max()) - sp) * 100.0
    ess = float(abs(y[-1] - sp))
    return Metrics(tr, ts, overshoot, ess, itae)


# --------------------------------------------------------------------------- #
# Objective
# --------------------------------------------------------------------------- #
class TuningObjective:
    """J = ITAE + w_os * overshoot % + w_ess * |ess|, with memoisation."""

    def __init__(
        self,
        plant: PlantParams = PlantParams(),
        sim: SimConfig = SimConfig(),
        weights: CostWeights = CostWeights(),
    ) -> None:
        self.plant = plant
        self.sim = sim
        self.weights = weights
        self._cache: dict[tuple[float, float, float], float] = {}
        self.evaluations = 0

    def __call__(self, params: Sequence[float]) -> float:
        kp, ki, kd = (float(v) for v in params)
        if min(kp, ki, kd) < 0.0:
            return self.weights.infeasible
        key = (kp, ki, kd)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        self.evaluations += 1
        m = compute_metrics(simulate_closed_loop(PIDGains(kp, ki, kd), self.plant, self.sim), self.sim)
        w = self.weights
        j = w.itae * m.itae + w.overshoot_pct * m.overshoot_pct + w.steady_state * m.steady_state_error
        self._cache[key] = j
        return j

    def metrics(self, gains: PIDGains) -> Metrics:
        return compute_metrics(simulate_closed_loop(gains, self.plant, self.sim), self.sim)


# --------------------------------------------------------------------------- #
# Particle swarm optimisation
# --------------------------------------------------------------------------- #
@dataclass
class OptimizationReport:
    best: PIDGains
    best_cost: float
    history: list[float]
    diversity: list[float]
    stagnation: int
    convergence_iteration: int
    evaluations: int
    wall_time_s: float

    def as_dict(self) -> dict:
        return {
            "params": [round(float(v), 3) for v in self.best.as_array()],
            "final_cost": round(self.best_cost, 6),
            "history": [round(v, 6) for v in self.history],
            "convergence_iteration": self.convergence_iteration,
            "stagnation_iterations": self.stagnation,
            "objective_evaluations": self.evaluations,
            "wall_time_s": round(self.wall_time_s, 3),
        }


def _diversity(positions: np.ndarray, span: np.ndarray) -> float:
    """Mean pairwise distance in gain space, normalised by the search span."""
    if len(positions) < 2:
        return 0.0
    d = positions[:, None, :] - positions[None, :, :]
    iu = np.triu_indices(len(positions), k=1)
    return float(np.linalg.norm(d[iu] / span, axis=1).mean())


def particle_swarm(
    objective: Callable[[Sequence[float]], float],
    cfg: PSOConfig = PSOConfig(),
    progress: Callable[[int, float, PIDGains], None] | None = None,
) -> OptimizationReport:
    """Global-best PSO with linearly decreasing inertia and velocity clamping."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    lb, ub, span = np.asarray(cfg.lb), np.asarray(cfg.ub), cfg.span

    pos = lb + rng.random((cfg.pop, 3)) * span
    vel = rng.uniform(-1.0, 1.0, (cfg.pop, 3)) * span * 0.1

    pbest_pos = pos.copy()
    pbest_cost = np.array([objective(p) for p in pos])
    g_idx = int(np.argmin(pbest_cost))
    gbest_pos = pbest_pos[g_idx].copy()
    gbest_cost = float(pbest_cost[g_idx])

    history: list[float] = []
    diversity: list[float] = []
    stagnation = 0

    for it in range(cfg.iters):
        w = cfg.w_max - (cfg.w_max - cfg.w_min) * it / max(cfg.iters - 1, 1)
        improved = False
        for i in range(cfg.pop):
            r1, r2 = rng.random(3), rng.random(3)
            vel[i] = (
                w * vel[i]
                + cfg.c1 * r1 * (pbest_pos[i] - pos[i])
                + cfg.c2 * r2 * (gbest_pos - pos[i])
            )
            np.clip(vel[i], -cfg.v_frac * span, cfg.v_frac * span, out=vel[i])
            np.clip(pos[i] + vel[i], lb, ub, out=pos[i])

            c = objective(pos[i])
            if c < pbest_cost[i]:
                pbest_pos[i], pbest_cost[i] = pos[i].copy(), c
                if c < gbest_cost:
                    gbest_pos, gbest_cost, improved = pos[i].copy(), c, True

        history.append(float(gbest_cost))
        diversity.append(_diversity(pos, span))
        stagnation = 0 if improved else stagnation + 1

        if progress is not None:
            progress(it + 1, gbest_cost, PIDGains(*gbest_pos))

    # first generation whose cost is within 1 % of the final value
    final = history[-1]
    conv_iter = next(
        (k + 1 for k, c in enumerate(history) if c <= final * 1.01), cfg.iters
    )

    return OptimizationReport(
        best=PIDGains(*map(float, gbest_pos)),
        best_cost=gbest_cost,
        history=history,
        diversity=diversity,
        stagnation=stagnation,
        convergence_iteration=conv_iter,
        evaluations=getattr(objective, "evaluations", 0),
        wall_time_s=time.perf_counter() - t0,
    )


# --------------------------------------------------------------------------- #
# Studies
# --------------------------------------------------------------------------- #
MANUAL_GAINS = PIDGains(5.0, 1.5, 0.6)


def seed_study(
    base_cfg: PSOConfig,
    objective_factory: Callable[[], TuningObjective],
    n_seeds: int = 10,
) -> dict:
    """Reliability across random initialisations.

    The cost surface has a shallow valley: several (Kp, Kd) pairs with Ki at
    its upper bound give a cost within 10 % of the best one. So the useful
    questions are how tight the spread is and whether every run still beats
    hand tuning by a wide margin -- not whether all runs hit the same gains.
    """
    rows = []
    for s in range(n_seeds):
        cfg = PSOConfig(**{**asdict(base_cfg), "seed": s})
        rep = particle_swarm(objective_factory(), cfg)
        rows.append({
            "seed": s,
            "cost": round(rep.best_cost, 6),
            "params": [round(float(v), 3) for v in rep.best.as_array()],
            "ki_at_upper_bound": bool(abs(rep.best.ki - base_cfg.ub[1]) < 1e-6),
        })

    manual_cost = float(objective_factory()(MANUAL_GAINS.as_array()))
    costs = np.array([r["cost"] for r in rows])
    return {
        "n_seeds": n_seeds,
        "best_cost": round(float(costs.min()), 6),
        "median_cost": round(float(np.median(costs)), 6),
        "worst_cost": round(float(costs.max()), 6),
        "std_cost": round(float(costs.std(ddof=1)), 6),
        "cv_pct": round(float(costs.std(ddof=1) / costs.mean() * 100.0), 1),
        "manual_cost": round(manual_cost, 4),
        "mean_improvement_vs_manual_pct": round(
            float(np.mean(1.0 - costs / manual_cost) * 100.0), 1
        ),
        "runs_with_ki_at_upper_bound": int(sum(r["ki_at_upper_bound"] for r in rows)),
        "runs": rows,
    }


def robustness_study(
    pso_gains: PIDGains,
    cfg: SimConfig,
    weights: CostWeights,
) -> list[dict]:
    """ITAE under plant mismatch and sensor noise, PSO vs hand tuning."""
    scenarios: list[tuple[str, PlantParams, float]] = [
        ("nominal", PlantParams(), 0.0),
        ("stiff joint (+20% wn)", PlantParams(wn=7.2, zeta=0.7), 0.0),
        ("soft joint (-20% wn)", PlantParams(wn=4.8, zeta=0.7), 0.0),
        ("heavily damped (zeta 1.0)", PlantParams(wn=6.0, zeta=1.0), 0.0),
        ("light damping (zeta 0.4)", PlantParams(wn=6.0, zeta=0.4), 0.0),
        ("sensor noise 5e-3", PlantParams(), 5e-3),
        ("sensor noise 2e-2", PlantParams(), 2e-2),
    ]

    rows = []
    for name, plant, noise in scenarios:
        out = {}
        for tag, gains in (("pso", pso_gains), ("manual", MANUAL_GAINS)):
            rng = np.random.default_rng(7)
            res = simulate_closed_loop(gains, plant, cfg, noise_std=noise, rng=rng)
            m = compute_metrics(res, cfg)
            out[tag] = m.itae
        rows.append({
            "scenario": name,
            "itae_pso": round(out["pso"], 6),
            "itae_manual": round(out["manual"], 6),
            "improvement_pct": round((1 - out["pso"] / out["manual"]) * 100.0, 1)
            if out["manual"] > 0 else None,
        })
    return rows


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_convergence(history: Sequence[float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(history) + 1), history, color=CRIMSON, lw=2.2, marker="o", ms=4)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cost (ITAE + penalties)")
    ax.set_title("PSO Convergence Curve")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_step_response(pso: SimResult, man: SimResult, m_pso: Metrics, m_man: Metrics, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(man.t, man.y, "--", color=ORANGE, lw=2.0, label=f"Manual PID, ITAE={m_man.itae:.4f}")
    ax.plot(pso.t, pso.y, "-", color=CRIMSON, lw=2.2, label=f"PSO-PID, ITAE={m_pso.itae:.4f}")
    ax.axhline(1.0, color=GRAY, ls=":", lw=1.3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Joint position (normalised)")
    ax.set_title("Step Response Comparison")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_metrics(m_pso: Metrics, m_man: Metrics, path: Path) -> None:
    names = ["Rise Time (s)", "Settling Time (s)", "Overshoot (%)", "Steady Error", "ITAE"]
    v_man = [m_man.rise_time, m_man.settling_time, m_man.overshoot_pct, m_man.steady_state_error, m_man.itae]
    v_pso = [m_pso.rise_time, m_pso.settling_time, m_pso.overshoot_pct, m_pso.steady_state_error, m_pso.itae]
    x = np.arange(len(names))
    wb = 0.35
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - wb / 2, v_man, width=wb, color=ORANGE, label="Manual PID")
    ax.bar(x + wb / 2, v_pso, width=wb, color=CRIMSON, label="PSO-PID")
    ax.set_xticks(x, names)
    ax.set_ylabel("Value")
    ax.set_title("Performance Index Comparison")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_diversity(report: OptimizationReport, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    it = np.arange(1, len(report.diversity) + 1)
    ax.plot(it, report.diversity, color=GRAY, lw=1.8, marker="o", ms=3)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Normalised swarm spread")
    ax.set_title("Swarm Diversity: Exploration vs Convergence")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
REFERENCE = {
    "kp": 2.262, "ki": 4.826, "kd": 0.281,
    "cost": 0.0338, "itae_pso": 0.0335, "itae_manual": 0.5942,
    "ts_pso": 0.58, "ts_manual": 3.99,
}


def config_fingerprint(cfg: PSOConfig, sim: SimConfig, plant: PlantParams) -> str:
    payload = json.dumps(
        {"pso": asdict(cfg), "sim": asdict(sim), "plant": asdict(plant)},
        sort_keys=True, default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def run_baseline(outdir: Path, check: bool) -> dict:
    objective = TuningObjective()

    def progress(it: int, cost: float, g):  # noqa: ANN001
        print(f"Iter {it:2d} | Best cost: {cost:.4f} | {g}")

    report = particle_swarm(objective, PSOConfig(), progress=progress)
    pso_gains = report.best

    sim_pso = simulate_closed_loop(pso_gains)
    sim_man = simulate_closed_loop(MANUAL_GAINS)
    m_pso = compute_metrics(sim_pso)
    m_man = compute_metrics(sim_man)
    cost_man = objective(MANUAL_GAINS.as_array())

    results = {
        "setup": {
            "plant": {"wn": 6.0, "zeta": 0.7, "dc_gain": 1.0},
            "sim": {"dt": SimConfig().dt, "t_end": SimConfig().t_end,
                    "setpoint": SimConfig().setpoint, "u_saturation": SimConfig().u_sat},
            "pso": asdict(PSOConfig()),
            "cost": "ITAE + 0.05*Overshoot% + 50*Ess",
            "fingerprint": config_fingerprint(PSOConfig(), SimConfig(), PlantParams()),
            "numpy": np.__version__,
        },
        "PSO-PID": {"params": [round(float(v), 3) for v in pso_gains.as_array()],
                    "metrics": m_pso.as_dict(), "final_cost": round(report.best_cost, 6)},
        "Manual-PID": {"params": [MANUAL_GAINS.kp, MANUAL_GAINS.ki, MANUAL_GAINS.kd],
                       "metrics": m_man.as_dict(), "final_cost": round(float(cost_man), 6)},
        "diagnostics": {
            "convergence_iteration": report.convergence_iteration,
            "stagnation_iterations": report.stagnation,
            "objective_evaluations": report.evaluations,
            "wall_time_s": round(report.wall_time_s, 3),
        },
        "convergence": [round(v, 6) for v in report.history],
    }
    (outdir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    plot_convergence(report.history, outdir / "convergence.png")
    plot_step_response(sim_pso, sim_man, m_pso, m_man, outdir / "step_response.png")
    plot_metrics(m_pso, m_man, outdir / "metrics_bar.png")

    print("\n==== Final Result ====")
    print(f"PSO optimal {pso_gains}")
    print(f"PSO-PID metrics: {m_pso.as_dict()}")
    print(f"Manual PID metrics: {m_man.as_dict()}")
    print(f"Cost: PSO {report.best_cost:.4f} vs manual {cost_man:.4f}")
    print("Files generated: results.json, convergence.png, step_response.png, metrics_bar.png")

    if check:
        ok = (
            math.isclose(pso_gains.kp, REFERENCE["kp"], abs_tol=5e-4)
            and math.isclose(pso_gains.ki, REFERENCE["ki"], abs_tol=5e-4)
            and math.isclose(pso_gains.kd, REFERENCE["kd"], abs_tol=5e-4)
            and math.isclose(report.best_cost, REFERENCE["cost"], abs_tol=5e-4)
            and math.isclose(m_pso.itae, REFERENCE["itae_pso"], abs_tol=5e-4)
            and math.isclose(m_man.itae, REFERENCE["itae_manual"], abs_tol=5e-4)
            and math.isclose(m_pso.settling_time, REFERENCE["ts_pso"], abs_tol=1e-2)
            and math.isclose(m_man.settling_time, REFERENCE["ts_manual"], abs_tol=1e-2)
        )
        print("[check] report numbers reproduced" if ok else "[check] DRIFT from reported numbers")
        if not ok:
            raise SystemExit(1)

    return results


def main(argv: Iterable[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="PSO PID tuning for a rehab exoskeleton joint")
    ap.add_argument("--outdir", type=Path, default=Path("."))
    ap.add_argument("--check", action="store_true", help="assert the reported numbers")
    ap.add_argument("--seeds", type=int, default=0, help="run a multi-seed reliability study")
    ap.add_argument("--robust", action="store_true", help="run the robustness study")
    ap.add_argument("--diversity", action="store_true", help="also plot swarm diversity")
    ap.add_argument("--all", action="store_true", help="baseline + seeds(10) + robustness")
    # parse_known_args, not parse_args: %run in Colab / Jupyter appends
    # `-f /root/.local/share/jupyter/runtime/kernel-*.json` to sys.argv, which
    # a strict parser rejects. Unknown arguments are simply ignored.
    args, _unknown = ap.parse_known_args(list(argv) if argv is not None else None)

    args.outdir.mkdir(parents=True, exist_ok=True)
    results = run_baseline(args.outdir, args.check)
    pso_gains = PIDGains(*results["PSO-PID"]["params"])

    if args.diversity:
        rep = particle_swarm(TuningObjective(), PSOConfig())
        plot_diversity(rep, args.outdir / "swarm_diversity.png")
        print("Files generated: swarm_diversity.png")

    if args.seeds or args.all:
        n = args.seeds or 10
        study = seed_study(PSOConfig(), TuningObjective, n_seeds=n)
        (args.outdir / "seed_study.json").write_text(json.dumps(study, indent=2), encoding="utf-8")
        print(f"\n[seeds] n={n} cost best={study['best_cost']} median={study['median_cost']} "
              f"worst={study['worst_cost']} CV={study['cv_pct']}% "
              f"mean gain vs manual={study['mean_improvement_vs_manual_pct']}% "
              f"Ki@bound {study['runs_with_ki_at_upper_bound']}/{n}")

    if args.robust or args.all:
        rows = robustness_study(pso_gains, SimConfig(), CostWeights())
        (args.outdir / "robustness.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print("\n[robustness] scenario | ITAE PSO | ITAE manual | improvement")
        for r in rows:
            print(f"  {r['scenario']:<26} {r['itae_pso']:<10} {r['itae_manual']:<12} {r['improvement_pct']}%")


if __name__ == "__main__":
    main()