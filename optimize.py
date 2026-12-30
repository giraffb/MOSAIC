from pathlib import Path
from dataclasses import dataclass, asdict
import math
import numpy as np
import pandas as pd
from simulator import FrozenSimulator

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class OptimizationConfig:
    strategy: str = "joint"
    health_weight: float = 1.0
    max_targets: int | None = None
    max_increase_fold: float = 2.0
    max_decrease_fold: float = 2.0
    amplitude_penalty: float = 0.02  # provisional, not empirically calibrated
    grid_steps: int = 4
    refine_levels: int = 2
    beam: int = 4
    min_improvement: float = 1e-4
    screen_draws: int = 32
    selection_draws: int = 256
    max_candidates: int = 50000
    max_local_rounds: int = 50

    def __post_init__(self):
        if self.strategy not in ("single", "joint"):
            raise ValueError("strategy must be single or joint")
        for k, lo, strict in [
            ("health_weight", 0, True),
            ("max_increase_fold", 1, False),
            ("max_decrease_fold", 1, False),
            ("amplitude_penalty", 0, False),
            ("min_improvement", 0, True),
        ]:
            x = getattr(self, k)
            if (
                isinstance(x, bool)
                or not isinstance(x, (int, float))
                or not math.isfinite(x)
                or x < lo
                or (strict and x == lo)
            ):
                raise ValueError(f"Invalid {k}")
        for k, lo in [
            ("grid_steps", 1),
            ("refine_levels", 0),
            ("beam", 1),
            ("screen_draws", 1),
            ("selection_draws", 1),
            ("max_candidates", 1),
            ("max_local_rounds", 1),
        ]:
            x = getattr(self, k)
            if isinstance(x, bool) or not isinstance(x, int) or x < lo:
                raise ValueError(f"Invalid {k}")
        if self.max_targets is not None and (
            isinstance(self.max_targets, bool)
            or not isinstance(self.max_targets, int)
            or not 1 <= self.max_targets <= 90
        ):
            raise ValueError("max_targets must be null or integer 1..90")

    @property
    def target_cap(self):
        return (
            1
            if self.strategy == "single"
            else (90 if self.max_targets is None else self.max_targets)
        )


def amplitude(b, actions):
    return float(sum(abs(math.log2(x / float(b[j]))) for j, x in actions))


def objective_components(b, actions, metrics, cfg):
    """Original J1 and new J1/Jw use the same draw set. Do not compare Jw across w."""
    amp = amplitude(b, actions)
    old = metrics.get("objective")
    if old is None:
        common = weighted = None
    else:
        common = float(old - cfg.amplitude_penalty * amp)
        weighted = float(common + (cfg.health_weight - 1) * metrics["mean_delta_H"])
    return dict(
        objective_J1_legacy=old,
        objective_common=common,
        weighted_objective=weighted,
        amplitude_log2_sum=amp,
        amplitude_cost=cfg.amplitude_penalty * amp,
        target_count_cost=0.05 * len(actions),
        risk_cost=None if metrics.get("risk") is None else 0.25 * metrics["risk"],
        uncertainty_cost=(
            None if metrics.get("gain_sd") is None else 0.15 * metrics["gain_sd"]
        ),
    )


class Mosaic(FrozenSimulator):
    def __init__(
        self,
        model_dir=ROOT / "model",
        bounds=ROOT / "model" / "training_bounds.csv",
        seed=20261213,
        prediction_fold=1.5,
    ):
        model_dir = Path(model_dir)
        missing = [
            x
            for x in ["weights.pt", "preprocessing.npz", "manifest.json"]
            if not (model_dir / x).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Original frozen model is required at {model_dir}; missing {missing}. Copy your original release folder; do not fit new weights."
            )
        super().__init__(model_dir, bounds, seed, prediction_fold)

    def _direction_limits(self, b, directions, cfg):
        if directions is not None:
            directions = np.asarray(directions, float)
            if directions.shape != (90,) or not np.all(
                np.isnan(directions) | np.isin(directions, [-1, 1])
            ):
                raise ValueError("directions must be 90 values: +1,-1,NaN")
        limits = {}
        for j in range(90):
            if not (0.01 <= b[j] and self.lo[j] <= b[j] <= self.hi[j]):
                continue
            for d in (-1, 1) if directions is None else (directions[j],):
                if d == 1:
                    bound = min(float(self.hi[j]), float(b[j]) * cfg.max_increase_fold)
                    if bound > b[j] + 1e-12:
                        limits[j, 1] = bound
                elif d == -1:
                    bound = max(float(self.lo[j]), float(b[j]) / cfg.max_decrease_fold)
                    if bound < b[j] - 1e-12:
                        limits[j, -1] = bound
        return limits

    def candidate_grid(self, b, directions=None, config=None):
        cfg = config or OptimizationConfig()
        b = self.input_vector(b)
        limits = self._direction_limits(b, directions, cfg)
        moves = set()
        for (j, d), bound in limits.items():
            # Log-even grid over the EFFECTIVE interval, so clipping does not collapse all steps.
            a = float(b[j])
            log_bound = math.log2(bound / a)
            for k in range(1, cfg.grid_steps + 1):
                x = (
                    bound
                    if k == cfg.grid_steps
                    else float(
                        np.clip(
                            a * 2 ** (log_bound * k / cfg.grid_steps),
                            min(a, bound),
                            max(a, bound),
                        )
                    )
                )
                if abs(x - a) > 1e-12:
                    moves.add((j, x))
        return sorted(moves), limits

    def optimize(
        self, b, directions=None, method="dag", draws=512, *, config=None, **kwargs
    ):
        """One fixed user-defined objective. H>0 is reported, never a search gate."""
        if config is not None and kwargs:
            raise ValueError("Pass config OR keyword configuration, not both")
        cfg = (
            config
            if isinstance(config, OptimizationConfig)
            else OptimizationConfig(**(config if config is not None else kwargs))
        )
        if method not in ("dag", "onehop", "direct"):
            raise ValueError("invalid method")
        if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
            raise ValueError("draws must be positive integer")
        b = self.input_vector(b)
        k, h0, ll0 = self.baseline(b)
        moves, limits = self.candidate_grid(b, directions, cfg)
        cap = min(cfg.target_cap, len({j for j, _ in moves}))
        cache = {}
        selected = {}
        trace = []
        budget = False
        local_limit = False
        empty = ()
        cache[empty] = selected[empty] = dict(
            objective=0.0, mean_delta_H=0.0, valid_fraction=1.0
        )

        def value(a, store):
            r = objective_components(b, a, store[a], cfg)["weighted_objective"]
            return -math.inf if r is None or not math.isfinite(r) else r

        def sort_key(a, store):
            return (-value(a, store), len(a), amplitude(b, a), a)

        def shortlist(candidates):
            nonlocal budget
            candidates = sorted(set(candidates))
            pending = [a for a in candidates if a not in cache]
            if len(cache) + len(pending) > cfg.max_candidates:
                budget = True
                return None  # do not silently truncate by arbitrary species order
            if pending:
                cache.update(
                    zip(
                        pending,
                        self.evaluate_many(
                            b, k, h0, ll0, pending, method, cfg.screen_draws, self.seed
                        ),
                    )
                )
            feasible = [a for a in candidates if value(a, cache) > -math.inf]
            top = sorted(feasible, key=lambda a: sort_key(a, cache))[: max(cfg.beam, 4)]
            pending = [a for a in top if a not in selected]
            if pending:
                selected.update(
                    zip(
                        pending,
                        self.evaluate_many(
                            b,
                            k,
                            h0,
                            ll0,
                            pending,
                            method,
                            cfg.selection_draws,
                            self.seed + 10001,
                        ),
                    )
                )
            return sorted(
                [a for a in top if value(a, selected) > -math.inf],
                key=lambda a: sort_key(a, selected),
            )

        best = empty

        def consider(candidates, phase):
            nonlocal best
            n = len(candidates)
            ranked = shortlist(candidates)
            challenger = ranked[0] if ranked else None
            accepted = (
                challenger is not None
                and value(challenger, selected)
                > value(best, selected) + cfg.min_improvement
            )
            if accepted:
                best = challenger
            trace.append(
                dict(
                    step=len(trace) + 1,
                    phase=phase,
                    n_candidates=n,
                    accepted=bool(accepted),
                    challenger_objective=(
                        None if challenger is None else value(challenger, selected)
                    ),
                    incumbent_objective=value(best, selected),
                    incumbent_n_targets=len(best),
                    incumbent_targets=[
                        dict(species=self.names[j], fold=float(x / b[j]))
                        for j, x in best
                    ],
                    budget_stop=ranked is None,
                )
            )
            return ranked, accepted

        def additions(states):
            out = set()
            for a in states:
                if len(a) >= cap:
                    continue
                occupied = {j for j, _ in a}
                for m in moves:
                    if m[0] not in occupied:
                        out.add(tuple(sorted(a + (m,))))
            return out

        singles = [(m,) for m in moves]
        ranked, _ = consider(singles, "single_amplitude_grid")
        stop = "no_eligible_direction" if not moves else "single_grid_complete"
        if cfg.strategy == "joint" and cap >= 2 and ranked and not budget:
            frontier = ranked[: cfg.beam]
            # Pair layer is attempted even if no single action beats the empty plan.
            while frontier and not budget:
                cand = additions(frontier)
                if not cand:
                    stop = "target_capacity_or_eligible_species_exhausted"
                    break
                ranked, accepted = consider(cand, "forward_add")
                if not accepted:
                    stop = "no_forward_gain"
                    break
                frontier = ranked[: cfg.beam]
        if best and not budget:
            for r in range(cfg.max_local_rounds):
                neighbors = additions([best])
                occupied = {j for j, _ in best}
                for removed in best:
                    reduced = tuple(m for m in best if m != removed)
                    neighbors.add(reduced)
                    for m in moves:
                        if m[0] not in occupied - {removed[0]} and m != removed:
                            neighbors.add(tuple(sorted(reduced + (m,))))
                ranked, accepted = consider(
                    neighbors, "local_add_drop_replace_amplitude"
                )
                if not accepted:
                    stop = "no_local_gain"
                    break
            else:
                local_limit = True
        # Local coordinate refinement within the allowed log-fold intervals.
        if best and not budget:
            for level in range(1, cfg.refine_levels + 1):
                for r in range(cfg.max_local_rounds):
                    neighbors = set()
                    for old in best:
                        j, x = old
                        a = float(b[j])
                        d = 1 if x > a else -1
                        bound = limits[j, d]
                        t = math.log2(x / a)
                        tmax = math.log2(bound / a)
                        step = abs(tmax) / (cfg.grid_steps * 2**level)
                        reduced = tuple(m for m in best if m != old)
                        for q in (t - step, t + step):
                            q = float(np.clip(q, min(0, tmax), max(0, tmax)))
                            y = float(np.clip(a * 2**q, min(a, bound), max(a, bound)))
                            if abs(y - a) <= 1e-12:
                                neighbors.add(reduced)
                            elif abs(y - x) > 1e-12:
                                neighbors.add(tuple(sorted(reduced + ((j, y),))))
                    if not neighbors:
                        break
                    _, accepted = consider(neighbors, f"amplitude_refine_{level}")
                    if not accepted or not best or budget:
                        break
                else:
                    local_limit = True
                if budget or not best:
                    break
        if budget:
            stop = "candidate_budget_reached"
        elif local_limit:
            stop = "local_round_limit_reached"
        elif best and cfg.refine_levels:
            stop = "search_complete_after_amplitude_refinement"
        # Lock selected candidate; two fresh random streams, not used for re-ranking.
        chosen = best
        assert len(chosen) <= cfg.target_cap and len({j for j, _ in chosen}) == len(
            chosen
        )
        for j, x in chosen:
            bound = limits[j, 1 if x > b[j] else -1]
            assert min(b[j], bound) - 1e-12 <= x <= max(b[j], bound) + 1e-12
        r, _ = self.evaluate(
            b,
            k,
            h0,
            ll0,
            chosen,
            method,
            draws,
            self.seed + 20003,
            return_species=False,
        )
        rc = objective_components(b, chosen, r, cfg)
        audit, sp = self.evaluate(
            b, k, h0, ll0, chosen, method, draws, self.seed + 40009
        )
        ac = objective_components(b, chosen, audit, cfg)
        # Positive J in both independent draw streams; empty is always allowed.
        reject = bool(
            chosen
            and (
                rc["weighted_objective"] is None
                or rc["weighted_objective"] <= 0
                or ac["weighted_objective"] is None
                or ac["weighted_objective"] <= 0
            )
        )
        if reject or not chosen:
            rejected = dict(audit, **ac) if reject else None
            audit, sp = self.evaluate(
                b, k, h0, ll0, empty, method, draws, self.seed + 40009
            )
            ac = objective_components(b, empty, audit, cfg)
            audit["status"] = "no_recommendation"
        else:
            rejected = None
        audit.update(
            ac,
            version="4.0",
            baseline_H=h0,
            baseline_mode=k + 1,
            strategy=cfg.strategy,
            method=method,
            config=asdict(cfg),
            effective_max_targets=cap,
            health_weight=cfg.health_weight,
            goal_met=bool(audit["mean_H"] > 0),
            crossed_zero=bool(h0 < 0 and audit["mean_H"] > 0),
            n_candidates=len(cache),
            n_selection_evaluated=len(selected),
            n_eligible_species=len({j for j, _ in moves}),
            n_grid_actions=len(moves),
            search_stop_reason=stop,
            search_budget_limited=bool(budget or local_limit),
            search_trace=trace,
            selection_objective=value(chosen, selected),
            locked_candidate=dict(r, **rc),
            audit_rejected_candidate=rejected,
            evaluation_draws=draws,
            seed=self.seed,
        )
        return audit, sp
