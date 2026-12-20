"""Energy-passivity run-time monitor for residual policies, and an episode simulator.

Monitor
-------
The residual command of agent ``k`` injects structural power

    P_k = (qdot^T b_k) * r_k,

where ``qdot`` is the modal-rate vector, ``b_k`` the control-influence column of
the surface (the closed-form credit's ``b_k``, here the identified ``b_hat_k``),
and ``r_k`` the residual's contribution to the surface deflection. A positive
value means the residual is adding energy to the structure, as in the
environment's control-power convention. The monitor is per agent:

* ``P_k`` is normalised by the environment's power scale and averaged over a
  window ``T_w`` (the smoothing), so that the flutter oscillation of ``P`` averages
  out (``T_w`` = 0.1 s is about one flutter period).
* Agent ``k``'s residual is attenuated by a factor ``g`` once the smoothed power has
  exceeded the threshold ``theta`` for ``T_w`` continuously (persistence).
* An optional global envelope check (not decentralised; it uses the total modal
  energy) attenuates every residual when the energy grows by more than a set
  factor over ``T_w``.

Two sources of ``qdot`` are implemented and labelled:

* ``observer`` (decentralised): agent ``k``'s own dLQG observer estimate of the
  modal rates. Only the agent's own two accelerometers feed it.
* ``plant`` (idealised): the true modal rates of the plant, shared by all agents.

The attenuation is deliberately not a fallback to the base law. The base law alone
is small-signal unstable at 1.45 U_f (see residual_margins.json, sigma_base).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aegis.analysis.residual_loop import ResidualLoop


@dataclass(frozen=True)
class MonitorConfig:
    """Monitor parameters. Calibrated on healthy training-distribution episodes."""

    window_s: float = 0.10
    threshold: float = 0.0  # normalised power, set by calibration
    attenuation: float = 0.5
    qdot_source: str = "observer"  # "observer" (decentralised) or "plant" (idealised)
    envelope_factor: float | None = None  # global check; None disables it


class ResidualPowerMonitor:
    """Per-agent passivity monitor with persistence and optional global envelope."""

    def __init__(self, n_rows: int, n_agents: int, config: MonitorConfig, dt: float):
        if config.qdot_source not in ("observer", "plant"):
            raise ValueError("qdot_source must be 'observer' or 'plant'")
        if not 0.0 <= config.attenuation <= 1.0:
            raise ValueError("attenuation must lie in [0, 1]")
        self.config = config
        self.n_rows = n_rows
        self.n_agents = n_agents
        self.window = max(1, round(config.window_s / dt))
        self.reset()

    def reset(self) -> None:
        self._buffer = np.zeros((self.window, self.n_rows, self.n_agents))
        self._filled = 0
        self._cursor = 0
        self._counter = np.zeros((self.n_rows, self.n_agents), dtype=int)
        self._energy_history: list[np.ndarray] = []
        self.last_smoothed = np.zeros((self.n_rows, self.n_agents))
        self.last_alarm = np.zeros((self.n_rows, self.n_agents), dtype=bool)

    def update(self, power: np.ndarray, energy: np.ndarray | None = None) -> np.ndarray:
        """Feed this step's normalised power ``(rows, agents)``; return the next gate."""
        self._buffer[self._cursor] = power
        self._cursor = (self._cursor + 1) % self.window
        self._filled = min(self._filled + 1, self.window)
        smoothed = self._buffer[: self._filled].mean(axis=0)
        # Nothing is counted until the window is full: before that the mean is over
        # fewer samples and a partly filled window would alarm during warm-up.
        full = self._filled >= self.window
        above = (smoothed > self.config.threshold) & full
        self._counter = np.where(above, self._counter + 1, 0)
        alarm = self._counter >= self.window
        if self.config.envelope_factor is not None and energy is not None:
            self._energy_history.append(np.asarray(energy, dtype=float))
            if len(self._energy_history) > self.window:
                earlier = self._energy_history[-1 - self.window]
                growing = self._energy_history[-1] > self.config.envelope_factor * earlier
                alarm = alarm | growing[:, None]
        self.last_smoothed = smoothed
        self.last_alarm = alarm
        return np.where(alarm, self.config.attenuation, 1.0)


def residual_power(loop: ResidualLoop, diagnostics: dict, bhat: np.ndarray,
                   source: str, power_scale: float) -> np.ndarray:
    """Normalised per-agent residual power ``P_k / scale``, shape (rows, agents).

    ``bhat``: (rows, modes, agents) identified control-influence columns.
    """
    if source == "observer":
        qdot = diagnostics["qdot_observer"]  # (rows, agents, modes)
    else:
        plant = diagnostics["qdot_plant"]  # (rows, modes)
        qdot = np.broadcast_to(plant[:, None, :], (plant.shape[0], loop.n_agents, plant.shape[1]))
    along = np.einsum("nki,nik->nk", qdot, bhat)  # qdot_k^T b_hat_k
    residual = diagnostics["residual_deflection"]  # (rows, agents)
    return along * residual / power_scale


def episode_rates(energies: np.ndarray, alive: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-episode suppression rates (1/s), replicating ``aegis.learning.evaluate``."""
    steps, rows = energies.shape
    time = np.arange(steps) * dt
    rates = np.full(rows, np.nan)
    for episode in range(rows):
        valid = alive[:, episode] & (energies[:, episode] > 0.0)
        if valid.sum() < 5:
            continue
        slope = np.polyfit(time[valid], np.log(energies[valid, episode]), 1)[0]
        rates[episode] = 0.5 * slope
    return rates, np.isfinite(rates)


def run_episodes(
    loop: ResidualLoop,
    speed_ratio: np.ndarray,
    tip_plunge: np.ndarray,
    tip_twist: np.ndarray | None,
    n_steps: int,
    *,
    jam_surface: np.ndarray | None = None,
    jam_angle: np.ndarray | None = None,
    monitor: ResidualPowerMonitor | None = None,
    monitor_bhat: np.ndarray | None = None,
    raw_transform=None,
    authority: np.ndarray | None = None,
    return_power: bool = False,
) -> dict:
    """Simulate ``loop.n_rows`` episodes for ``n_steps`` control intervals.

    Episodes are frozen once they diverge (their energies stop being recorded as
    alive). Returns energies, alive and diverged flags, the monitor's gate history
    and, optionally, the smoothed power per agent.
    """
    env = loop.env
    x = loop.condition(speed_ratio, tip_plunge, tip_twist, jam_surface, jam_angle)
    # Initial-state tip is not recorded (matching evaluate, which starts at step 0 post-step).
    rows = loop.n_rows
    energies = np.zeros((n_steps, rows))
    alive = np.ones((n_steps, rows), dtype=bool)
    tips = np.zeros((n_steps, rows))
    gates_attenuated = np.zeros((n_steps, rows))
    deflections = np.zeros((n_steps, rows, loop.n_agents))
    smoothed_power = np.zeros((n_steps, rows, loop.n_agents)) if return_power else None
    diverged = np.zeros(rows, dtype=bool)
    tip_row = env.model.tip_rows()[0]
    power_scale = float(env.scales.power)
    gate = np.ones((rows, loop.n_agents))
    if monitor is not None:
        monitor.reset()
    dt = float(loop.config.control_dt)
    for step in range(n_steps):
        # Same convention as aegis.learning.evaluate: the energy and tip of step k are
        # the post-step values, and a row is alive if it had not diverged before the step.
        alive[step] = ~diverged
        x_next, diag = loop.advance(
            x, gate=gate, raw_transform=raw_transform, authority=authority
        )
        newly = np.asarray(diag["diverged"], dtype=bool) & ~diverged
        diverged |= newly
        # Frozen episodes keep a finite (zero) state so the arithmetic stays defined.
        x_next = np.where(diverged[:, None], 0.0, x_next)
        energy = loop.structural_energy(x_next)
        energies[step] = energy
        plant, deflection, _ = loop.unpack(x_next)
        tips[step] = plant[:, : loop.n_modes] @ tip_row
        deflections[step] = deflection
        if monitor is not None:
            power = residual_power(loop, diag, monitor_bhat, monitor.config.qdot_source, power_scale)
            power = np.where(diverged[:, None], 0.0, power)
            gate = monitor.update(power, energy=energy)
            gates_attenuated[step] = (gate < 1.0).any(axis=1)
            if smoothed_power is not None:
                smoothed_power[step] = monitor.last_smoothed
        x = x_next
    rates, finite = episode_rates(energies, alive & ~np.isnan(energies), dt)
    return {
        "energies": energies,
        "alive": alive,
        "diverged": diverged,
        "rates": rates,
        "rate_finite": finite,
        "tips": tips,
        "deflections": deflections,
        "gate_active_fraction": float(gates_attenuated.mean()),
        "alarm_episode_fraction": float(gates_attenuated.any(axis=0).mean()),
        "smoothed_power": smoothed_power,
        "peak_tip": float(np.max(np.abs(tips))),
    }


def summarise_cell(result: dict) -> dict:
    """Decay statistics of one cell: mean and spread of finite rates, and divergence %."""
    rates = result["rates"][result["rate_finite"]]
    return {
        "suppression_rate_mean": float(np.mean(rates)) if rates.size else float("nan"),
        "suppression_rate_std": float(np.std(rates)) if rates.size else float("nan"),
        "diverged_percent": float(100.0 * result["diverged"].mean()),
        "episodes": int(result["diverged"].size),
        "gate_active_fraction": result["gate_active_fraction"],
        "alarm_episode_fraction": result["alarm_episode_fraction"],
        "peak_tip_plunge": result["peak_tip"],
    }
