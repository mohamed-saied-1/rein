"""Regression test for the second-stage source patch ordering.

Run from the package root:
    python -m pytest -q TESTS/test_patch_order.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path


def test_simulation_lock_patch_precedes_online_policy_patch(tmp_path: Path) -> None:
    package_root = Path(__file__).resolve().parents[1]
    module_path = package_root / "PATCHES" / "apply_post_patches.py"
    spec = importlib.util.spec_from_file_location("omnistock_post_patches", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    simulation_path = tmp_path / "backend/app/services/simulation.py"
    main_path = tmp_path / "backend/app/main.py"
    simulation_path.parent.mkdir(parents=True)
    main_path.parent.mkdir(parents=True, exist_ok=True)

    simulation_path.write_text(
        '''import asyncio
import copy
import json
from app.algorithms.agents import ALGORITHMS, EnsembleAgent, QLearning

class Service:
    def __init__(self):
        self._task = None
        self.online_agent, self.online_updates = None, 0
        self.env = None
        self.recorder, self.last_episode = None, None

    async def start(self):
        self._new_episode()
        self.status = "running"
        self._ensure_task()
        await self.broadcast({"type": "state", **self.state_view()})

    async def pause(self):
        self.status = "paused"
        await self.broadcast({"type": "state", **self.state_view()})

    async def resume(self):
        if self.env is None:
            return await self.start()
        self.status = "running"
        self._ensure_task()
        await self.broadcast({"type": "state", **self.state_view()})

    async def reset(self):
        self.status = "idle"
        self.env, self.episode = None, 0
        self.online_agent, self.online_updates = None, 0
        self.recorder, self.last_episode = None, None

    async def single_step(self):
        if self.env is None or self.env.done():
            self._new_episode()
        self.status = "paused"
        await self._tick()

    def _ensure_task(self):
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def _run(self):
        while self.status == "running":
            if self._episode_pause > 0:
                self._episode_pause -= 1
                if self._episode_pause == 0:
                    self._new_episode()
            else:
                await self._tick()
            await asyncio.sleep(1.0 / max(0.25, float(self.config["speed"])))

    # ------------------------------------------------------------ one tick
    async def _tick(self):
        env, agent = self.env, self.agent
        acts = {rid: agent.act(self._obs[rid], env.valid_actions(rid), 0.02 if agent is self.online_agent else 0.0)
                for rid in env.active_ids()}
        res = env.step(acts)
        for rid, r in res.items():
            if agent is self.online_agent:
                mask2 = env.valid_actions(rid) if not r["terminated"] else None
                agent.update(self._obs[rid], acts[rid], r["reward"] + r["shaping"], r["obs"], r["terminated"], mask2)
                self.online_updates += 1
            self._obs[rid] = r["obs"]

    def configure(self, **kw):
        for k, v in kw.items():
            if v is not None and k in self.config:
                self.config[k] = v
        if "online_learning" in kw and kw["online_learning"] is not None:
            self.online_agent = None
        return self.config

    def _policy(self):
        base = self.registry.get(self.config["agent"])
        if self.config["online_learning"]:
            if self.config["agent"] not in ALGORITHMS:
                raise ValueError("ONLINE_REQUIRES_SINGLE_POLICY")
            if self.online_agent is None:
                self.online_agent = QLearning(alpha=0.1, gamma=0.99, epsilon=0.02)
                self.online_agent.Q = copy.deepcopy(base.Q)      # fork; the frozen checkpoint is never modified
                self.online_updates = 0
            return self.online_agent
        return base

    def _new_episode(self):
        self._obs = self.env.reset(difficulty=self.config["difficulty"])
        self.episode += 1
''',
        encoding="utf-8",
    )
    main_path.write_text(
        '''from fastapi import HTTPException

@app.post(f"{API}/simulation/configure")
async def configure(cfg: SimConfig):
    c = sim.configure(**cfg.model_dump())
    await sim.broadcast({"type": "state", **sim.state_view()})
    return c
''',
        encoding="utf-8",
    )

    module.patch_simulation_lock(tmp_path)
    module.patch_online_rl(tmp_path)

    # The real script entrypoint must call the two dependent transformations in this order.
    source = module_path.read_text(encoding="utf-8")
    main_body = source[source.index("def main() -> None:"): ]
    assert main_body.index("patch_simulation_lock(root)") < main_body.index("patch_online_rl(root)")
    assert "allowWhenOff: false" in source, "automatic greeting must obey Off mode"
    assert "useLocation, useNavigate" in source and "if (voiceWanted.current) stopVoice()" in source,         "manual navigation must release the microphone turn"
    assert "No compatible 16x16 policy checkpoint is available yet." in source, \
        "OMNI must handle missing checkpoint errors without returning a server 500"
    assert "remove route-only RobotView type import" in source, \
        "removing planned-route state must not leave a noUnusedLocals TypeScript import"

    patched = simulation_path.read_text(encoding="utf-8")
    assert "async def _tick(self):\n        async with self._state_lock:" in patched
    assert "async def _tick_locked(self):\n        env, agent" in patched
    assert "self.online_agent = copy.deepcopy(base)" in patched
    assert "self._pending_actions = {}" in patched
    assert "self._needs_new_episode = False" in patched
    assert "async def configure(self, **kw)" in patched
    patched_main = main_path.read_text(encoding="utf-8")
    assert "ONLINE_REQUIRES_SINGLE_POLICY" in patched_main
    assert "c = await sim.configure(**cfg.model_dump())" in patched_main
    assert "c = sim.configure(**cfg.model_dump())" not in patched_main


def test_voice_page_handoff_matches_current_branch_markup(tmp_path: Path) -> None:
    package_root = Path(__file__).resolve().parents[1]
    module_path = package_root / "PATCHES" / "apply_post_patches.py"
    spec = importlib.util.spec_from_file_location("omnistock_post_patches_voice", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    voice_path = tmp_path / "frontend/src/pages/Voice.tsx"
    voice_path.parent.mkdir(parents=True)
    voice_path.write_text(
        '''  const toggleMic = () => { if (omni.voiceOn) { omni.stopVoice(); omni.setListening(false) } else { omni.startVoice(); omni.setListening(true) } }
<div className="text-[14px] text-slate-300 mt-1">Say: “Start Simulation”</div>
<form onSubmit={e => { e.preventDefault(); if (text.trim()) { omni.ask(text); setText('') } }} />
<button onClick={() => omni.ask(e)} />
''',
        encoding="utf-8",
    )

    module.patch_voice_page_handoff(tmp_path)
    patched = voice_path.read_text(encoding="utf-8")
    assert "omni.setListening(false)" not in patched
    assert "omni.startVoice(); omni.setListening(true)" not in patched
    assert "void omni.ask(text)" in patched
    assert "onClick={() => { void omni.ask(e) }}" in patched


def test_checkpoint_patch_uses_single_canonical_schema_source(tmp_path: Path) -> None:
    """Checkpoint metadata and registry validation must derive from env constants."""
    package_root = Path(__file__).resolve().parents[1]
    module_path = package_root / "PATCHES" / "apply_post_patches.py"
    spec = importlib.util.spec_from_file_location("omnistock_checkpoint_patches", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    agents = tmp_path / "backend/app/algorithms/agents.py"
    simulation = tmp_path / "backend/app/services/simulation.py"
    main = tmp_path / "backend/app/main.py"
    for p in (agents, simulation, main):
        p.parent.mkdir(parents=True, exist_ok=True)

    agents.write_text(
        '''import json
import os

import numpy as np
N_ACTIONS = 8
class TabularAgent:
    algorithm = "q_learning"
    def update(self, s, a, r, s2, terminated, mask2=None, a2=None):
        target = r if terminated else r + self.gamma * self.bootstrap(s2, mask2, a2)
        q = self.row(s)
        q[a] += self.alpha * (target - q[a])
        self.updates += 1
    # ---- checkpoints
    def save(self, path, meta=None):
        pass
    def load(self, path):
        d = np.load(path)
        self.Q = {int(k): v.astype(np.float32) for k, v in zip(d["keys"], d["values"])}
        return self


class QLearning(TabularAgent):
    pass
''', encoding="utf-8")
    simulation.write_text(
        '''import copy
import json
from app.environment.env import WarehouseEnv, ACTIONS

class PolicyRegistry:
    def __init__(self):
        self._cache = {}
    def path(self, name):
        return name + ".npz"
    def trained(self, name):
        if name.startswith("ensemble"):
            return all(os.path.exists(self.path(n)) for n in ALGORITHMS)
        return os.path.exists(self.path(name))
    def meta(self, name):
        p = os.path.join(CKPT, f"{name}.json")
        return json.load(open(p)) if os.path.exists(p) else None
    def get(self, name):
        mtime = os.path.getmtime(self.path(name))
        if name not in self._cache or self._cache[name][0] != mtime:
            self._cache[name] = (mtime, ALGORITHMS[name]().load(self.path(name)))
        return self._cache[name][1]
''', encoding="utf-8")
    main.write_text(
        '''from fastapi import HTTPException
async def _guard(coro):
    try:
        await coro
    except ValueError as e:
        raise HTTPException(409, {"code": str(e), "message": "Online learning needs a single trained policy (not the Ensemble)."})
''', encoding="utf-8")

    module.patch_checkpoint_integrity(tmp_path)
    patched_agents = agents.read_text(encoding="utf-8")
    patched_sim = simulation.read_text(encoding="utf-8")
    assert "from app.environment.env import ENCODER_VERSION, THEORETICAL_STATE_SPACE" in patched_agents
    assert '"theoretical_state_space": THEORETICAL_STATE_SPACE' in patched_agents
    assert 'meta.get("theoretical_state_space") != THEORETICAL_STATE_SPACE' in patched_agents
    assert "ENCODER_VERSION, THEORETICAL_STATE_SPACE" in patched_sim
    assert "meta.get(\"theoretical_state_space\") != THEORETICAL_STATE_SPACE" in patched_sim
    compile(patched_agents, str(agents), "exec")
    compile(patched_sim, str(simulation), "exec")


def test_team_training_patch_preserves_on_policy_vs_off_policy_action_timing(tmp_path: Path) -> None:
    """SARSA reuses its sampled next action; other policies act after shared-Q updates."""
    package_root = Path(__file__).resolve().parents[1]
    module_path = package_root / "PATCHES" / "apply_post_patches.py"
    spec = importlib.util.spec_from_file_location("omnistock_training_patches", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    train = tmp_path / "backend/app/training/train.py"
    train.parent.mkdir(parents=True)
    train.write_text(
        '''import argparse
import json
import math
import numpy as np
REACHABLE_BOUND_MULTI = 100

def run_episode(agent, env, learn, seed=None, difficulty=None, observers=()):
    obs = env.reset(seed=seed, difficulty=difficulty)
    acts = {rid: agent.act(obs[rid], env.valid_actions(rid), None if learn else 0.0) for rid in obs}
    outcomes = {}
    while not env.done():
        res = env.step(acts)
        nxt = {}
        for rid, r in res.items():
            if r["outcome"]:
                outcomes[rid] = r["outcome"]
            alive = not (r["terminated"] or r["truncated"])
            mask2 = env.valid_actions(rid) if not r["terminated"] else None
            a2 = agent.act(r["obs"], mask2, None if learn else 0.0) if alive else None
            if learn:
                agent.update(obs[rid], acts[rid], r["reward"] + r["shaping"], r["obs"], r["terminated"], mask2,
                             a2 if a2 is not None else (agent.greedy(r["obs"], mask2) if mask2 is not None else None))
            for ob in observers:
                ob(rid, obs[rid], acts[rid], r, mask2)
            if alive:
                nxt[rid] = a2
            obs[rid] = r["obs"]
        acts = nxt
    robots = env.robots.values()
    return {"success": all(o == "success" for o in outcomes.values()),
            "robot_success": float(np.mean([o == "success" for o in outcomes.values()])),
            "reward": float(sum(r.total_reward for r in robots)),
            "deliveries": int(sum(r.deliveries for r in robots)),
            "steps": env.step_count, "outcomes": outcomes}

    os.makedirs(CKPT, exist_ok=True)
    agent.save(os.path.join(CKPT, f"{name}.npz"),
               {"coverage": {"coverage_of_reachable_bound": 0.1}})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
''', encoding="utf-8")

    module.patch_training_reliability(tmp_path)
    patched = train.read_text(encoding="utf-8")
    assert 'agent.algorithm == "sarsa" and mask2 is not None' in patched
    assert 'if alive and agent.algorithm == "sarsa":' in patched
    assert 'if agent.algorithm != "sarsa":' in patched
    assert 'agent.act(obs[rid], env.valid_actions(rid)' in patched
    assert "FREE_CELL_ENCODER_BOUND" in patched
    assert '--episodes must be a positive integer' in patched
    compile(patched, str(train), "exec")


def test_bonus_tiles_do_not_claim_partial_bonuses_are_complete(tmp_path: Path) -> None:
    package_root = Path(__file__).resolve().parents[1]
    module_path = package_root / "PATCHES" / "apply_post_patches.py"
    spec = importlib.util.spec_from_file_location("omnistock_bonus_tile_patches", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    hud = tmp_path / "frontend/src/components/hud.tsx"
    hud.parent.mkdir(parents=True)
    hud.write_text(
        """const tiles = [
  { k: 'online_learning', t: 'Online RL', icon: <Box size={30} />, c: '#18e7ff', state: config?.online_learning ? 'ON' : 'OFF', stateColor: config?.online_learning ? '#18e7ff' : '#7b8bb5',
      onClick: () => configure({ online_learning: !config?.online_learning }), title: 'Click to toggle: fork the Q-table and keep learning live' },
  { k: 'adaptive_environment', t: 'Adaptive Env', icon: <Layers size={30} />, c: '#ffb648', state: config?.adaptive_difficulty ? 'ON' : 'OFF', stateColor: config?.adaptive_difficulty ? '#28e8a1' : '#7b8bb5',
      onClick: () => configure({ adaptive_difficulty: !config?.adaptive_difficulty }), title: 'Click to toggle: difficulty follows the last 5 episodes' },
]""",
        encoding="utf-8",
    )

    module.patch_bonus_tile_status(tmp_path)
    patched = hud.read_text(encoding="utf-8")
    assert "PARTIAL · ON" in patched and "PARTIAL · OFF" in patched
    assert "paired fixed-vs-online experiment are not complete" in patched
    assert "controlled paired experiments and validated hysteresis evidence are not complete" in patched


def test_voice_stop_keeps_audio_suspended_until_recognizer_ends() -> None:
    package_root = Path(__file__).resolve().parents[1]
    source = (package_root / "PATCHES" / "apply_post_patches.py").read_text(encoding="utf-8")
    start = source.index("  const stopVoice = useCallback(() => {")
    end = source.index("  const startVoice = useCallback(() => {", start)
    block = source[start:end]
    assert "rec.stop?.()" in block
    assert "setListening(false)" in block
    assert "voiceEndTimer.current = window.setTimeout" in block
    assert "if (recRef.current === rec)" in block
    assert "}, 900)" in block
    assert block.index("if (rec)") < block.index("setListening(false)")
    assert "until the recognizer confirms onend" in block
    finish_start = source.index("    const finishTurn = () => {", start)
    finish_end = source.index("    r.onend = finishTurn", finish_start)
    assert "setListening(false)" in source[finish_start:finish_end]


def test_energy_report_contract_uses_energy_units_and_percentage_points(tmp_path: Path) -> None:
    package_root = Path(__file__).resolve().parents[1]
    module_path = package_root / "PATCHES" / "apply_post_patches.py"
    spec = importlib.util.spec_from_file_location("omnistock_energy_patches", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    reporting = tmp_path / "backend/app/services/reporting.py"
    client = tmp_path / "frontend/src/api/client.ts"
    report = tmp_path / "frontend/src/pages/Report.tsx"
    for path in (reporting, client, report):
        path.parent.mkdir(parents=True, exist_ok=True)
    reporting.write_text(
        '''                battery_min=rec["battery_min"], battery_used=rec["battery_start"] - rec["battery_end"],
                longest_stall=rec["longest_stall"],''',
        encoding="utf-8",
    )
    client.write_text(
        'actions: Record<string, number>; battery_start: number; battery_end: number; battery_min: number; battery_used: number',
        encoding="utf-8",
    )
    report.write_text(
        '<span>min {r.battery_min}% · used {r.battery_used}%</span>',
        encoding="utf-8",
    )

    module.patch_battery_reporting(tmp_path)
    backend_out = reporting.read_text(encoding="utf-8")
    client_out = client.read_text(encoding="utf-8")
    report_out = report.read_text(encoding="utf-8")
    assert 'energy_consumed=round(r.energy_consumed, 1)' in backend_out
    assert 'energy_charged=round(r.energy_charged, 1)' in backend_out
    assert 'battery_net_change_pct=' in backend_out
    assert 'energy_consumed: number; energy_charged: number; battery_net_change_pct: number' in client_out
    assert 'r.energy_consumed.toFixed(1)' in report_out
    assert 'r.energy_charged.toFixed(1)' in report_out
    assert 'r.battery_net_change_pct.toFixed(1)' in report_out


def test_environment_accounting_patch_tracks_gross_energy_and_occupied_dynamic_cells(tmp_path: Path) -> None:
    package_root = Path(__file__).resolve().parents[1]
    module_path = package_root / "PATCHES" / "apply_post_patches.py"
    spec = importlib.util.spec_from_file_location("omnistock_environment_accounting_patches", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    env_path = tmp_path / "backend/app/environment/env.py"
    env_path.parent.mkdir(parents=True)
    env_path.write_text(
        '''from dataclasses import dataclass

@dataclass
class Robot:
    collisions: int = 0
    invalid_actions: int = 0
    warned: bool = False

class WarehouseEnv:
    def blocked_cells(self): return set()
    def _events_tick(self):
        if spawn < event_rate:
            if kind_r < 0.7:
                cell = BLOCKABLE[cell_i]
                blocked = set(self.blocked_cells()) | {cell}
                if cell not in self.blocked_cells() and connected(blocked):
                    pass
    def step(self, actions):
        # 6-8. commit, effects, battery
        for rid in active:
            if valid[rid] and a == CHARGE:
                r.battery = min(BATTERY["capacity"], r.battery + BATTERY["charge_rate"])
                r.anim = "charging"
            elif moved:
                r.battery -= BATTERY["move_cost"]
            else:
                r.battery -= BATTERY["idle_cost"]
''',
        encoding="utf-8",
    )

    module.patch_environment_accounting(tmp_path)
    patched = env_path.read_text(encoding="utf-8")
    assert "energy_consumed: float = 0.0" in patched
    assert "energy_charged: float = 0.0" in patched
    assert "cell not in occupied" in patched
    assert "r.energy_consumed += consumed" in patched
    assert "r.energy_charged += charged" in patched
    compile(patched, str(env_path), "exec")


def test_report_imports_do_not_keep_removed_planner_or_cell_symbols() -> None:
    """The report patch must not leave TS noUnusedLocals failures after route chart removal."""
    source = (Path(__file__).resolve().parents[1] / "PATCHES" / "apply_post_patches.py").read_text(encoding="utf-8")
    assert "'Navigation, Play, RefreshCw, Route, ShieldAlert',\n        'Navigation, Play, RefreshCw, ShieldAlert'" in source
    assert "'CartesianGrid, Cell, ComposedChart',\n        'CartesianGrid, ComposedChart'" in source
    assert "remove route-only RobotView type import" in source


def test_microphone_errors_release_audio_only_through_shutdown_path() -> None:
    source = (Path(__file__).resolve().parents[1] / "PATCHES" / "apply_post_patches.py").read_text(encoding="utf-8")
    start = source.index("    r.onerror = (e: any) => {", source.index("def patch_voice_runtime"))
    end = source.index("    const finishTurn = () => {", start)
    block = source[start:end]
    assert "Microphone permission denied." in block
    assert "stopVoice() // keep audio suspended until onend or the bounded shutdown watchdog" in block
    assert "setVoiceOn(false)" not in block
    assert "[SR, ask, setListening, stopVoice]" in source
