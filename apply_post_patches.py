#!/usr/bin/env python3
"""Second-stage, revision-guarded fixes for the OMNISTOCK omnistock branch.

This script is intentionally fail-closed. It removes all auxiliary route-planner comparison/report/UI surfaces, while retaining only internal distance helpers required by environment dynamics, then fixes online learning semantics,
and removes stale reporting/UI types. Robot mechanics are never touched.
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path


def fail(message: str) -> None:
    raise SystemExit(f"POST-PATCH ABORTED: {message}")


def read(root: Path, rel: str) -> tuple[Path, str]:
    p = root / rel
    if not p.is_file():
        fail(f"required file missing: {rel}")
    return p, p.read_text(encoding="utf-8")


def write(p: Path, s: str) -> None:
    p.write_text(s, encoding="utf-8", newline="\n")


def replace_once(s: str, old: str, new: str, label: str) -> str:
    n = s.count(old)
    if n != 1:
        fail(f"{label}: expected one exact source block, found {n}")
    return s.replace(old, new, 1)


def replace_region(s: str, start: str, end: str, new: str, label: str) -> str:
    a = s.find(start)
    if a < 0:
        fail(f"{label}: start marker missing")
    b = s.find(end, a + len(start))
    if b < 0 or s.find(start, a + len(start)) >= 0:
        fail(f"{label}: missing/ambiguous boundary markers")
    return s[:a] + new + s[b:]



def patch_checkpoint_integrity(root: Path) -> None:
    rel = "backend/app/algorithms/agents.py"
    p, s = read(root, rel)
    s = replace_once(s, "import json\nimport os\n", "import hashlib\nimport json\nimport os\nimport tempfile\nfrom app.environment.env import ENCODER_VERSION, THEORETICAL_STATE_SPACE\nfrom app.environment.layout import LAYOUT_ID\n", "checkpoint integrity imports and canonical schema imports")
    s = replace_once(s,
        """    def update(self, s, a, r, s2, terminated, mask2=None, a2=None):
        target = r if terminated else r + self.gamma * self.bootstrap(s2, mask2, a2)
        q = self.row(s)
        q[a] += self.alpha * (target - q[a])
        self.updates += 1""",
        """    def update(self, s, a, r, s2, terminated, mask2=None, a2=None, bootstrap_value=None):
        if terminated:
            target = r
        else:
            boot = self.bootstrap(s2, mask2, a2) if bootstrap_value is None else float(bootstrap_value)
            target = r + self.gamma * boot
        q = self.row(s)
        q[a] += self.alpha * (target - q[a])
        self.updates += 1""",
        "allow joint-step updates to use precomputed bootstrap values")
    block = '''    # ---- checkpoints
    def save(self, path, meta=None):
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        keys = np.fromiter(self.Q.keys(), dtype=np.int64, count=len(self.Q))
        vals = np.stack(list(self.Q.values())) if self.Q else np.zeros((0, N_ACTIONS), np.float32)
        fd, tmp_npz = tempfile.mkstemp(prefix=".omnistock_checkpoint_", suffix=".npz", dir=directory)
        os.close(fd)
        fd, tmp_json = tempfile.mkstemp(prefix=".omnistock_meta_", suffix=".json", dir=directory)
        os.close(fd)
        meta_path = os.path.splitext(path)[0] + ".json"
        try:
            np.savez_compressed(tmp_npz, keys=keys, values=vals)
            os.replace(tmp_npz, path)
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
            payload = {
                **(meta or {}),
                "schema_version": 2,
                "algorithm": self.algorithm,
                "encoder": ENCODER_VERSION,
                "layout_id": LAYOUT_ID,
                "theoretical_state_space": THEORETICAL_STATE_SPACE,
                "q_table_size": len(self.Q),
                "alpha": self.alpha,
                "gamma": self.gamma,
                "sha256": digest.hexdigest(),
            }
            with open(tmp_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_json, meta_path)
        finally:
            for temp in (tmp_npz, tmp_json):
                try:
                    if os.path.exists(temp):
                        os.remove(temp)
                except OSError:
                    pass

    def load(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        meta_path = os.path.splitext(path)[0] + ".json"
        if not os.path.isfile(meta_path):
            raise ValueError(f"Checkpoint metadata is missing: {meta_path}")
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Checkpoint metadata is invalid: {exc}") from exc
        if (meta.get("encoder") != ENCODER_VERSION or meta.get("schema_version") != 2
                or meta.get("layout_id") != LAYOUT_ID
                or meta.get("theoretical_state_space") != THEORETICAL_STATE_SPACE):
            raise ValueError(f"Checkpoint schema/layout/encoder mismatch; retrain for {LAYOUT_ID} / {ENCODER_VERSION}.")
        if meta.get("algorithm") != self.algorithm:
            raise ValueError(f"Checkpoint algorithm mismatch: expected {self.algorithm}, got {meta.get('algorithm')!r}.")
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if not meta.get("sha256") or digest.hexdigest() != meta["sha256"]:
            raise ValueError("Checkpoint checksum mismatch; the policy file may be partial or corrupted.")
        with np.load(path, allow_pickle=False) as d:
            keys = d["keys"]
            values = d["values"]
            if keys.ndim != 1 or values.ndim != 2 or values.shape != (len(keys), N_ACTIONS):
                raise ValueError("Checkpoint Q-table has an invalid shape.")
            if len(set(int(k) for k in keys)) != len(keys):
                raise ValueError("Checkpoint contains duplicate state IDs.")
            if len(keys) and (int(keys.min()) < 0 or int(keys.max()) >= THEORETICAL_STATE_SPACE):
                raise ValueError(f"Checkpoint contains state IDs outside the {ENCODER_VERSION} state space.")
            if not np.isfinite(values).all():
                raise ValueError("Checkpoint contains NaN or infinite Q-values.")
            if int(meta.get("q_table_size", -1)) != len(keys):
                raise ValueError("Checkpoint metadata row count does not match the Q-table.")
            q_new = {int(k): v.astype(np.float32) for k, v in zip(keys, values)}
        self.Q = q_new
        return self
'''
    s = replace_region(s, "    # ---- checkpoints\n", "\n\nclass QLearning", block, "atomic versioned checkpoint read/write")
    write(p, s)

    rel = "backend/app/services/simulation.py"
    p, s = read(root, rel)
    s = replace_once(s, "import copy\nimport json\n", "import copy\nimport hashlib\nimport json\n", "checkpoint digest verification import")
    s = replace_once(s,
        "from app.environment.env import WarehouseEnv, ACTIONS",
        "from app.environment.env import WarehouseEnv, ACTIONS, ENCODER_VERSION, THEORETICAL_STATE_SPACE\nfrom app.environment.layout import LAYOUT_ID",
        "share canonical checkpoint schema constants with the policy registry")
    # Meta reads should fail closed, not crash /agents or the UI on a partial JSON file.
    s = replace_once(s,
        '''    def trained(self, name):
        if name.startswith("ensemble"):
            return all(os.path.exists(self.path(n)) for n in ALGORITHMS)
        return os.path.exists(self.path(name))
    def meta(self, name):
        p = os.path.join(CKPT, f"{name}.json")
        return json.load(open(p)) if os.path.exists(p) else None''',
        '''    def trained(self, name):
        if name.startswith("ensemble"):
            return all(self.trained(n) for n in ALGORITHMS)
        return os.path.exists(self.path(name)) and self.meta(name) is not None

    def meta(self, name):
        p = os.path.join(CKPT, f"{name}.json")
        if not os.path.isfile(p):
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if (meta.get("encoder") != ENCODER_VERSION or meta.get("schema_version") != 2
                    or meta.get("layout_id") != LAYOUT_ID
                    or meta.get("theoretical_state_space") != THEORETICAL_STATE_SPACE):
                return None
            if meta.get("algorithm") != name or not meta.get("sha256"):
                return None
            checkpoint = self.path(name)
            if not os.path.isfile(checkpoint):
                return None
            digest = hashlib.sha256()
            with open(checkpoint, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != meta["sha256"]:
                return None
            return meta
        except (OSError, ValueError, TypeError):
            return None''',
        "robust version-aware checkpoint registry")
    s = replace_once(s,
        '''        mtime = os.path.getmtime(self.path(name))
        if name not in self._cache or self._cache[name][0] != mtime:
            self._cache[name] = (mtime, ALGORITHMS[name]().load(self.path(name)))
        return self._cache[name][1]''',
        '''        mtime = (os.path.getmtime(self.path(name)), os.path.getmtime(os.path.splitext(self.path(name))[0] + ".json"))
        if name not in self._cache or self._cache[name][0] != mtime:
            self._cache[name] = (mtime, ALGORITHMS[name]().load(self.path(name)))
        return self._cache[name][1]''',
        "checkpoint cache tracks metadata revisions")
    write(p, s)

    # Give users an accurate API error for corrupt or incompatible checkpoints.
    rel = "backend/app/main.py"
    p, s = read(root, rel)
    s = replace_once(s,
        '''    except ValueError as e:
        raise HTTPException(409, {"code": str(e), "message": "Online learning needs a single trained policy (not the Ensemble)."})''',
        '''    except ValueError as e:
        code = str(e)
        message = ("Online learning requires one trained single-policy agent, not an Ensemble."
                   if code == "ONLINE_REQUIRES_SINGLE_POLICY" else
                   "The selected checkpoint is incompatible or corrupted. Retrain this policy for the 16x16 se-1.2 environment.")
        raise HTTPException(409, {"code": code, "message": message})''',
        "accurate checkpoint error response")
    write(p, s)



def patch_inactive_occupancy_mask(root: Path) -> None:
    rel = "backend/app/environment/env.py"
    p, s = read(root, rel)
    s = replace_once(s,
        """        for a, (dx, dy) in MOVES.items():
            n = (x + dx, y + dy)
            mask[a] = n in FREE and n not in blocked""",
        """        inactive_positions = {other.pos for other_id, other in self.robots.items()
                              if other_id != rid and other.status != "active"}
        for a, (dx, dy) in MOVES.items():
            n = (x + dx, y + dy)
            # Active teammates may move away simultaneously; terminal robots remain physical obstacles.
            mask[a] = n in FREE and n not in blocked and n not in inactive_positions""",
        "mask moves into cells occupied by inactive robots")
    s = replace_once(s,
        """        hazards = {o.pos for o in self.obstacles} | {o.next for o in self.obstacles} | \\
                  {o.pos for k, o in self.robots.items() if k != rid and o.status == "active"}""",
        """        hazards = {o.pos for o in self.obstacles} | {o.next for o in self.obstacles} | \\
                  {o.pos for k, o in self.robots.items() if k != rid}""",
        "state encoder must observe all physical teammate occupancy")
    write(p, s)


def patch_training_reliability(root: Path) -> None:
    rel = "backend/app/training/train.py"
    p, s = read(root, rel)
    # With a shared team Q-table, sample every robot's next action before applying
    # either robot's update. This avoids iteration-order bias in the same joint step.
    old_loop = """        res = env.step(acts)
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
        acts = nxt"""
    new_loop = """        res = env.step(acts)
        nxt = {}
        transitions = {}
        # Phase 1: calculate every bootstrap target from the same pre-update Q-table.
        # Only SARSA samples a next behavior action here, because it must execute
        # the exact action used by its on-policy target. QL/Expected-SARSA bootstrap
        # values do not require an action sample.
        for rid, r in res.items():
            if r["outcome"]:
                outcomes[rid] = r["outcome"]
            alive = not (r["terminated"] or r["truncated"])
            mask2 = env.valid_actions(rid) if not r["terminated"] else None
            needs_bootstrap_action = agent.algorithm == "sarsa" and mask2 is not None and (alive or learn)
            a2 = agent.act(r["obs"], mask2, None if learn else 0.0) if needs_bootstrap_action else None
            bootstrap_value = agent.bootstrap(r["obs"], mask2, a2) if learn and not r["terminated"] else 0.0
            transitions[rid] = (alive, mask2, a2, bootstrap_value)

        # Phase 2: only after every next action AND bootstrap value are fixed from
        # the same pre-update Q-table do the shared-policy updates run.
        for rid, r in res.items():
            alive, mask2, a2, bootstrap_value = transitions[rid]
            if learn:
                agent.update(obs[rid], acts[rid], r["reward"] + r["shaping"], r["obs"], r["terminated"], mask2, a2, bootstrap_value)
            for ob in observers:
                ob(rid, obs[rid], acts[rid], r, mask2)
            if alive and agent.algorithm == "sarsa":
                nxt[rid] = a2
            obs[rid] = r["obs"]
        if agent.algorithm != "sarsa":
            # Q-Learning and Expected SARSA choose behavior actions from the updated
            # policy at the next state; do not force a pre-update stale action.
            nxt = {rid: agent.act(obs[rid], env.valid_actions(rid), None if learn else 0.0)
                   for rid in env.active_ids()}
        acts = nxt"""
    s = replace_once(s, old_loop, new_loop, "batch shared-team learning updates without robot iteration-order bias")
    s = s.replace("REACHABLE_BOUND_MULTI", "FREE_CELL_ENCODER_BOUND")
    s = replace_once(s, "coverage_of_reachable_bound", "coverage_of_free_cell_encoder_bound", "honest state coverage metric name")
    s = replace_once(s,
        """    os.makedirs(CKPT, exist_ok=True)
    agent.save(os.path.join(CKPT, f"{name}.npz"),""",
        """    if win:
        curve.append({"episode": episodes, "success_rate": float(np.mean([w["success"] for w in win])),
                      "avg_reward": float(np.mean([w["reward"] for w in win])),
                      "avg_deliveries": float(np.mean([w["deliveries"] for w in win])),
                      "epsilon": agent.epsilon, "q_table_size": len(agent.Q)})
    os.makedirs(CKPT, exist_ok=True)
    agent.save(os.path.join(CKPT, f"{name}.npz"),""",
        "record final partial training window")
    s = replace_once(s,
        """    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)""",
        """    a = ap.parse_args()
    if a.episodes < 1:
        ap.error("--episodes must be a positive integer")
    os.makedirs(RESULTS, exist_ok=True)""",
        "reject empty training runs")
    write(p, s)


def patch_environment_accounting(root: Path) -> None:
    rel = "backend/app/environment/env.py"
    p, s = read(root, rel)
    s = replace_once(s,
        '''    collisions: int = 0
    invalid_actions: int = 0
    warned: bool = False''',
        '''    collisions: int = 0
    invalid_actions: int = 0
    energy_consumed: float = 0.0
    energy_charged: float = 0.0
    warned: bool = False''',
        "track gross battery consumption and charging")
    s = replace_once(s,
        '''        # 6-8. commit, effects, battery
        for rid in active:''',
        '''        # A robot that already finished/crashed/depleted remains physically present.
        # Active robots may not move into its occupied cell.
        active_set = set(active)
        for rid in active:
            for other_id in self.robot_ids:
                if other_id in active_set:
                    continue
                occupied = self.robots[other_id].pos
                if dest[rid] == occupied and dest[rid] != self.robots[rid].pos:
                    crashed.add(rid)
                    self.tick_events.append({"type": "collision", "message": f"{rid} attempted to enter occupied cell of inactive {other_id}"})

        # 6-8. commit, effects, battery
        for rid in active:''',
        "stationary robot occupancy collision check")
    s = replace_once(s,
        '''            if valid[rid] and a == CHARGE:
                r.battery = min(BATTERY["capacity"], r.battery + BATTERY["charge_rate"])
                r.anim = "charging"
            elif moved:
                r.battery -= BATTERY["move_cost"]
            else:
                r.battery -= BATTERY["idle_cost"]''',
        '''            if valid[rid] and a == CHARGE:
                charged = min(BATTERY["charge_rate"], BATTERY["capacity"] - r.battery)
                r.battery += charged
                r.energy_charged += charged
                r.anim = "charging"
            elif moved:
                consumed = min(r.battery, BATTERY["move_cost"])
                r.battery -= BATTERY["move_cost"]
                r.energy_consumed += consumed
            else:
                consumed = min(r.battery, BATTERY["idle_cost"])
                r.battery -= BATTERY["idle_cost"]
                r.energy_consumed += consumed''',
        "account for actual energy consumed and charged")
    # Random aisle blockages must never spawn under a robot or moving forklift.
    # Such a blockage would not be a meaningful environmental obstacle and can
    # make a robot appear embedded inside a blocked tile.
    s = replace_once(s,
        '''            if kind_r < 0.7:
                cell = BLOCKABLE[cell_i]
                blocked = set(self.blocked_cells()) | {cell}
                if cell not in self.blocked_cells() and connected(blocked):
''',
        '''            if kind_r < 0.7:
                cell = BLOCKABLE[cell_i]
                occupied = {r.pos for r in self.robots.values()} | {o.pos for o in self.obstacles}
                blocked_now = self.blocked_cells()
                blocked = set(blocked_now) | {cell}
                if cell not in blocked_now and cell not in occupied and connected(blocked):
''',
        "do not spawn random blockage on a robot or forklift cell")
    write(p, s)


def patch_battery_reporting(root: Path) -> None:
    rel = "backend/app/services/reporting.py"
    p, s = read(root, rel)
    s = replace_once(s,
        '''                battery_min=rec["battery_min"], battery_used=rec["battery_start"] - rec["battery_end"],
                longest_stall=rec["longest_stall"],''',
        '''                battery_min=rec["battery_min"], energy_consumed=round(r.energy_consumed, 1),
                energy_charged=round(r.energy_charged, 1),
                battery_net_change_pct=round(rec["battery_end"] - rec["battery_start"], 1),
                longest_stall=rec["longest_stall"],''',
        "gross energy metrics in episode report")
    write(p, s)

    rel = "frontend/src/api/client.ts"
    p, s = read(root, rel)
    s = replace_once(s,
        'actions: Record<string, number>; battery_start: number; battery_end: number; battery_min: number; battery_used: number',
        'actions: Record<string, number>; battery_start: number; battery_end: number; battery_min: number; energy_consumed: number; energy_charged: number; battery_net_change_pct: number',
        "report battery data contract")
    write(p, s)

    rel = "frontend/src/pages/Report.tsx"
    p, s = read(root, rel)
    s = replace_once(s,
        '<span>min {r.battery_min}% · used {r.battery_used}%</span>',
        '<span>min {r.battery_min}% · energy consumed {r.energy_consumed.toFixed(1)} units · charged {r.energy_charged.toFixed(1)} units · net battery change {r.battery_net_change_pct.toFixed(1)} pp</span>',
        "display gross energy consumption and charging")
    write(p, s)


def patch_simulation_lock(root: Path) -> None:
    rel = "backend/app/services/simulation.py"
    p, s = read(root, rel)
    s = replace_once(s,
        '        self._task = None\n',
        '        self._task = None\n        self._state_lock = asyncio.Lock()\n',
        "serialize simulation state transitions")

    s = replace_region(s,
        '    async def start(self):\n',
        '    def _ensure_task(self):\n',
        '''    async def start(self):
        async with self._state_lock:
            if self.status != "running":
                if self.env is None or self._needs_new_episode or self.env.done():
                    self._new_episode()
                self.status = "running"
                self._ensure_task()
            view = self.state_view()
        await self.broadcast({"type": "state", **view})
        return view

    async def pause(self):
        async with self._state_lock:
            self.status = "paused"
            view = self.state_view()
        await self.broadcast({"type": "state", **view})
        return view

    async def resume(self):
        if self.env is None:
            return await self.start()
        async with self._state_lock:
            if self._needs_new_episode:
                self._new_episode()
            self.status = "running"
            self._ensure_task()
            view = self.state_view()
        await self.broadcast({"type": "state", **view})
        return view

    async def reset(self):
        old_task = None
        async with self._state_lock:
            self.status = "idle"
            old_task, self._task = self._task, None
            if old_task is not None and old_task is not asyncio.current_task() and not old_task.done():
                old_task.cancel()
            self.env, self.episode = None, 0
            self.session = {"episodes": 0, "successes": 0, "rewards": [], "deliveries": 0, "robot_successes": 0, "robot_episodes": 0}
            self.recent.clear()
            self.online_agent, self.online_updates = None, 0
            self._pending_actions = {}
            self._needs_new_episode = False
            self._episode_pause = 0
            self.agent = None
            self.recorder, self.last_episode = None, None
            self.episode_history.clear()
            self.log("reset", "Simulation reset")
            view = self.state_view()
        if old_task is not None and old_task is not asyncio.current_task():
            await asyncio.gather(old_task, return_exceptions=True)
        await self.broadcast({"type": "state", **view})
        return view

    async def single_step(self):
        async with self._state_lock:
            if self.env is None or self._needs_new_episode or self.env.done():
                self._new_episode()
            self.status = "paused"
            await self._tick_locked()
            view = self.state_view()
        await self.broadcast({"type": "state", **view})
        return view

''',
        "serialized start/pause/resume/reset/single-step controls")

    old_run = '''    async def _run(self):
        while self.status == "running":
            if self._episode_pause > 0:
                self._episode_pause -= 1
                if self._episode_pause == 0:
                    self._new_episode()
            else:
                await self._tick()
            await asyncio.sleep(1.0 / max(0.25, float(self.config["speed"])))

    # ------------------------------------------------------------ one tick
    async def _tick(self):'''
    new_run = '''    async def _run(self):
        # Keep one worker alive across pause/resume. It exits only on reset/idle.
        while self.status != "idle":
            if self.status == "paused":
                await asyncio.sleep(0.05)
                continue
            if self.status != "running":
                await asyncio.sleep(0.05)
                continue
            try:
                if self._episode_pause > 0:
                    async with self._state_lock:
                        if self.status != "running":
                            continue
                        self._episode_pause -= 1
                        if self._episode_pause == 0:
                            self._new_episode()
                else:
                    await self._tick()
                await asyncio.sleep(1.0 / max(0.25, float(self.config["speed"])))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                async with self._state_lock:
                    self.status = "paused"
                    event = self.log("runtime_error", f"Simulation paused after an internal error: {type(exc).__name__}: {exc}")
                    view = self.state_view()
                await self.broadcast({"type": "runtime_error", "event": event, **view})

    # ------------------------------------------------------------ one tick
    async def _tick(self):
        async with self._state_lock:
            if self.status != "running":
                return
            await self._tick_locked()

    async def _tick_locked(self):'''
    s = replace_once(s, old_run, new_run, "serialize background ticks against user controls")
    write(p, s)

def patch_online_rl(root: Path) -> None:
    rel = "backend/app/services/simulation.py"
    p, s = read(root, rel)
    old_policy = '''    def _policy(self):
        base = self.registry.get(self.config["agent"])
        if self.config["online_learning"]:
            if self.config["agent"] not in ALGORITHMS:
                raise ValueError("ONLINE_REQUIRES_SINGLE_POLICY")
            if self.online_agent is None:
                self.online_agent = QLearning(alpha=0.1, gamma=0.99, epsilon=0.02)
                self.online_agent.Q = copy.deepcopy(base.Q)      # fork; the frozen checkpoint is never modified
                self.online_updates = 0
            return self.online_agent
        return base'''
    new_policy = '''    def _policy(self):
        base = self.registry.get(self.config["agent"])
        if self.config["online_learning"]:
            if self.config["agent"] not in ALGORITHMS:
                raise ValueError("ONLINE_REQUIRES_SINGLE_POLICY")
            if self.online_agent is None:
                # Fork the selected algorithm, not a hard-coded Q-Learning agent.
                # This preserves Q-Learning / SARSA / Expected-SARSA update semantics.
                self.online_agent = copy.deepcopy(base)
                self.online_agent.Q = copy.deepcopy(base.Q)
                self.online_agent.epsilon = 0.02
                self.online_updates = 0
            return self.online_agent
        return base'''
    s = replace_once(s, old_policy, new_policy, "selected-algorithm online policy fork")

    old_tick = '''    async def _tick_locked(self):
        env, agent = self.env, self.agent
        acts = {rid: agent.act(self._obs[rid], env.valid_actions(rid), 0.02 if agent is self.online_agent else 0.0)
                for rid in env.active_ids()}
        res = env.step(acts)
        for rid, r in res.items():
            if agent is self.online_agent:
                mask2 = env.valid_actions(rid) if not r["terminated"] else None
                agent.update(self._obs[rid], acts[rid], r["reward"] + r["shaping"], r["obs"], r["terminated"], mask2)
                self.online_updates += 1
            self._obs[rid] = r["obs"]'''
    new_tick = '''    async def _tick_locked(self):
        env, agent = self.env, self.agent
        online = agent is not None and agent is self.online_agent
        epsilon = 0.02 if online else 0.0
        uses_sarsa = online and agent.algorithm == "sarsa"

        # SARSA must execute the same next action it bootstraps from. Q-Learning
        # and Expected SARSA sample the next behavior action after the current update.
        acts = {}
        for rid in env.active_ids():
            pending = self._pending_actions.pop(rid, None) if uses_sarsa else None
            acts[rid] = pending if pending is not None else agent.act(self._obs[rid], env.valid_actions(rid), epsilon)

        res = env.step(acts)
        next_actions = {}
        next_masks = {}
        bootstrap_values = {}
        for rid, r in res.items():
            mask2 = env.valid_actions(rid) if not r["terminated"] else None
            next_masks[rid] = mask2
            if uses_sarsa and mask2 is not None:
                next_actions[rid] = agent.act(r["obs"], mask2, epsilon)
        if online:
            for rid, r in res.items():
                if r["terminated"]:
                    bootstrap_values[rid] = 0.0
                else:
                    bootstrap_values[rid] = agent.bootstrap(r["obs"], next_masks[rid], next_actions.get(rid))

        # All next actions and target values are captured against the same
        # pre-update Q table before applying either robot's online update.
        for rid, r in res.items():
            mask2 = next_masks[rid]
            a2 = next_actions.get(rid)
            if online:
                agent.update(self._obs[rid], acts[rid], r["reward"] + r["shaping"],
                             r["obs"], r["terminated"], mask2, a2, bootstrap_values[rid])
                self.online_updates += 1
            self._obs[rid] = r["obs"]
        if uses_sarsa:
            self._pending_actions = {rid: action for rid, action in next_actions.items()
                                     if not res[rid]["truncated"]}
        elif online:
            self._pending_actions = {}'''
    s = replace_once(s, old_tick, new_tick, "algorithm-correct online transition update")
    s = s.replace("from app.algorithms.agents import ALGORITHMS, EnsembleAgent, QLearning", "from app.algorithms.agents import ALGORITHMS, EnsembleAgent")

    # Pending SARSA actions must never leak across episodes or after a reset.
    s = replace_once(s,
        '        self.online_agent, self.online_updates = None, 0\n        self.env = None',
        '        self.online_agent, self.online_updates = None, 0\n        self._pending_actions = {}\n        self._needs_new_episode = False\n        self.env = None',
        "online pending-action and episode-flag initialization")
    s = replace_once(s,
        '        self._obs = self.env.reset(difficulty=self.config["difficulty"])\n        self.episode += 1',
        '        self._obs = self.env.reset(difficulty=self.config["difficulty"])\n        self._pending_actions = {}\n        self._needs_new_episode = False\n        self._episode_pause = 0\n        self.episode += 1',
        "clear pending actions and stale inter-episode pause at episode boundary")

    # Do not permit policy identity to drift under a live episode's metadata.
    old_config = '''    def configure(self, **kw):
        for k, v in kw.items():
            if v is not None and k in self.config:
                self.config[k] = v
        if "online_learning" in kw and kw["online_learning"] is not None:
            self.online_agent = None
        return self.config'''
    new_config = '''    async def configure(self, **kw):
        async with self._state_lock:
            updates = {k: v for k, v in kw.items() if v is not None and k in self.config}
            candidate = {**self.config, **updates}
            if candidate["agent"] not in AGENT_LABELS:
                raise ValueError("INVALID_AGENT")
            if candidate["difficulty"] not in LEVELS:
                raise ValueError("INVALID_DIFFICULTY")
            if isinstance(candidate["num_robots"], bool) or candidate["num_robots"] not in (1, 2):
                raise ValueError("INVALID_ROBOT_COUNT")
            try:
                speed = float(candidate["speed"])
            except (TypeError, ValueError):
                raise ValueError("INVALID_SPEED") from None
            if not np.isfinite(speed) or not 0.25 <= speed <= 20.0:
                raise ValueError("INVALID_SPEED")
            candidate["speed"] = speed
            if candidate["online_learning"] and candidate["agent"] not in ALGORITHMS:
                raise ValueError("ONLINE_REQUIRES_SINGLE_POLICY")
            policy_fields = ("agent", "online_learning", "difficulty", "num_robots")
            changed_policy = any(k in updates and updates[k] != self.config[k] for k in policy_fields)
            if changed_policy and self.status == "running":
                raise ValueError("PAUSE_BEFORE_POLICY_CHANGE")
            self.config.update(updates)
            if changed_policy:
                self.online_agent = None
                self.online_updates = 0
                self._pending_actions = {}
                self._needs_new_episode = True
            return dict(self.config)'''
    s = replace_once(s, old_config, new_config, "safe policy reconfiguration")
    write(p, s)

    # Translate the deliberate 409 response instead of exposing an HTTP 500.
    rel = "backend/app/main.py"
    p, s = read(root, rel)
    old_endpoint = '''@app.post(f"{API}/simulation/configure")
async def configure(cfg: SimConfig):
    c = sim.configure(**cfg.model_dump())
    await sim.broadcast({"type": "state", **sim.state_view()})
    return c'''
    new_endpoint = '''@app.post(f"{API}/simulation/configure")
async def configure(cfg: SimConfig):
    try:
        c = await sim.configure(**cfg.model_dump())
    except ValueError as e:
        code = str(e)
        message = ("Pause the simulation before changing the policy, difficulty, online-learning mode or fleet size."
                   if code == "PAUSE_BEFORE_POLICY_CHANGE" else
                   "Online learning requires one single-policy agent. Select Q-Learning, SARSA or Expected SARSA first."
                   if code == "ONLINE_REQUIRES_SINGLE_POLICY" else
                   "Choose one of the available trained algorithms or ensemble policies."
                   if code == "INVALID_AGENT" else
                   "Difficulty must be easy, medium or hard."
                   if code == "INVALID_DIFFICULTY" else
                   "The warehouse supports one or two robots only."
                   if code == "INVALID_ROBOT_COUNT" else
                   "Simulation speed must be a finite number from 0.25 to 20."
                   if code == "INVALID_SPEED" else code)
        raise HTTPException(409, {"code": code, "message": message})
    await sim.broadcast({"type": "state", **sim.state_view()})
    return c'''
    s = replace_once(s, old_endpoint, new_endpoint, "configuration conflict response")
    write(p, s)




def patch_async_assistant_configuration(root: Path) -> None:
    rel = "backend/app/assistant/commands.py"
    p, s = read(root, rel)
    for old, new, label in [
        ("    c.sim.configure(speed=float(v)); await _broadcast(c.sim)", "    await c.sim.configure(speed=float(v)); await _broadcast(c.sim)", "await speed configuration"),
        ("    c.sim.configure(difficulty=lv); await _broadcast(c.sim)", "    await c.sim.configure(difficulty=lv); await _broadcast(c.sim)", "await difficulty configuration"),
        ("    c.sim.configure(agent=a); await _broadcast(c.sim)", "    await c.sim.configure(agent=a); await _broadcast(c.sim)", "await algorithm configuration"),
        ("    c.sim.configure(**{key: on}); await _broadcast(c.sim)", "    await c.sim.configure(**{key: on}); await _broadcast(c.sim)", "await learning-toggle configuration"),
    ]:
        s = replace_once(s, old, new, label)
    s = replace_once(s,
        """            except ValueError as e:
                return {"reply": f"I couldn't do that: {e}.", "action": it.name, "ui": None}""",
        """            except LookupError:
                return {"reply": "No compatible 16x16 policy checkpoint is available yet. Train the current algorithms before starting the simulation.", "action": it.name, "ui": {"route": "/training"}}
            except ValueError as e:
                code = str(e)
                if code == "PAUSE_BEFORE_POLICY_CHANGE":
                    reply = "Pause the simulation first. Then change the algorithm, difficulty, online-learning mode or robot count."
                elif code == "ONLINE_REQUIRES_SINGLE_POLICY":
                    reply = "Online learning needs one selected policy. Choose Q-Learning, SARSA or Expected SARSA instead of an ensemble."
                elif code == "INVALID_DIFFICULTY":
                    reply = "Choose easy, medium or hard difficulty."
                elif code == "INVALID_ROBOT_COUNT":
                    reply = "This warehouse supports one or two robots only."
                elif code == "INVALID_AGENT":
                    reply = "Choose a valid trained algorithm or ensemble policy."
                elif code == "INVALID_SPEED":
                    reply = "Simulation speed must be between 0.25 and 20."
                else:
                    reply = f"I couldn't do that: {code}."
                return {"reply": reply, "action": it.name, "ui": None}""",
        "translate OMNI configuration conflicts into actionable replies")
    s = s.replace("It drives the robots from the next episode; say restart to apply it now.",
                  "Pause the simulation before changing policies, then resume to start a fresh episode with this policy.")
    write(p, s)


def patch_api_encoder_and_config_validation(root: Path) -> None:
    rel = "backend/app/main.py"
    p, s = read(root, rel)
    s = replace_once(s, "from pydantic import BaseModel", "from pydantic import BaseModel, Field", "Pydantic config validation import")
    s = replace_once(s, "    speed: Optional[float] = None", "    speed: Optional[float] = Field(default=None, ge=0.25, le=20.0)", "bound simulation speed")
    s = replace_once(s, '"version": "se-1.1"', '"version": "se-1.2"', "API reports active state encoder version")
    old_extensions = (
        '"extensions": {"multi_agent": {"status": "partial", "note": "2 robots, shared policy, independent learners"},\n'
        '                           "online_learning": {"status": "implemented"}, "adaptive_environment": {"status": "implemented"},\n'
        '                           "hierarchical_rl": {"status": "not_implemented"}, "voice_gmm_hmm": {"status": "not_implemented", "note": "Recognition (MFCC + GMM-HMM) not built"},'
    )
    new_extensions = (
        '"extensions": {"multi_agent": {"status": "partial", "note": "Two robots cooperate through the shared environment; independent per-robot policies and a measured experiment are not integrated."},\n'
        '                           "online_learning": {"status": "partial", "note": "Selected-algorithm online updates are integrated; paired experiment and resumable parent-child lineage are not complete."},\n'
        '                           "adaptive_environment": {"status": "partial", "note": "Live episode-boundary difficulty adjustment exists; controlled paired experiment and hysteresis validation are not complete."},\n'
        '                           "hierarchical_rl": {"status": "not_implemented", "note": "Learned options/SMDP manager-worker policies are not integrated."},\n'
        '                           "voice_gmm_hmm": {"status": "not_implemented", "note": "MFCC + GMM-HMM recognition is not trained or integrated; browser SpeechRecognition remains the active input."},'
    )
    s = replace_once(s, old_extensions, new_extensions, "honest bonus extension status")
    old_guard = ('    except ValueError as e:\n'
                 '        code = str(e)\n'
                 '        message = ("Online learning requires one trained single-policy agent, not an Ensemble."\n'
                 '                   if code == "ONLINE_REQUIRES_SINGLE_POLICY" else\n'
                 '                   "The selected checkpoint is incompatible or corrupted. Retrain this policy for the 16x16 se-1.2 environment.")\n'
                 '        raise HTTPException(409, {"code": code, "message": message})')
    new_guard = ('    except ValueError as e:\n'
                 '        code = str(e)\n'
                 '        message = ("Online learning requires one trained single-policy agent, not an Ensemble." if code == "ONLINE_REQUIRES_SINGLE_POLICY" else\n'
                 '                   "Pause the simulation before changing the policy, difficulty, online-learning mode or fleet size." if code == "PAUSE_BEFORE_POLICY_CHANGE" else\n'
                 '                   "The selected checkpoint is incompatible or corrupted. Retrain this policy for the 16x16 se-1.2 environment.")\n'
                 '        raise HTTPException(409, {"code": code, "message": message})')
    s = replace_once(s, old_guard, new_guard, "simulation control errors distinguish policy and lifecycle conflicts")
    write(p, s)


def patch_voice_runtime(root: Path) -> None:
    rel = "frontend/src/stores/omni.tsx"
    p, s = read(root, rel)
    s = replace_once(s,
        "  const greetOnce = useCallback(() => {\n    if (sessionStorage.getItem(GREETED)) return\n    sessionStorage.setItem(GREETED, '1')\n    scheduler.enqueue({ text: GREETING, mood: 'GREETING', priority: 'user', key: 'greeting' })\n  }, [scheduler])",
        "  const greetOnce = useCallback(() => {\n    if (sessionStorage.getItem(GREETED)) return\n    sessionStorage.setItem(GREETED, '1')\n    scheduler.enqueue({ text: GREETING, mood: 'GREETING', priority: 'user', allowWhenOff: false, key: 'greeting' })\n  }, [scheduler])",
        "automatic welcome greeting respects Off mode")
    s = replace_once(s,
        "import { useNavigate } from 'react-router-dom'",
        "import { useLocation, useNavigate } from 'react-router-dom'",
        "observe route changes so the microphone cannot remain open on another page")
    s = replace_once(s,
        "  const navigate = useNavigate()\n",
        "  const navigate = useNavigate()\n  const location = useLocation()\n",
        "read router pathname for microphone lifecycle")
    s = replace_once(s,
        '  const unlockedRef = useRef(false); unlockedRef.current = unlocked\n',
        '  const unlockedRef = useRef(false); unlockedRef.current = unlocked\n'
        '  const [voiceOn, setVoiceOn] = useState(false)\n'
        '  const [voiceNote, setVoiceNote] = useState<string | null>(null)\n'
        "  const [heard, setHeard] = useState('')\n"
        '  const recRef = useRef<any>(null)\n'
        '  const voiceWanted = useRef(false)\n'
        '  const voiceEndTimer = useRef<number | null>(null)\n',
        "move voice refs above the ask callback")
    s = replace_once(s,
        '''  const recRef = useRef<any>(null)
  const voiceWanted = useRef(false)
  const [voiceOn, setVoiceOn] = useState(false)
  const [voiceNote, setVoiceNote] = useState<string | null>(null)
  const [heard, setHeard] = useState('')
''',
        '',
        "remove duplicate voice refs")

    ask_start = '  const ask = useCallback(async (text: string) => {'
    ask_end = '  const setListening = useCallback((on: boolean) => {'
    new_ask = '''  const ask = useCallback(async (text: string) => {
    const command = text.trim()
    if (!command) return ''
    // Claim the audio turn before stopping the recognizer, so there is no resume/play race.
    scheduler.suspend()
    voiceWanted.current = false
    setVoiceOn(false)
    const recognizer = recRef.current
    if (recognizer) {
      await new Promise<void>(resolve => {
        let settled = false
        const finish = () => {
          if (settled) return
          settled = true
          window.clearTimeout(fallback)
          if (voiceEndTimer.current != null) window.clearTimeout(voiceEndTimer.current)
          voiceEndTimer.current = null
          resolve()
        }
        const fallback = window.setTimeout(() => {
          // If a browser fails to dispatch onend, force-close capture before speech resumes.
          try { recognizer.abort?.() } catch { /* already ended */ }
          finish()
        }, 900)
        // This is an explicit typed-command takeover. Do not run a pending voice
        // transcript callback from the previous recognizer turn a second time.
        recognizer.onend = () => finish()
        recognizer.onresult = null
        try { recognizer.stop?.() } catch { finish() }
      })
    }
    recRef.current = null
    window.clearTimeout(idleTimer.current)
    setState('THINKING'); setBubble('…')
    try {
      const r = await api.command(command)
      if (r.ui) {
        const ui = r.ui
        if (ui.route && location.pathname !== ui.route) navigate(ui.route)
        if (ui.robot) selectRobot(ui.robot)
        setUiCmd(p => ({ ...ui, id: (p?.id ?? 0) + 1 }))
      }
      scheduler.resume()
      scheduler.enqueue({ text: r.reply, mood: r.intent ? 'EXPLAINING' : 'WARNING', priority: 'user' })
      return r.reply
    } catch (e: any) {
      scheduler.resume()
      scheduler.enqueue({ text: `I could not reach the backend: ${e.message}`, mood: 'WARNING', priority: 'user' })
      return ''
    }
  }, [scheduler, navigate, selectRobot, location.pathname])'''
    s = replace_region(s, ask_start, ask_end, new_ask, "half-duplex command processing")

    voice_start = '  const stopVoice = useCallback(() => {'
    voice_end = '  // read-only hook for verification in the browser console'
    new_voice = '''  const stopVoice = useCallback(() => {
    voiceWanted.current = false
    const rec = recRef.current
    if (rec) {
      setVoiceOn(true) // keep the UI in Listening until microphone shutdown is confirmed
      // Keep the scheduler suspended until the recognizer confirms onend. Releasing
      // audio immediately after abort can let TTS leak into the microphone tail.
      try { rec.stop?.() } catch {
        try { rec.abort?.() } catch { /* recognizer may already have ended */ }
      }
      if (voiceEndTimer.current != null) window.clearTimeout(voiceEndTimer.current)
      voiceEndTimer.current = window.setTimeout(() => {
        if (recRef.current === rec) {
          try { rec.abort?.() } catch { /* recognizer may already have ended */ }
          recRef.current = null
          setVoiceOn(false)
          setListening(false)
        }
        voiceEndTimer.current = null
      }, 900)
      return
    }
    setVoiceOn(false)
    setListening(false)
  }, [setListening])

  const startVoice = useCallback(() => {
    if (!SR) {
      setVoiceNote('Speech recognition is not available in this browser — type commands on the Voice page.')
      return
    }
    if (recRef.current) return
    setListening(true)
    voiceWanted.current = true
    let handled = false
    let pendingTranscript = ''
    let turnFinished = false
    let endWatchdog: number | undefined
    const r = new SR()
    r.lang = 'en-US'
    r.continuous = false
    r.interimResults = true
    r.onresult = (e: any) => {
      if (!voiceWanted.current || handled) return
      for (let i = e.resultIndex ?? 0; i < e.results.length; i++) {
        const result = e.results[i]
        if (!result.isFinal) continue
        const transcript = String(result[0]?.transcript ?? '').trim()
        if (!transcript) continue
        handled = true
        pendingTranscript = transcript
        setHeard(transcript)
        // Wait for onend before calling the backend: the microphone must close first.
        try {
          r.stop()
          endWatchdog = window.setTimeout(() => {
            try { r.abort?.() } catch { /* already ended */ }
            finishTurn()
          }, 700)
        } catch { finishTurn() }
        break
      }
    }
    r.onerror = (e: any) => {
      if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
        setVoiceNote('Microphone permission denied.')
        stopVoice() // keep audio suspended until onend or the bounded shutdown watchdog
      } else if (e.error !== 'no-speech' && e.error !== 'aborted') {
        setVoiceNote(`Microphone: ${e.error}`)
        stopVoice()
      }
    }
    const finishTurn = () => {
      if (turnFinished) return
      turnFinished = true
      if (endWatchdog !== undefined) window.clearTimeout(endWatchdog)
      if (voiceEndTimer.current != null) window.clearTimeout(voiceEndTimer.current)
      voiceEndTimer.current = null
      if (recRef.current === r) recRef.current = null
      if (handled && pendingTranscript) {
        voiceWanted.current = false
        setVoiceOn(false)
        void ask(pendingTranscript)
      } else if (voiceWanted.current) {
        voiceWanted.current = false
        setVoiceOn(false)
        setVoiceNote('No speech detected. Tap the microphone and try again.')
        setListening(false)
      } else {
        setVoiceOn(false)
        setListening(false) // only release the audio turn once the browser confirms microphone closure
      }
    }
    r.onend = finishTurn
    try {
      r.start()
      recRef.current = r
      setVoiceOn(true)
      setVoiceNote(null)
    } catch (e: any) {
      voiceWanted.current = false
      setVoiceOn(false)
      setVoiceNote(`Microphone: ${e.message}`)
      setListening(false)
    }
  }, [SR, ask, setListening, stopVoice])

  useEffect(() => () => {
    voiceWanted.current = false
    try { recRef.current?.abort?.() } catch { /* recognizer may already be closed */ }
    recRef.current = null
    scheduler.clear()
    const active = activeSourceRef.current
    activeSourceRef.current = null
    try { active?.stop() } catch { /* source may already have ended */ }
    const context = ctxRef.current
    ctxRef.current = null
    gainRef.current = null
    void context?.close().catch(() => {})
  }, [scheduler])

  const startWithVoice = useCallback(async (start: () => Promise<void> | void) => {
    startVoice() // must run inside the initiating click gesture
    await unlock()
    sessionStorage.setItem(GREETED, '1')
    await start()
    if (voiceWanted.current && recRef.current) {
      setBubble('Simulation started. OMNI is listening; tap the microphone again after each command.')
      setState('LISTENING')
    } else {
      setBubble(SR ? 'Simulation started. Tap the microphone when you are ready to speak.' : 'Simulation started. Speech recognition is unavailable; use typed commands.')
      setState('IDLE')
    }
  }, [startVoice, unlock, SR])

'''
    s = replace_region(s, voice_start, voice_end, new_voice, "one-command push-to-talk and turn completion")
    s = replace_once(s,
        "  const startVoice = useCallback(() => {",
        "  const lastVoiceRoute = useRef(location.pathname)\n"
        "  useEffect(() => {\n"
        "    if (lastVoiceRoute.current !== location.pathname) {\n"
        "      lastVoiceRoute.current = location.pathname\n"
        "      if (voiceWanted.current) stopVoice()\n"
        "    }\n"
        "  }, [location.pathname, stopVoice])\n\n"
        "  const startVoice = useCallback(() => {",
        "stop the microphone when the user navigates away manually")
    write(p, s)

def patch_voice_page_handoff(root: Path) -> None:
    rel = "frontend/src/pages/Voice.tsx"
    p, s = read(root, rel)
    s = replace_once(s,
        '  const toggleMic = () => { if (omni.voiceOn) { omni.stopVoice(); omni.setListening(false) } else { omni.startVoice(); omni.setListening(true) } }',
        '  const toggleMic = () => { if (omni.voiceOn) omni.stopVoice(); else omni.startVoice() }',
        "single source of truth for voice-listening state")
    s = replace_once(s,
        '<div className="text-[14px] text-slate-300 mt-1">Say: “Start Simulation”</div>',
        '<div className="text-[14px] text-slate-300 mt-1">Tap once, speak one command, then OMNI replies after the microphone closes.</div>',
        "explain one-command half-duplex push-to-talk")
    s = replace_once(s,
        "if (text.trim()) { omni.ask(text); setText('') }",
        "if (text.trim()) { void omni.ask(text); setText('') }",
        "typed commands use atomic audio handoff")
    s = replace_once(s,
        'onClick={() => omni.ask(e)',
        'onClick={() => { void omni.ask(e) }',
        "suggested commands use atomic audio handoff")
    write(p, s)


def patch_remove_visual_path_planner(root: Path) -> None:
    rel = "backend/app/environment/layout.py"
    p, s = read(root, rel)
    start = "def bfs_path(start, goal, blocked=frozenset()):\n"
    end = "def connected(blocked):\n"
    if start in s:
        s = replace_region(s, start, end, "", "remove unused shortest-path route generator")
    if "bfs_path" in s:
        fail("canonical layout still contains a route generator")
    write(p, s)

    # Confirmed movement trails are real executed positions; remove the separate
    # environment-computed route legend from both simulator pages.
    rel = "frontend/src/pages/Simulation3D.tsx"
    p, s = read(root, rel)
    s = replace_once(s,
        '            <span className="chip !py-1 !px-2.5 !text-[11.5px]"><span className="w-4 border-t-2 border-dashed border-cyan/60" /> BFS guide (env)</span>\n',
        "",
        "remove 3D BFS guide legend")
    s = replace_once(s,
        '<span className="w-4 h-[3px] rounded bg-cyan" /> confirmed path',
        '<span className="w-4 h-[3px] rounded bg-cyan" /> confirmed movement trail',
        "label only the executed 3D movement trail")
    write(p, s)

    rel = "frontend/src/pages/Simulation2D.tsx"
    p, s = read(root, rel)
    s = replace_once(s,
        '            <span className="col-span-2 flex items-center gap-1.5"><span className="w-4 h-[3px] bg-cyan rounded" /> confirmed path · <span className="w-4 border-t-2 border-dashed border-cyan/60" /> BFS guide</span>',
        '            <span className="col-span-2 flex items-center gap-1.5"><span className="w-4 h-[3px] bg-cyan rounded" /> confirmed robot movement trail</span>',
        "remove 2D BFS guide legend")
    write(p, s)


def patch_reporting_backend(root: Path) -> None:
    rel = "backend/app/services/reporting.py"
    p, s = read(root, rel)
    # Drop the BFS-derived leg comparison counters; retain real policy action/event metrics.
    s = replace_once(s,
        '''                battery_start=r["battery_pct"], battery_min=r["battery_pct"], battery_end=r["battery_pct"],
                reroutes=0, detours=0, legs=[], leg=None, longest_stall=0, stall=0, pos=(r["x"], r["y"]),
                last_path=r["path"], last_target=(r["target"] or {}).get("name"))
            self._open_leg(self.robots[r["id"]], r, 0)

    @staticmethod
    def _open_leg(rec, r, step):
        tgt = r.get("target")
        rec["leg"] = None if not tgt else {"target": tgt["name"], "start_step": step,
                                           "optimal": max(0, len(r["path"]) - 1), "kind": "delivery" if r["carrying"] else "pickup"}''',
        '''                battery_start=r["battery_pct"], battery_min=r["battery_pct"], battery_end=r["battery_pct"],
                longest_stall=0, stall=0, pos=(r["x"], r["y"]))''',
        "remove baseline-derived leg tracking")
    s = replace_once(s,
        '''            tgt = (r["target"] or {}).get("name")
            if tgt != rec["last_target"]:
                # leg finished (or abandoned when the robot stopped being active)
                if rec["leg"] is not None:
                    leg = rec["leg"]; leg["actual"] = step - leg["start_step"]; leg["completed"] = r["status"] in ("active", "finished")
                    rec["legs"].append(leg)
                self._open_leg(rec, r, step)
            elif tgt and rec["last_path"] and r["path"]:
                lp = [tuple(c) for c in rec["last_path"]]
                if pos != rec["pos"] and len(lp) > 1 and pos != lp[1]:
                    rec["detours"] += 1           # policy stepped off the shortest route
                else:
                    expected = len(lp) - 2 if pos != rec["pos"] else len(lp) - 1
                    if len(r["path"]) - 1 > expected:
                        rec["reroutes"] += 1      # environment change made the shortest route longer
            rec["last_target"], rec["last_path"], rec["pos"] = tgt, r["path"], pos''',
        '''            rec["pos"] = pos''',
        "remove policy-vs-shortest-path comparisons")
    s = replace_once(s,
        '''            if rec["leg"] is not None:                      # leg still open when the episode ended
                leg = rec["leg"]; leg["actual"] = snapshot["step"] - leg["start_step"]; leg["completed"] = False
                rec["legs"].append(leg); rec["leg"] = None
            done_legs = [l for l in rec["legs"] if l["completed"] and l["actual"] > 0]
            opt, act = sum(l["optimal"] for l in done_legs), sum(l["actual"] for l in done_legs)
            pk = [p for p in r.queue]''',
        '''            pk = [p for p in r.queue]''',
        "remove baseline comparison aggregation")
    s = replace_once(s,
        '''                battery_min=rec["battery_min"], battery_used=rec["battery_start"] - rec["battery_end"],
                reroutes=rec["reroutes"], detours=rec["detours"], longest_stall=rec["longest_stall"],
                legs=[{k: l[k] for k in ("target", "kind", "optimal", "actual", "completed")} for l in rec["legs"]],
                path_efficiency=round(opt / act, 3) if act else None,''',
        '''                battery_min=rec["battery_min"], battery_used=rec["battery_start"] - rec["battery_end"],
                longest_stall=rec["longest_stall"],''',
        "remove baseline-derived report fields")
    s = replace_once(s,
        '''    # ---------------------------------------------------------------- navigation
    effs = [r["path_efficiency"] for r in robots if r["path_efficiency"] is not None]
    if effs:
        avg_eff = sum(effs) / len(effs)
        obs("observation", f"Completed route legs used {100 * avg_eff:.0f}% path efficiency on average "
                           f"(shortest BFS distance at leg start ÷ steps actually taken; time spent charging on the way counts as extra steps).", "good" if avg_eff >= 0.8 else "warning", "navigation")
        if avg_eff < 0.7:
            rec("Add a distance-to-target term to reward shaping or train longer on this difficulty.",
                f"Average path efficiency was {100 * avg_eff:.0f}%, so robots took noticeably longer than the shortest route.", "navigation")
    stalls = [r for r in robots if r["longest_stall"] >= 8]''',
        '''    # ---------------------------------------------------------------- policy activity (measured from actual simulation actions)
    stalls = [r for r in robots if r["longest_stall"] >= 8]''',
        "remove shortest-path efficiency interpretation")
    s = replace_once(s,
        '''    reroutes = sum(r["reroutes"] for r in robots)
    detours = sum(r["detours"] for r in robots)
    if reroutes:
        obs("observation", f"A change in the warehouse (blocked aisle) lengthened a robot's shortest route {reroutes} time{'s' if reroutes > 1 else ''}.", "info", "obstacles")
    if detours:
        obs("observation", f"The policy stepped off the shortest route {detours} time{'s' if detours > 1 else ''} "
                           f"(sometimes deliberate, e.g. to avoid a forklift; the environment does not record why).", "info", "navigation")

''',
        '',
        "remove detour/reroute observations")
    s = replace_once(s,
        '''    used = sum(r["battery_used"] for r in robots)
    dels = sum(r["deliveries"] for r in robots)''',
        '''    used = sum(r["energy_consumed"] for r in robots)  # gross energy consumed
    charged = sum(r["energy_charged"] for r in robots)
    net_change = sum(r["battery_net_change_pct"] for r in robots)  # percentage points
    dels = sum(r["deliveries"] for r in robots)''',
        "aggregate gross energy and net battery metrics")
    s = replace_once(s,
        '''                 "path_efficiency": (sum(effs) / len(effs)) if effs else None, "collisions": coll,
                 "battery_used": used, "battery_per_delivery": (used / dels) if dels else None,
                 "reroutes": reroutes, "detours": detours, "overdue": ep["packages_overdue"]},''',
        '''                 "collisions": coll, "energy_consumed": used, "energy_charged": charged,
                 "battery_net_change_pct": net_change,
                 "energy_per_delivery": (used / dels) if dels else None, "overdue": ep["packages_overdue"]},''',
        "remove BFS/planner fields from report API")
    write(p, s)


def patch_reporting_frontend(root: Path) -> None:
    rel = "frontend/src/api/client.ts"
    p, s = read(root, rel)
    s = replace_once(s,
        '  reroutes: number; detours: number; longest_stall: number; path_efficiency: number | null\n  legs: { target: string; kind: string; optimal: number; actual: number; completed: boolean }[]',
        '  longest_stall: number',
        "remove navigation benchmark API fields")
    s = replace_once(s,
        '    path_efficiency: number | null; collisions: number; battery_used: number; battery_per_delivery: number | null; reroutes: number; detours: number; overdue: number }',
        '    collisions: number; energy_consumed: number; energy_charged: number; battery_net_change_pct: number; energy_per_delivery: number | null; overdue: number }',
        "remove navigation benchmark KPI type and expose energy accounting")
    write(p, s)

    rel = "frontend/src/pages/Report.tsx"
    p, s = read(root, rel)
    s = replace_once(s,
        'Navigation, Play, RefreshCw, Route, ShieldAlert',
        'Navigation, Play, RefreshCw, ShieldAlert',
        "remove unused navigation-route icon after baseline UI removal")
    s = replace_once(s,
        'CartesianGrid, Cell, ComposedChart',
        'CartesianGrid, ComposedChart',
        "remove baseline-chart-only Cell import")
    s = replace_once(s,
        "{[['Delivered', `${r.deliveries}/${r.packages}`], ['Reward', sign(r.reward)], ['Path eff.', pct(r.path_efficiency)], ['Collisions', String(r.collisions)]].map(([l, v]) => (",
        "{[['Delivered', `${r.deliveries}/${r.packages}`], ['Reward', sign(r.reward)], ['Active steps', String(r.active_steps)], ['Collisions', String(r.collisions)]].map(([l, v]) => (",
        "replace robot path-efficiency KPI")
    s = replace_once(s,
        '''        <span>Detours <b className="text-white">{r.detours}</b></span><span>Re-routes <b className="text-white">{r.reroutes}</b></span>
        <span>Overdue <b className="text-white">{r.overdue}</b></span><span>Invalid <b className="text-white">{r.invalid_actions}</b></span>''',
        '''        <span>Overdue <b className="text-white">{r.overdue}</b></span><span>Invalid <b className="text-white">{r.invalid_actions}</b></span>
        <span>Collisions <b className="text-white">{r.collisions}</b></span><span>Packages <b className="text-white">{r.packages}</b></span>''',
        "remove robot detour and reroute metrics")
    s = replace_once(s,
        '''<Kpi label="Battery / delivery" icon={<BatteryCharging size={14} />} color="#c45cff" value={k.battery_per_delivery == null ? '—' : `${k.battery_per_delivery.toFixed(0)}%`} sub={`${k.battery_used}% used in total`} />''',
        '''<Kpi label="Energy / delivery" icon={<BatteryCharging size={14} />} color="#c45cff" value={k.energy_per_delivery == null ? '—' : `${k.energy_per_delivery.toFixed(1)} units`} sub={`${k.energy_consumed.toFixed(1)} units consumed`} />''',
        "present measured energy consumption in energy units")
    s = replace_once(s,
        '  const legs = ep.robots.flatMap(r => r.legs.map((l, i) => ({ name: `R${r.id.slice(-1)} ${l.target}`, key: `${r.id}-${i}`, optimal: l.optimal, actual: l.actual, completed: l.completed, robot: r.id })))\n',
        '',
        "remove per-leg baseline chart data")
    s = replace_once(s,
        '''            <Kpi label="Path efficiency" icon={<Route size={14} />} color="#3478ff" value={pct(k.path_efficiency)} sub="BFS shortest ÷ actual" />''',
        '''            <Kpi label="Robots finished" icon={<Bot size={14} />} color="#3478ff" value={`${k.robots_finished}/${k.robots}`} sub="completed their package queues" />''',
        "replace path efficiency executive KPI")
    s = replace_region(s,
        '      {/* 2 · robots + navigation */}',
        '      {/* 3 · tasks + obstacles */}',
        '''      {/* 2 · robots + measured policy activity */}
      <Item className="grid gap-4" style={{ gridTemplateColumns: 'minmax(0,1.25fr) minmax(0,1fr)' }}>
        <Panel title="Robot Performance" icon={<Bot size={18} />} right={<Listen text={by('failures').map(x => x.text).join(' ')} />}>
          <div className="grid grid-cols-2 gap-3">{ep.robots.map(r => <RobotCard key={r.id} r={r} />)}</div>
          {by('failures').length > 0 && <div className="mt-3"><Insights items={by('failures')} /></div>}
        </Panel>
        <Panel title="Policy Activity" icon={<Navigation size={18} />} right={<Listen text={by('navigation').map(x => x.text).join(' ')} />}>
          <div className="text-[11.5px] text-slate-400 mb-1">Observed actions chosen by the selected reinforcement-learning policy</div>
          <ResponsiveContainer width="100%" height={230}>
            <BarChart data={ep.robots.map(r => ({ name: `Robot ${r.id.slice(-1)}`, moves: r.moves, waits: r.waits, charging: r.charge_steps }))}
              margin={{ top: 6, right: 6, left: -18, bottom: 0 }} barGap={3}>
              <CartesianGrid stroke="#2a4a90" strokeOpacity={0.35} vertical={false} />
              <XAxis dataKey="name" {...axis} />
              <YAxis {...axis} allowDecimals={false} />
              <Tooltip contentStyle={tip} cursor={{ fill: 'rgba(52,120,255,.1)' }} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="moves" name="Moves" fill="#18e7ff" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="waits" name="Waits" fill="#7b8bb5" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="charging" name="Charging" fill="#28e8a1" radius={[4, 4, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
          <div className="grid grid-cols-2 gap-2 mt-2">
            {ep.robots.map(r => <div key={r.id} className="rounded-lg bg-white/[.03] border border-blue/20 p-2 text-[11.5px]">
              <div className="font-display font-bold text-slate-200">Robot {r.id.slice(-1)}</div>
              <div className="text-slate-400 mt-1">Longest stationary streak: <b className="text-white">{r.longest_stall}</b> steps</div>
              <div className="text-slate-400">Invalid actions: <b className="text-white">{r.invalid_actions}</b></div>
            </div>)}
          </div>
          <Insights items={by('navigation')} />
        </Panel>
      </Item>

''',
        "replace BFS baseline navigation comparison UI")
    # No report component should expose these benchmark fields after the transformation.
    forbidden = ("path_efficiency", "shortest BFS", "Shortest (BFS)", "r.detours", "r.reroutes", "const legs =")
    leftovers = [x for x in forbidden if x in s]
    if leftovers:
        fail(f"Report.tsx still contains removed baseline fields: {leftovers}")
    write(p, s)


def patch_bonus_tile_status(root: Path) -> None:
    rel = "frontend/src/components/hud.tsx"
    p, s = read(root, rel)
    s = replace_once(s,
        """{ k: 'online_learning', t: 'Online RL', icon: <Box size={30} />, c: '#18e7ff', state: config?.online_learning ? 'ON' : 'OFF', stateColor: config?.online_learning ? '#18e7ff' : '#7b8bb5',
      onClick: () => configure({ online_learning: !config?.online_learning }), title: 'Click to toggle: fork the Q-table and keep learning live' },""",
        """{ k: 'online_learning', t: 'Online RL', icon: <Box size={30} />, c: '#18e7ff', state: config?.online_learning ? 'PARTIAL · ON' : 'PARTIAL · OFF', stateColor: config?.online_learning ? '#18e7ff' : '#7b8bb5',
      onClick: () => configure({ online_learning: !config?.online_learning }), title: 'Live selected-algorithm updates are available; saved parent-child checkpoint lineage and a paired fixed-vs-online experiment are not complete.' },""",
        "show online-learning bonus as partial until paired experiment evidence exists")
    s = replace_once(s,
        """{ k: 'adaptive_environment', t: 'Adaptive Env', icon: <Layers size={30} />, c: '#ffb648', state: config?.adaptive_difficulty ? 'ON' : 'OFF', stateColor: config?.adaptive_difficulty ? '#28e8a1' : '#7b8bb5',
      onClick: () => configure({ adaptive_difficulty: !config?.adaptive_difficulty }), title: 'Click to toggle: difficulty follows the last 5 episodes' },""",
        """{ k: 'adaptive_environment', t: 'Adaptive Env', icon: <Layers size={30} />, c: '#ffb648', state: config?.adaptive_difficulty ? 'PARTIAL · ON' : 'PARTIAL · OFF', stateColor: config?.adaptive_difficulty ? '#28e8a1' : '#7b8bb5',
      onClick: () => configure({ adaptive_difficulty: !config?.adaptive_difficulty }), title: 'Live episode-boundary adaptation is available; controlled paired experiments and validated hysteresis evidence are not complete.' },""",
        "show adaptive-environment bonus as partial until controlled experiment evidence exists")
    write(p, s)


def patch_commentary_and_docs(root: Path) -> None:
    # No route from an auxiliary path planner is sent to the UI or narrated.
    rel = "frontend/src/voice/commentary.ts"
    p, s = read(root, rel)
    s = replace_once(s, "import type { RobotView, SimConfig, SimEvent, Snapshot } from '../api/client'",
                     "import type { SimConfig, SimEvent, Snapshot } from '../api/client'",
                     "remove route-only RobotView type import")
    s = s.replace("; pathLen: number", "")
    s = s.replace("low      – routine movement / cleared events (never spoken)", "low      – routine progress / cleared events (All mode only)")
    s = replace_region(s, "        case 'aisle_blocked': {", "        case 'charger_outage': {",
        '''        case 'aisle_blocked': {
          const cell = e.message.match(/\\((\\d+), (\\d+)\\)/)
          const place = cell ? `near cell ${cell[1]}, ${cell[2]}` : 'in the warehouse'
          out.push({ priority: 'high', key: 'aisle_blocked', mood: 'WARNING', cooldownMs: 12_000,
            text: `An aisle is blocked ${place}. OMNI is monitoring the live warehouse state.` })
          break
        }
''', "remove planned-route inference from OMNI event narration")
    s = s.replace("${name(r.id)} is starting its next task: pick-up at ${tgt}, ${Math.max(0, r.path.length - 1)} steps away.",
                  "${name(r.id)} is starting its next task: pick-up at ${tgt}.")
    s = s.replace("${name(r.id)} has not moved for 10 steps. Its policy keeps choosing ${r.last_action === 'WAIT' ? 'to wait' : r.last_action.toLowerCase()}${r.target ? ` while ${r.path.length - 1} steps from ${r.target.name}` : ''}.",
                  "${name(r.id)} has not moved for 10 steps. Its most recent action is ${r.last_action.toLowerCase()}.")
    s = s.replace(", pathLen: r.path.length", "")
    s = replace_region(s, "  private wasOnPath(", "\n}\n", "", "remove route memory used only by planner overlays")
    write(p, s)

    rel = "frontend/src/stores/omni.tsx"
    p, s = read(root, rel)
    s = s.replace("; commentator.rememberPaths(snapshot)", "")
    s = s.replace("commentator.rememberPaths(snapshot); ", "")
    s = s.replace("    commentator.rememberPaths(snapshot)\n", "")
    write(p, s)

    rel = "frontend/src/scenes/warehouse/Warehouse3D.tsx"
    p, s = read(root, rel)
    s = replace_region(s, "/** Glowing confirmed movement history", "function TargetPin(",
        """/** Glowing confirmed movement history (only cells the backend actually reported). */
function Trail({ pts, color }: { pts: number[][]; color: string }) {
  if (pts.length < 2) return null
  return <Line points={pts.map(([x, y]) => cell(x, y, 0.03))} color={glow(color, 2.2)} lineWidth={4} transparent opacity={0.9} toneMapped={false} />
}

""", "remove BFS guide component while preserving confirmed robot trails")
    s = s.replace("              {r.status === 'active' && <Guide pts={r.path} color={col} />}\n", "")
    write(p, s)

    rel = "frontend/src/components/hud.tsx"
    p, s = read(root, rel)
    s = s.replace("{/* confirmed movement history + environment BFS guide (dashed) */}", "{/* confirmed movement history from backend snapshots */}")
    s = s.replace("            {full && r.status === 'active' && r.path.length > 1 && <polyline points={r.path.map(([x, y]) => `${x * c + c / 2},${y * c + c / 2}`).join(' ')} fill=\"none\" stroke={col} strokeOpacity={0.35} strokeWidth={2} strokeDasharray=\"5 5\" />}\n", "")
    write(p, s)

    rel = "frontend/src/api/client.ts"
    p, s = read(root, rel)
    s = replace_once(s, "; task: string | null; path: number[][]", "; task: string | null", "remove planner path from public RobotView API")
    write(p, s)

    rel = "backend/app/environment/env.py"
    p, s = read(root, rel)
    s = replace_once(s, "TARGET_ID, STATIC_DIST, bfs_dist, bfs_path, connected)", "TARGET_ID, STATIC_DIST, connected)", "remove route-planner import from UI snapshot producer")
    s = replace_once(s, "            path = bfs_path(r.pos, tgt, blocked) if tgt else []\n", "", "remove path planning from UI snapshots")
    s = replace_once(s, "                \"path\": [list(c) for c in path],\n", "", "remove path plan from WebSocket and REST snapshots")
    s = s.replace("Implements the reference 12x12 layout", "Implements the canonical 16x16 layout")
    s = s.replace("and the se-1.1 state encoder.", "and the se-1.2 state encoder.")
    write(p, s)

    rel = "OMNISTOCK.md"
    p, s = read(root, rel)
    s = s.replace("12×12 layout `default_12x12_v1`", "16×16 layout `default_16x16_v1`")
    s = s.replace("se-1.1 state encoder (7,558,272 states", "se-1.2 state encoder (13,436,928 states")
    s = s.replace("shared policy (independent learners, parameter sharing)", "shared policy with parameter sharing (not independent per-robot policies)")
    s = s.replace("Online RL — **implemented**: toggle in Simulation Controls; forks the Q-table and keeps updating live.",
                  "Online RL — **partial**: selected Q-Learning / SARSA / Expected SARSA update semantics are preserved live; a saved parent-child lineage and paired fixed-vs-online experiment are still required.")
    s = s.replace("Adaptive environment — **implemented**: difficulty moves up/down from the last 5 episodes.",
                  "Adaptive environment — **partial**: live episode-boundary difficulty adjustment uses recent team success; a controlled paired experiment and validated reward/success hysteresis are still required.")
    # Earlier metrics were measured on the pre-migration 12x12 environment. They must
    # never be shown as 16x16 performance evidence after the encoder/layout change.
    results_start = "## Results (30k episodes, easy, 2 robots, greedy eval on 200 fixed seeds)"
    results_end = "## Bonus / extension status (honest)"
    s = replace_region(s, results_start, results_end,
        "## Results (16x16 / se-1.2)\n\nNo validated 16x16 evaluation results are available yet. The previous 12x12 results are archived by the installer and must not be reused as evidence for this environment. Retrain and evaluate the canonical 16x16 layout before reporting performance.\n\n",
        "remove pre-migration results from active project documentation")
    write(p, s)

    rel = "docs/VOICE_AND_REPORTING.md"
    p, s = read(root, rel)
    if not s.startswith("> Historical verification note:"):
        s = "> Historical verification note: the checks documented below were run before the 16x16 / se-1.2 migration. Re-run them after installing the repair pack; they are not evidence for the migrated build.\n\n" + s
    s = s.replace("a blocked aisle on a robot's route", "a blocked aisle")
    s = s.replace("a blocked aisle on a robot's path", "a blocked aisle")
    s = s.replace("| low | event cleared | never spoken | – |", "| low | event cleared / routine progress | All mode only | 6 s |")
    s = s.replace("- **History is never narrated.** On page load the existing event history is the baseline, and bursts of more than 8 events are treated as catch-up and skipped.",
                  "- **History is never narrated.** Existing event history at page load is ignored; bursts of more than 8 events are treated as catch-up and skipped.")
    s = s.replace("- **Default verbosity is \"Key\"** (critical + high).", "- **Default verbosity is \"Key\"** (critical + high). All also admits low-priority progress; Off suppresses automatic narration while direct command responses remain available.")
    # Remove historical navigation-comparator prose even if spacing/formatting differs.
    s = re.sub(r"(?im)^.*(?:path_efficiency|detours|reroutes|BFS guide|shortest BFS).*$(?:\n|$)", "", s)
    s = re.sub(r"(?im)^[ \t]*-\s*route legs,.*$(?:\n|$)", "", s)
    s = s.replace("4. Navigation & path efficiency", "4. Policy activity")
    if "gross battery energy consumed" not in s:
        s = s.replace("- battery start, minimum, end and used;", "- battery start, minimum and end;\n  - gross battery energy consumed and energy charged, separately from net battery change;")
    s = s.replace("The inner 12×12 grid is brighter.", "The 16×16 grid is brighter.")
    write(p, s)

    rel = "design/OMNISTOCK_VISUAL_REFERENCES/FRONTEND_VISUAL_EXECUTION_PROMPT.md"
    p, s = read(root, rel)
    s = s.replace("Show actual backend-provided routes if available; otherwise show only confirmed movement history. Never draw a speculative route and label it as the RL policy's route.",
                  "Show only confirmed movement history. Do not render auxiliary planned routes or compare the reinforcement-learning policy with a navigation planner.")
    write(p, s)

    rel = "docs/FRONTEND_TRANSFORMATION_REPORT.md"
    p, s = read(root, rel)
    if not s.startswith("> Historical visual audit:"):
        s = "> Historical visual audit: this report describes the pre-16x16 frontend snapshot. Capture fresh screenshots after migration before treating its build or visual claims as current.\n\n" + s
    s = re.sub(r"(?i)BFS guide(?: overlay)?", "auxiliary route overlay", s)
    s = s.replace("confirmed trails, auxiliary route overlay, camera rig", "confirmed trails, camera rig")
    s = s.replace("Real env is 12×12 with 42 rack cells", "Real env is 16×16 with the canonical rack manifest")
    write(p, s)

def patch_voice_scheduler(root: Path) -> None:
    # Stage one installs the canonical scheduler. Stage two only validates it; it must not
    # reapply stale string replacements that would corrupt the priority rank table.
    source = Path(__file__).resolve().parent / "scheduler.ts"
    target = root / "frontend/src/voice/scheduler.ts"
    s = source.read_text(encoding="utf-8")
    required = (
        "const RANK: Record<Priority, number> = { user: 4, critical: 3, high: 2, normal: 1, low: 0 }",
        "const TTL: Record<Priority, number> = { user: 20_000, critical: 15_000, high: 9_000, normal: 5_000, low: 6_000 }",
        "  suspend() {",
        "  resume() {",
        "  setVerbosity(v: Verbosity) {",
        "allowWhenOff !== false",
    )
    missing = [token for token in required if token not in s]
    if missing:
        fail("canonical scheduler is incomplete: " + ", ".join(missing))
    target.write_text(s, encoding="utf-8", newline="\n")


def verify_planner_baseline_removed(root: Path) -> None:
    # Search the whole active source/documentation surface so a planner baseline
    # cannot survive in an alternate page, chart, report or README unnoticed.
    scan_roots = [root / "backend/app", root / "frontend/src", root / "docs", root / "design"]
    candidates = set()
    for directory in scan_roots:
        if directory.exists():
            candidates.update(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in
                              {".py", ".ts", ".tsx", ".js", ".jsx", ".md", ".json", ".html", ".css"})
    candidates.update(p for p in root.glob("*.md") if p.is_file())
    forbidden = ("path_efficiency", "detours", "reroutes", "BFS guide", "shortest BFS", "BFS baseline", "RL-vs-BFS",
                 "A* baseline", "RL-vs-A*", "Dijkstra baseline", "RL-vs-Dijkstra", "Rule-Based Baseline", "RL-vs-Rule-Based")
    found = []
    for path in sorted(candidates):
        content = path.read_text(encoding="utf-8", errors="replace")
        for token in forbidden:
            if token.lower() in content.lower():
                found.append(f"{path.relative_to(root)}: {token}")
    if found:
        fail("planner-baseline remnants remain in active source/docs: " + "; ".join(found))
    env = (root / "backend/app/environment/env.py").read_text(encoding="utf-8")
    api = (root / "frontend/src/api/client.ts").read_text(encoding="utf-8")
    if '"path": [list(c) for c in path]' in env or '; path: number[][]' in api:
        fail("planner route is still exposed in the live snapshot contract")
    if "bfs_path" in (root / "backend/app/environment/layout.py").read_text(encoding="utf-8"):
        fail("unused route-generation helper remains in the active layout")
    for rel in ("frontend/src/voice/commentary.ts", "frontend/src/scenes/warehouse/Warehouse3D.tsx", "frontend/src/components/hud.tsx"):
        content = (root / rel).read_text(encoding="utf-8")
        if "r.path" in content or "Guide pts" in content or "pathCells" in content:
            fail(f"auxiliary route-planner data remains in active frontend code: {rel}")
    for rel in ("frontend/src/pages/Simulation2D.tsx", "frontend/src/pages/Simulation3D.tsx", "frontend/src/scenes/warehouse/Warehouse3D.tsx"):
        content = (root / rel).read_text(encoding="utf-8")
        if any(label in content for label in ("12 × 12", "12×12", "12x12")):
            fail(f"legacy 12x12 label/geometry remains in the active map UI: {rel}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    args = ap.parse_args()
    root = Path(args.project_root).resolve()
    if not (root / "backend/app/main.py").is_file():
        fail(f"{root} does not look like the target repository")

    patch_checkpoint_integrity(root)
    patch_inactive_occupancy_mask(root)
    patch_remove_visual_path_planner(root)
    patch_training_reliability(root)
    patch_environment_accounting(root)
    patch_simulation_lock(root)
    patch_online_rl(root)
    patch_async_assistant_configuration(root)
    patch_api_encoder_and_config_validation(root)
    patch_voice_runtime(root)
    patch_voice_page_handoff(root)
    patch_reporting_backend(root)
    patch_battery_reporting(root)
    patch_reporting_frontend(root)
    patch_bonus_tile_status(root)
    patch_commentary_and_docs(root)
    patch_voice_scheduler(root)
    verify_planner_baseline_removed(root)
    print("Applied second-stage repairs: algorithm-correct online RL updates and removal of BFS/planner comparison metrics.")
    print("No planner route is exposed in the live UI/API; low-level connectivity/distance helpers remain internal to environment setup and reward/deadline logic only.")
    print("RobotModel, robot drive mechanics, cargo attachment and pickup/delivery animation files were not modified.")

if __name__ == "__main__":
    main()
