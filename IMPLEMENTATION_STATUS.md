# OMNISTOCK engineering repair — implementation and verification boundary

This package is a branch-targeted source patch for `makadyy/reinforcement-learning-project`, branch `omnistock`. It is not an assertion that every requested bonus has already been completed or that the user's local browser build has been executed.

## Implemented by the installer

- One canonical `default_16x16_v1` warehouse; 12×12 is removed from the active layout. Encoder `se-1.2` has 13,436,928 theoretical states, with the count derived from encoder radices.
- Old 12×12 checkpoint and result files are archived before migration. The obsolete 9×7 prototype at repository root (legacy `train.py`, `warehouse_env.py`, `server.py`, `agents.py`, `web/`, `models/`, and `results/`) is also moved to the timestamped backup so the active repository has a single warehouse implementation; rollback restores it when the target names remain free. The NPZ and metadata are staged and individually replaced atomically; the loader checks their SHA-256 pair and rejects a mismatched/interrupted update rather than loading a partial policy. Loads validate schema, algorithm, encoder, row count, state-ID range and finite Q-values.
- The 2D and 3D operating map dimensions/camera are rescaled to 16×16. The installed images remain references; visual similarity still requires browser screenshot review.
- OMNI uses half-duplex one-command push-to-talk. The mic closes if the user manually navigates away; automatic greetings obey Off, while direct user-requested replies remain allowed. It suspends speech before opening the microphone, waits for recognizer `onend` before sending a command, stops recognition for typed commands, and does not narrate while the microphone owns the turn. The Web Audio source is serialized and disconnected when complete. TTS requests can be aborted.
- All / Key / Critical / Off are applied immediately to the active and queued commentary; critical safety alerts interrupt even high-priority narration, including aborting an automatic greeting when switched to Off. All includes low-priority progress; Off suppresses unsolicited narration but allows direct command replies while audio is enabled. Persisted preferences are validated and clamped before use.
- Online RL forks the selected Q-Learning, SARSA or Expected SARSA instance instead of always creating Q-Learning. SARSA receives and executes the same next action used for its bootstrap update; the parent checkpoint is not mutated.
- Configuration input validation rejects unsupported agents, difficulty values, fleet sizes, non-finite speeds and invalid speed ranges before mutating state.
- Simulation start/pause/resume/reset/single-step and background ticks are serialized by one async lock. One background worker remains alive while paused; reset cancels and joins it. Runtime exceptions pause the simulation and emit an event. Policy/difficulty/fleet changes during a running episode return HTTP 409; invalid Online+Ensemble settings are rejected atomically; a paused reconfiguration starts exactly one fresh episode on resume.
- Inactive robots remain physical obstacles. Collision checks cover an active robot attempting to move into a finished/crashed/depleted robot's occupied cell. Random blockage events are rejected when their candidate tile is occupied by a robot or forklift.
- Battery reports distinguish gross energy consumed/charged (energy units) from net battery percentage change. The old net-delta value is no longer mislabeled as total consumption.
- The shortest-path-derived `path_efficiency`, `detours` and `reroutes` metrics, report recommendations/chart, corresponding API fields, planner route overlay, snapshot `path` field and shortest-path commentary are removed. The unused route-generation helper is removed. The report now shows actual policy activity (moves, waits and charging). The remaining internal grid-distance utility is used only for static connectivity, deadline construction and potential-based reward shaping; it is not a navigation agent, comparator or benchmark.
- A backup/rollback installer snapshots every changed source file and restores archived checkpoints/results on failure. It does not touch `frontend/src/three/RobotModel.tsx` or the robot drive, cargo, pickup or delivery mechanics.

## Still not complete — do not mark as implemented

- **Bonus 1:** MFCC extraction + GMM-HMM recognition and the full model training/evaluation pipeline are not implemented in this patch. The current microphone input still uses browser SpeechRecognition. A real labeled WAV dataset and trained model are required before claiming the bonus.
- **Bonus 2:** separate per-robot learners, cooperative task allocation and a measured multi-agent experiment are not integrated. The current shared/parameter-sharing architecture is not equivalent to fully independent cooperative agents.
- **Bonus 3:** algorithm-preserving live updates are fixed, but parent/child checkpoint lineage and a paired fixed-policy-vs-online RL experiment with saved raw metrics are still required.
- **Bonus 4:** the live adaptive difficulty switch exists, but a controlled paired experiment, validated rolling window/hysteresis and reproducible artifacts are still required before claiming the bonus is proven.
- **Bonus 5:** learned high-level options/SMDP hierarchy and a flat-vs-hierarchical RL experiment are not implemented. Do not relabel BFS or a hard-coded target rule as hierarchical RL.
- Multi-seed training/evaluation and curriculum retraining for the 16×16 environment are not performed by the installer; all old 12×12 evaluation results are archived.
- The 16×16 scene dimensions, 2D grid and camera framing are updated. The full set of reference screens has not been reconstructed to pixel-level fidelity. The reference pack is included; actual UI refinement needs browser screenshots at 1600×900 and comparison against each reference.

## Planner-baseline exclusion

No external navigation-planner baseline or comparison may exist in active code, training, results, plots, reports, API types, UI or documentation. Do not create a replacement planner benchmark. Retain only low-level grid-distance helpers that are required by environment construction, task deadlines and reward shaping.

## Checks in the package-building environment

- `layout_16x16.py`: 16 rows/columns, station glyphs match coordinates, robot starts and forklift patrol cells are free, all free cells are connected, and all stations are reachable — pass.
- Derived 16×16 state count — pass (`13,436,928`).
- `python -m py_compile PATCHES/*.py TESTS/*.py` — pass.
- `pytest -q TESTS/test_patch_order.py` — 10 passed.
- 16×16 layout invariants — pass (72 shelves, 184 free cells, 136 blockable cells, 8 stations, 3 patrols; derived state-space size 13,436,928).
- Strict TypeScript compilation of the packaged OMNI scheduler plus its Node runtime regression test — pass (All/Key/Critical/Off, auto-greeting suppression, live changes, serial audio, urgent interruption and microphone suspension).
- The existing repository checkout, Windows PowerShell installer, complete backend pytest suite, `npm run build`, actual microphone/speaker echo behavior and the 3D/UI visual comparison were not available to run here. These must be run in the user's checkout before treating the work as a final submission.
- No fresh 16×16 training checkpoints or performance numbers are supplied. Retrain after installation; do not reuse the archived results as 16×16 evidence.
