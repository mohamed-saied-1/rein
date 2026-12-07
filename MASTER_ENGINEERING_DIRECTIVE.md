# OMNISTOCK — Master Engineering Overhaul Directive

**Target repository:** `makadyy/reinforcement-learning-project`, branch `omnistock`  
**Target layout:** one canonical 16×16 warehouse only  
**Priority:** correctness → RL validity → voice turn-taking → bonus completion → pixel-accurate frontend  
**Robot constraint:** preserve the existing robot models, delivery mechanism, pickup/delivery animations, motion/interpolation and action semantics. Do not redesign or replace the robots.

---

## 0. Mandatory working rules

You are modifying an existing working codebase, not creating a mock-up. Read the full repository before changing it. Inspect every relevant file, imports, tests, runtime dependencies, checkpoint formats, UI routes and API contracts. Do not assume the previous report is a complete inventory.

1. Work on a new Git branch. Record the starting commit and `git status` before editing. Do not discard pre-existing user changes.
2. Create a timestamped backup before the first write. Preserve the old checkpoint and result files separately; do not silently reuse them after the state-encoder change.
3. Use small, reviewable changes. Keep the current architecture and working functionality unless a concrete defect requires a change.
4. Do not claim a bonus is implemented because a tile, route, schema, class or placeholder exists. A bonus is complete only when it is connected to the live system, has tests, produces a real experiment artifact, and is honestly reported as complete.
5. Do not fabricate training results, recognition accuracy, test output, latency, screenshots or model weights. Every result must be produced by an executed command and saved with its config and seed.
6. Do not use a generated screenshot as a CSS background or as an image standing in for a functioning screen. Rebuild the screen using real components and data.
7. Do not change `frontend/src/three/RobotModel.tsx`, the robot mesh/rig, wheel-spin implementation, carrying pose, delivery animation, pickup/delivery action flow or the existing robot control mechanism unless a bug is proven and the smallest possible fix is required. Document and justify any unavoidable edit before making it.
8. Keep Python and TypeScript types explicit. Add validation for external data and clear error messages. Avoid broad `except: pass`, silent fallbacks and hidden state.

## 1. Canonical 16×16 warehouse migration — no second layout mode

The project must use a single canonical `default_16x16_v1` environment. Remove the former 12×12 assumption from runtime code, documentation, metrics, tests and UI. Do not add a 12×12 / 16×16 selector and do not retain 12×12 as a fallback.

### Required changes

- Use the new 16×16 layout in `backend/app/environment/layout.py`.
- Verify every row is exactly 16 cells, every station coordinate matches its grid glyph, every robot start is free, every forklift patrol is on free cells, and every station is reachable.
- Update all layout identifiers and metadata to `default_16x16_v1`.
- Update `STATE_RADICES`, theoretical state-space size and encoder identity to `se-1.2`. With the current feature list the theoretical state-space size is **13,436,928**. Compute this from the radices at runtime; do not hardcode derived values in multiple places.
- Recalculate the free-cell encoding upper bound using `len(FREE) * math.prod(STATE_RADICES[2:])` and label it as an upper bound, not the exact reachable-state count. Do not preserve the old 12×12 `132_120` value.
- Update 2D SVG grid dimensions, labels, map bounds and marker placement.
- Update 3D coordinate centering, floor geometry, reflective area, grid lines, edge markings, camera framing, fog, shadow bounds and warehouse set dressing. The full grid must be visible without clipping at the default camera.
- Update any fixed `12`, `13`, `-6`, `5.5`, `600` or old layout identifiers that represent grid geometry. Do not blindly replace unrelated values such as neural-network dimensions, action counts or chart sizes.
- Add tests that detect a stale 12×12 assumption.
- Archive every old 12×12 checkpoint and old evaluation result. Never load an old 12×12 checkpoint into the `se-1.2` environment. Require full retraining for the new state encoding.

### Layout and warehouse design

Use the new 16×16 coordinates from `PATCHES/layout_16x16.py` as the canonical starting layout. You may improve shelf placement or patrol routes only if the 16×16 layout invariants stay true and a test proves connectivity. Keep two existing robots, three pickup stations, three delivery stations and two chargers. Preserve the robots' current 3D models and physical delivery mechanism.

### Training implications

A larger grid increases the state space and changes every position encoding. Do not reuse previous 12×12 Q-tables. Retrain Q-Learning, SARSA and Expected SARSA from scratch on the 16×16 layout. Use a measured curriculum over Easy → Medium → Hard within this one 16×16 map; this is a difficulty curriculum, not a second map. Persist the curriculum configuration and episode-level metrics.

## 2. OMNI Voice — one audio owner and proper turn-taking

The present defect is that pressing the microphone does not reliably stop OMNI's current utterance, the recognition callback discards speech while `speaking` is true, and the speech source can be considered finished before its actual `ended` event. Replace this with an explicit audio-turn state machine.

### Required state machine

`IDLE → SPEAKING → INTERRUPTING → LISTENING → THINKING → SPEAKING → IDLE`

- There must be exactly one active TTS source and one speech scheduler instance for the application.
- Starting Push-to-Talk must synchronously suspend the scheduler, clear pending unsolicited commentary, abort the current TTS request if it is still generating, stop the active Web Audio source and only then start microphone recognition.
- The old playback promise must resolve after the source has ended/stopped and its cleanup has run. Never start a second source while the first source is still active.
- While listening, no event commentary, greeting, report narration or queued announcement may start. Drop stale notifications rather than playing them after the user stops talking.
- Recognition must not ignore the user because OMNI was speaking immediately before the microphone was opened. The microphone starts only after playback is stopped.
- On a final transcript: stop/abort recognition, release the microphone turn, send the command once, process the action, and only then enqueue OMNI's reply. Prevent duplicate final transcripts from triggering duplicate commands.
- Do not let OMNI's own TTS be captured and interpreted as a user command. Use half-duplex capture as the reliable baseline. If implementing hands-free interruption, add real VAD with browser echo cancellation/noise suppression and test it with speaker playback; do not claim VAD based on a button state.
- Handle browser permission denial, missing recognition API, no-speech timeout, route changes, component unmount, repeated mic clicks, backend timeout, TTS timeout, and aborted fetches.
- Keep the microphone UI honest: show `Listening`, `Thinking`, `Speaking`, `Microphone denied`, `No speech detected`, and a clear push-to-talk affordance.

### One playback lifecycle

The `SpeechScheduler` is the only owner of the utterance queue. It must expose explicit `suspend()`, `resume()`, `clear()` and `setVerbosity()` behavior. Playback must use a single `AudioContext` and a single active `AudioBufferSourceNode`. All stop paths must be idempotent. Every event listener, timeout and animation frame must be cleaned up. The browser cache should store completed decoded buffers, not a shared in-flight Promise that one caller's abort can cancel for everyone.

### OMNI verbosity controls must actually work

The four controls must be legible and visibly selectable: **All / Key / Critical / Off**. They must affect queued and currently speaking commentary immediately, not only future enqueue calls.

- **All:** task starts, progress, pickups/deliveries, status and alerts.
- **Key:** important milestones, delivery summaries and warnings.
- **Critical:** collisions, depleted battery and episode-ending failures only.
- **Off:** no unsolicited commentary; direct user commands may still receive spoken answers when audio output is enabled.

Volume, mute, verbosity and current state must be reflected consistently in the sidebar and Voice page. The `Speaking…` indicator must come from the actual active source, not merely a queue item. Switching to Off or Mute must stop active audio and clear queued narration immediately.

### Required voice tests

Add automated scheduler tests and a browser/manual QA script for:
- press mic during TTS generation;
- press mic halfway through an audible sentence;
- trigger two high-priority events in one tick;
- change All → Critical → Off while a sentence is playing;
- speak one command and verify exactly one backend action;
- try to speak while OMNI is playing and confirm OMNI is silent before recognition begins;
- click mic repeatedly; route change while speaking/listening; deny permission; no speech; API/TTS timeout;
- prove there is never more than one live source and the audio queue does not jam.

## 3. Bonus 1 — genuine MFCC + GMM-HMM speech recognition

The existing browser SpeechRecognition API plus keyword/regex command routing is not the required voice-ML bonus. Implement a real local MFCC + GMM-HMM classifier for a fixed command vocabulary.

- Implement deterministic audio loading/resampling, silence trimming/VAD, pre-emphasis, framing/windowing, FFT/power spectrum, mel filterbank, log energies, DCT MFCCs and optional delta features. Document sample rate, frame length, hop length, coefficient count and normalization.
- Train one `hmmlearn.hmm.GMMHMM` (or an equivalently transparent GMM-HMM implementation) per command class. Do not substitute Whisper, cloud speech-to-text, a transformer recognizer or regex as the classifier.
- Add a recording workflow that saves real labeled WAV recordings under a documented folder structure. Include a small predefined command vocabulary for safe actions such as start, pause, resume, restart, status, battery, success rate, open 2D, open 3D and stop listening.
- Do not invent or fabricate audio data. The model must report `UNTRAINED` until the user records a real dataset and runs the training script.
- Split by recording session/speaker, not random frames, to prevent leakage. Report per-class precision/recall, confusion matrix, macro-F1, rejection/unknown-command rate and latency.
- Use confidence and margin thresholds; uncertain or unknown audio must not execute a command. Ask for repetition instead.
- Keep TTS local/offline. Do not use browser SpeechRecognition as the primary Bonus 1 classifier; it may remain an explicitly labeled fallback only.
- Integrate the result into OMNI's safe command registry and show the model status/training metrics in the Voice page.

**Acceptance:** a real dataset is recorded; a model checkpoint is trained; a held-out session evaluation artifact exists; the live microphone path invokes the GMM-HMM model; unknown audio is rejected safely.

## 4. Bonus 2 — genuine cooperative multi-agent RL

Two robots driven by one shared Q-table are parameter sharing, not sufficient evidence of two independently adapting cooperative agents.

- Maintain an independent learner/policy state for each robot (or justify parameter sharing with a separate multi-agent learning algorithm and prove that both agents adapt from their own experience).
- Add an explicit team reward component plus local task reward. Document reward decomposition and prevent one robot's completed transition from being incorrectly assigned to the other robot.
- Implement task allocation based on task urgency/deadline, distance, battery feasibility and current workload. Do not assign the same package twice.
- Add reservation/coordination for shared aisles, pickup/delivery cells and chargers. Avoid deadlocks with deterministic tie-breaking, yield behavior and bounded reservation timeouts.
- Expose each robot's policy identity, update count, reward and assigned task in the simulation and report.
- Preserve collision handling and make inactive/finished/crashed robots occupy their cell until the environment explicitly releases or moves them.

**Acceptance:** tests prove the agents are independently updated, assignments are unique, charger/aisle contention is handled, and the cooperative experiment compares independent learners with and without team coordination on identical seeds.

## 5. Bonus 3 — valid online RL with checkpoint lineage

- Treat the pretrained checkpoint as immutable. Record a cryptographic hash before and after the online experiment and prove it never changes.
- Create a child policy/checkpoint for online adaptation. Use an update rule consistent with the selected online algorithm; do not silently create a Q-Learning agent while the UI claims SARSA or Expected SARSA.
- For SARSA, use the next behavior action. For Expected SARSA, use the next-state policy expectation. For Q-Learning, use the valid-action maximum. Handle terminated and truncated transitions correctly.
- Add bounded exploration, configurable learning rate and an online-update counter. Provide pause/resume and reset semantics.
- Persist child checkpoint lineage: parent checkpoint ID/hash, algorithm, encoder version `se-1.2`, environment/layout version, run ID, update count, seed, timestamp and source of transitions.
- On algorithm change, robot-count change or reset, invalidate the in-memory online child safely. Never continue training an old child while the UI displays a new base policy.
- Keep a frozen copy of the selected trained policy as the fixed-policy control, running on the exact same recorded scenario stream as the online-learning copy. Log identical initial conditions and exogenous events; don't claim a paired comparison if RNG streams diverge.

**Acceptance:** a reproducible fixed-vs-online experiment is saved; frozen parent hash is unchanged; child checkpoint can be resumed; metrics and lineage are visible in the report.

## 6. Bonus 4 — adaptive environment with a real experiment

- Keep one 16×16 layout. Adapt difficulty parameters only: number/speed of forklifts, dynamic event frequency, charger outage rate, deadline tightness and obstacle pause/move probability.
- Use a rolling performance window with configurable size (default 10 completed episodes), team success rate and average reward. Include hysteresis and a minimum number of episodes before the first change to avoid oscillation.
- Apply changes only at the next episode reset. Never mutate the running episode's rules.
- Record old/new difficulty, window metrics, threshold, episode and exact changed parameters.
- Run an ablation comparing the adaptive controller with the same training setup held at one fixed difficulty over paired seeds, identical initial tasks and exogenous random events.
- The UI tile must show active state and current difficulty; a toggle that does not affect the environment is not acceptable.

**Acceptance:** experiment JSON/CSV and plots demonstrate the controller's actual decisions and compare average reward, success rate, deliveries, collisions and deadline misses.

## 7. Bonus 5 — Learned hierarchical reinforcement learning

- Implement a high-level policy that selects temporally extended options/subgoals such as `GO_TO_PICKUP`, `DELIVER_PACKAGE`, `GO_TO_CHARGER` and `WAIT_FOR_SAFE_PASSAGE`.
- Implement a low-level learned policy that selects primitive actions using the existing action IDs. Do not replace the robot's mesh, movement interpolation or carrying mechanism.
- Define each option's initiation set, termination condition, internal policy and reward accumulation. Use a correct SMDP/option update with elapsed duration and discounted cumulative reward.
- Include option timeouts and safe termination when a route is blocked, charger goes offline or a robot finishes/fails.
- Save both high- and low-level policy state with encoder/layout/version metadata.
- Compare flat RL vs hierarchical RL on the same fixed scenario suite. Report success, reward, deliveries, primitive actions, number of options, option duration and learning speed.
- Do not mark Bonus 5 complete unless the high-level policy is learned, the low-level controller is a learned policy, and the combined system is evaluated reproducibly.

## 8. RL validity and performance work

The current saved evaluation is weak outside Easy. Do not conceal it. Improve the model and make the comparison rigorous.

- Keep Q-Learning, SARSA and Expected SARSA as three genuinely different algorithms.
- Audit the state representation for the Markov property and aliasing. Include every decision-relevant variable the robot can observe: target/task stage, battery bucket, deadline slack, local blocked/hazard information, charger availability and any teammate/traffic features required by the policy. Document what remains partially observable.
- Keep action masking consistent in action selection and every TD target.
- Audit reward scale and shaping. Use potential-based shaping with a documented potential and raw rewards for evaluation. Report reward components separately.
- Do not add an external navigation-planner agent or competing planner benchmark. Evaluate reinforcement-learning variants against one another using identical seeds, task distributions and environment dynamics; report raw task outcomes and measured policy activity only.
- Run multiple independent training seeds (minimum 3; target 5) for each algorithm. Evaluate on a fixed unseen suite (minimum 200 scenarios per difficulty per trained policy) with identical initial task seeds and event streams. Report mean, standard deviation and confidence intervals.
- Use a stable convergence criterion (e.g. rolling success/reward reaches and sustains a target band), not just the first crossing of an arbitrary percentage.
- Save raw per-episode CSV/JSONL, configs, seed lists, environment hash, checkpoints, plots and a concise summary. Do not save only PNGs.
- Add curriculum training over difficulty levels on the same 16×16 map. Log when and why the curriculum advances or backs off.
- Re-evaluate all ensemble methods. Do not make an ensemble the default unless it beats or provides a clearly justified robustness benefit over the best single model.

Do not promise a percentage target before training. A result is acceptable only when it is measured and reproducible. No path-planner comparison or traditional navigation baseline is part of this project.

## 9. Backend correctness and robustness audit

Inspect and fix at minimum:

- reset/step/pause/resume/configure race conditions; use an explicit async lock or serialized command queue so reset cannot be followed by a stale tick, and await asynchronous configuration calls from both REST and OMNI command handlers;
- one running episode task per SimulationService, no duplicate `_run()` workers;
- online agent invalidation when the algorithm changes;
- online update equations and selected-algorithm identity;
- simultaneous robot and forklift collision resolution, including stationary/inactive robot occupancy;
- action masks at boundaries, blocked cells, unavailable chargers, task transitions and terminal states;
- reward/termination/truncation semantics and time-limit bootstrapping;
- battery accounting: record gross energy consumed and energy charged separately; net start-minus-end battery is not total consumption;
- bounded event/report history and defensive serialization;
- websocket disconnect/reconnect and multiple clients;
- checkpoint schema/version validation, atomic writes and corrupt/missing checkpoint messages;
- deterministic random streams per scenario/dynamics/obstacle/event/exploration source, with paired evaluations using recorded exogenous scenarios.

Add tests for each identified regression. Keep the server authoritative; the browser must never invent robot state or actions.

## 10. Frontend — match the supplied images, preserve the robots

The reference files live in `OMNISTOCK_VISUAL_IMPLEMENTATION_PACK/`:

- `00_full_design_board.png` — overall visual language and combined screen layout.
- `01_dashboard_overview.png` — Dashboard.
- `02_simulation_3d.png` — 3D warehouse.
- `03_simulation_2d.png` — 2D grid simulation.
- `04_omni_voice_assistant.png` — OMNI and Voice Control / bonus tiles.
- `05_training_analytics.png` — Training / analytics.
- `06_robot_model_visual_PRESERVE_ONLY.png` — reference for the already-approved robot; do not remodel it.

Treat the images as the visual specification, not loose inspiration. Match layout, panel placement, relative proportions, density, typography, color, glow, gradients, borders, spacing, background motion, warehouse floor and report composition as closely as practical at the reference viewport. Use the actual API/streaming data. Do not use screenshots as backgrounds.

Required screens: Dashboard, 3D Simulation, 2D Simulation, OMNI Voice, Training, Analytics and Performance Report. The report must have a coherent, polished design even though no separate report screenshot is included; derive its visual language from the board and analytics reference.

- Rebuild the exact neon navy/blue/cyan identity, green success and violet delivery/training accents.
- Recreate the animated background and polished concrete 3D floor. Keep it optimized for the user's RTX 3050 4GB / 16GB RAM laptop: instancing, lazy-loaded scenes, capped DPR, no excessive high-poly geometry or unbounded animation loops.
- Make the full 16×16 floor visible in 3D and 2D. Ensure the grid uses coordinates and dimensions supplied by the backend.
- Keep responsive behavior; do not force a 1100px minimum width as the only layout behavior.
- Preserve existing robot model assets, rig, colors, wheel motion, animation states, pickup/delivery behavior and interaction. Only reposition the environment around the existing robots.
- Make the All / Key / Critical / Off sound controls visibly separated, readable and functional.
- Provide loading, empty, disconnected, error and permission-denied states.

At each target viewport, capture screenshots after the build and compare them to the references. Include a brief visual-diff report identifying any remaining measurable differences. Do not claim “pixel perfect” without a screenshot comparison.

## 11. Required verification and handover

Run and report the actual result of:

### Backend
- `python -m compileall -q app`
- `python -m pytest -q`
- 16×16 layout invariant tests
- environment reset/step deterministic seed test
- one-robot and two-robot smoke episodes
- collision, stationary-robot reservation, charger outage, battery, deadline, timeout and blocked-route tests
- speech-recognition feature/training/inference tests with a real recorded sample set
- multi-agent, online, adaptive and hierarchical integration/experiment tests

### Frontend
- `npm run build`
- `npx tsc -b` if the project exposes the script independently
- component/state tests for scheduler suspension and verbosity
- browser test proving one active TTS source, microphone interruption, one command per press and no echo-triggered command
- visual screenshots for all required pages at the reference viewport and a smaller desktop viewport

### Data and documentation
- regenerate all checkpoints for `se-1.2` and 16×16;
- save raw experiment records and summary;
- update README, OMNISTOCK.md, architecture/spec, API docs, bonus-status endpoint and UI tiles;
- list which bonuses are complete, partial or blocked by missing user-recorded audio; never mark an untrained MFCC/GMM-HMM model as complete;
- provide exact commands to install dependencies, record audio, train, run the server and reproduce evaluation.

### Final quality gate
Do not stop after writing code. Run the checks, fix failures, rerun them, inspect the diffs and summarize modified files. Explicitly list tests that could not be run and why. Never alter the approved robot model/mechanism to compensate for a bad environment layout or camera fit.
