# OMNISTOCK Verification Plan

This checklist is the acceptance gate after the initial patch and before any final project hand-in.

## A. 16×16 migration

- [ ] `layout.py` reports `default_16x16_v1`, width=16 and height=16.
- [ ] 16 rows; each row has 16 cells.
- [ ] Pickup, delivery, charger, robot-start and forklift patrol coordinates match the grid and are not shelves.
- [ ] The internal grid-connectivity check reaches every free cell and every station.
- [ ] `STATE_RADICES[:2] == [16,16]`; encoder is `se-1.2`; theoretical states = 13,436,928.
- [ ] Old 12×12 checkpoints are archived; new checkpoint metadata pins layout ID, encoder, state-space size and checksum.
- [ ] 2D map and 3D floor show all 16 rows/columns with markers aligned to the backend coordinates.
- [ ] 3D camera fits the whole map; the warehouse dressing does not intrude on operational cells.

## B. OMNI voice turn-taking

- [ ] While OMNI speaks, one mic press cuts current output and clears pending commentary before recognition starts.
- [ ] One mic press produces at most one recognized command and one backend action.
- [ ] Recognition is never discarded merely because OMNI had been speaking before the mic opened.
- [ ] OMNI does not start a reply until the microphone has stopped.
- [ ] Playback promises settle after actual source termination; no overlapping `AudioBufferSourceNode` instances.
- [ ] TTS fetch can be aborted; cache contains only completed buffers.
- [ ] All / Key / Critical / Off changes affect already queued/current commentary immediately.
- [ ] Off suppresses unsolicited narration but permits direct command replies if audio is enabled.
- [ ] Repeated mic clicks, route changes, denied permission, no speech and timeouts are handled.

## C. Remaining bonuses — live proof required

- [ ] Bonus 1: trained MFCC + GMM-HMM from real recordings; held-out evaluation and unknown-command rejection.
- [ ] Bonus 2: independently adapting agents, task allocator, team reward, contention/collision tests and experiment.
- [ ] Bonus 3: immutable parent checkpoint, lineage-preserving child, selected-algorithm update rule and paired fixed-vs-online experiment.
- [ ] Bonus 4: rolling metrics, hysteresis, next-episode changes and fixed-vs-adaptive experiment.
- [ ] Bonus 5: learned high-level options and low-level primitive policy, SMDP update, checkpoints and flat-vs-hierarchical experiment.

## D. Frontend visual QA

- [ ] Dashboard matches `01_dashboard_overview.png` composition and visual system.
- [ ] 3D Simulation matches `02_simulation_3d.png`, with a 16×16 operating floor.
- [ ] 2D Simulation matches `03_simulation_2d.png`, with 16×16 cells and live controls.
- [ ] OMNI Voice matches `04_omni_voice_assistant.png`, including visible functional bonus cards and microphone states.
- [ ] Training/Analytics matches `05_training_analytics.png` and uses real generated experiment files.
- [ ] Robot model and delivery mechanism remain unchanged; compare protected files with pre-change hashes.
- [ ] Responsive layout tested at the reference desktop viewport and a smaller desktop/laptop viewport.

## E. Regression / build

- [ ] `python -m compileall -q app`
- [ ] `python -m pytest -q`
- [ ] `npm run build`
- [ ] `TESTS/test_scheduler_runtime.cjs` after compiling the packaged scheduler (automatically included with installer `-RunChecks`)
- [ ] `npx tsc -b` where applicable
- [ ] Browser test for WebSocket reconnect, simulation reset race, pause/resume, config changes while running, multi-robot occupancy and report correctness.
- [ ] No auxiliary route overlay, route-efficiency KPI, detour counter or external navigation-planner comparison remains in the simulator or report.
- [ ] Raw evaluation CSV/JSONL, seeds, configs, training checkpoints, plots and summary are all present.
- [ ] README/OMNISTOCK docs/API extension status describe exactly what was run and what remains blocked by missing audio recordings.
