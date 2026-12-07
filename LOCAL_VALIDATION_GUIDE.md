# OMNISTOCK — Local validation after installing the repair pack

This guide is for validating the modified local repository. It is not a request to delegate the unfinished items to another coding agent.

## 1. Install and inspect the migration

Extract `OMNISTOCK_ENGINEERING_REPAIR_PACK` beside the project. Open PowerShell in the project root (the folder containing `backend/` and `frontend/`), then run:

```powershell
# Once per environment, install backend and frontend dependencies first.
cd backend
python -m pip install -r requirements.txt
python -m pip install pytest
cd ..
cd frontend
npm install
cd ..
Set-ExecutionPolicy -Scope Process Bypass
.\OMNISTOCK_ENGINEERING_REPAIR_PACK\INSTALL_OMNISTOCK_REPAIR.ps1 -ProjectRoot . -RunChecks
```

The installer creates `.omnistock_backups/repair_<timestamp>/`, preserves any previous visual reference folder, archives the old 12×12 checkpoints/results, and then applies the checked source transformations. It fails closed if an expected source anchor differs. On an installation error, it restores the files that it backed up.

## 2. Run a fresh 16×16 training/evaluation

The installer deliberately does not manufacture new results from old 12×12 checkpoints. After it passes its regression checks, train the new environment:

```powershell
cd backend
python -m app.training.train --episodes 30000
```

Use a longer schedule and more seeds for final academic evidence. The exact seed set, training duration, machine, package versions and evaluation settings must be saved with the new results. Do not copy old results into the new report.

## 3. Run the app

Backend:

```powershell
cd backend
python -m uvicorn app.main:app --port 8000
```

For development frontend, in another terminal:

```powershell
cd frontend
npm run dev
```

For the backend-served build:

```powershell
cd frontend
npm run build
cd ..\backend
python -m uvicorn app.main:app --port 8000
```

## 4. Voice acceptance checks

On `/voice`, test one utterance per mic press. The microphone must close before OMNI speaks its reply. Test with the computer speakers at normal volume, not just headphones. Try a short command while OMNI is speaking, denied microphone permission, silence/no speech, a backend timeout, and navigating away while the mic is active.

Cycle All, Key, Critical and Off while a sentence is speaking and while several announcements are queued. Off must silence automatic narration but keep direct user-requested replies available when audio is not muted. The scheduler runtime checks cover queue policy; the physical mic/speaker echo test still needs to run in the user's browser and machine.

## 5. Visual acceptance checks

Capture the running screens at 1600×900 and compare each real page to the supplied images. The pack updates the 16×16 grid, floor, camera framing and reference folder, but does not claim that every frontend page has already reached pixel-level fidelity. The existing robot model and delivery mechanics are protected; do not edit them to improve the warehouse framing.

## 6. Remaining academic implementation boundary

This repair does not claim completion of the full MFCC/GMM-HMM recognizer, independent cooperative agents, a paired fixed-vs-online experiment, a validated fixed-vs-adaptive experiment, or learned hierarchical RL. Those require real microphone recordings, complete algorithm/runtime integration, reproducible seeds and saved evaluation artifacts. The API reports these as partial/not implemented rather than marking them complete.

## 7. Rollback

Use the backup path printed by the installer:

```powershell
.\OMNISTOCK_ENGINEERING_REPAIR_PACK\ROLLBACK_OMNISTOCK_REPAIR.ps1 -ProjectRoot . -BackupPath .\.omnistock_backups\repair_<timestamp>
```

Do not delete the backup until the migrated build, training run and browser checks have been reviewed.
