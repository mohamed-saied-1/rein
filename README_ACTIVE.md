# OMNISTOCK — Multi-Robot Warehouse Reinforcement Learning

The active application is the `omnistock` branch implementation under `backend/` and `frontend/`. The installer archives the obsolete single-robot 9×7 prototype files that previously sat at the repository root; they can be recovered with the rollback script if needed.

## Run locally

```powershell
# Backend
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000

# Frontend development server (separate terminal)
cd frontend
npm install
npm run dev
```

For a production-style local run, build the frontend with `npm run build` and start Uvicorn from `backend/`; the backend serves `frontend/dist` when present.

## Active architecture

- One canonical 16×16 warehouse layout (`default_16x16_v1`).
- Tabular Q-Learning, SARSA and Expected SARSA; an ensemble combines trained policies.
- FastAPI simulation engine and WebSocket snapshots are authoritative for robot state.
- React / TypeScript UI with live 2D and 3D warehouse views.
- OMNI offline TTS and a half-duplex voice interaction pipeline.
- Reports use measured episode outcomes, task completion, rewards, energy accounting and actual policy activity.

See `OMNISTOCK.md` for the active branch status and `OMNISTOCK_VERIFICATION_PLAN.md` for the migration test plan. Legacy model files and the old 9×7 simulator should not be used as evidence for the 16×16 environment.
