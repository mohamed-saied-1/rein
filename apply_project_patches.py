#!/usr/bin/env python3
"""Apply only the source-level repairs included in this pack.

This is deliberately conservative: every textual patch verifies its anchor count and aborts
before writing if the checked-out branch differs. Robot models/animation/drive mechanics are
never patched. A pre-install backup is created by INSTALL_OMNISTOCK_REPAIR.ps1.
"""
from __future__ import annotations
import argparse
import json
import math
import shutil
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]


def fail(msg: str) -> None:
    raise SystemExit(f"PATCH ABORTED: {msg}")


def replace_exact(path: Path, old: str, new: str, label: str, expected: int = 1) -> None:
    if not path.is_file():
        fail(f"required file not found: {path}")
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != expected:
        fail(f"{label}: expected {expected} exact anchor(s), found {count} in {path}")
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def replace_block(path: Path, start: str, end: str, replacement: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    a = text.find(start)
    if a < 0:
        fail(f"{label}: start anchor not found in {path}")
    b = text.find(end, a + len(start))
    if b < 0:
        fail(f"{label}: end anchor not found after start anchor in {path}")
    if text.find(start, a + len(start)) >= 0:
        fail(f"{label}: ambiguous duplicate start anchor in {path}")
    path.write_text(text[:a] + replacement + text[b + len(end):], encoding="utf-8", newline="\n")


def apply_layout(root: Path) -> None:
    src = PACK / "PATCHES" / "layout_16x16.py"
    dst = root / "backend/app/environment/layout.py"
    if not dst.is_file(): fail(f"not an OMNISTOCK repository: missing {dst}")
    shutil.copy2(src, dst)


def apply_state_encoder(root: Path) -> None:
    p = root / "backend/app/environment/env.py"
    old = 'STATE_RADICES = [12, 12, 2, 9, 4, 3, 3, 3, 3, 3, 3]\nTHEORETICAL_STATE_SPACE = math.prod(STATE_RADICES)  # 7,558,272\nENCODER_VERSION = "se-1.1"'
    new = 'STATE_RADICES = [16, 16, 2, 9, 4, 3, 3, 3, 3, 3, 3]\nTHEORETICAL_STATE_SPACE = math.prod(STATE_RADICES)  # 13,436,928\nENCODER_VERSION = "se-1.2"'
    replace_exact(p, old, new, "16x16 state encoder")

    p = root / "backend/app/algorithms/agents.py"
    replace_exact(p, '"encoder": "se-1.1"', '"encoder": "se-1.2"', "checkpoint encoder metadata")
    old_load = """    def load(self, path):
        d = np.load(path)
        self.Q = {int(k): v.astype(np.float32) for k, v in zip(d["keys"], d["values"])}
        return self"""
    new_load = """    def load(self, path):
        meta_path = os.path.splitext(path)[0] + ".json"
        if not os.path.isfile(meta_path):
            raise ValueError(f"Checkpoint metadata is missing: {meta_path}. Refusing an unversioned policy.")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("encoder") != "se-1.2":
            raise ValueError(f"Checkpoint encoder {meta.get('encoder')!r} is incompatible; this build requires se-1.2 / 16x16.")
        with np.load(path, allow_pickle=False) as d:
            keys = d["keys"]
            values = d["values"]
            if values.ndim != 2 or values.shape != (len(keys), N_ACTIONS):
                raise ValueError("Checkpoint Q-table has an invalid shape.")
            if len(set(int(k) for k in keys)) != len(keys):
                raise ValueError("Checkpoint contains duplicate state IDs.")
            self.Q = {int(k): v.astype(np.float32) for k, v in zip(keys, values)}
        return self"""
    replace_exact(p, old_load, new_load, "reject incompatible or malformed checkpoint")

    p = root / "backend/app/training/train.py"
    replace_exact(p, 'from app.environment.env import WarehouseEnv, THEORETICAL_STATE_SPACE',
                  'from app.environment.env import WarehouseEnv, THEORETICAL_STATE_SPACE, STATE_RADICES\nfrom app.environment.layout import FREE',
                  "training imports")
    replace_exact(p, 'REACHABLE_BOUND_MULTI = 132_120',
                  'REACHABLE_BOUND_MULTI = len(FREE) * math.prod(STATE_RADICES[2:])',
                  "reachable-state upper-bound formula")
    if "import math\n" not in p.read_text(encoding="utf-8"):
        replace_exact(p, "import json\n", "import json\nimport math\n", "math import")


def apply_frontend_grid(root: Path) -> None:
    p = root / "frontend/src/scenes/warehouse/Warehouse3D.tsx"
    replace_exact(p,
        'const cell = (x: number, y: number, h = 0) => new THREE.Vector3(x - 5.5, h, y - 5.5)',
        'const GRID_SIZE = 16\nconst GRID_HALF = GRID_SIZE / 2\nconst cell = (x: number, y: number, h = 0) => new THREE.Vector3(x - (GRID_SIZE - 1) / 2, h, y - (GRID_SIZE - 1) / 2)',
        "3D world coordinate origin")
    replace_exact(p,
        'for (const x of [-7, 7]) for (const z of [-7, -2.5, 2]) {',
        'for (const x of [-9, 9]) for (const z of [-8.5, -2.5, 2.5, 8.5]) {',
        "move warehouse pillars outside the 16x16 operating area")
    replace_exact(p,
        'for (let i = 0; i <= 12; i++) pts.push(i - 6, 0.006, -6, i - 6, 0.006, 6, -6, 0.006, i - 6, 6, 0.006, i - 6)',
        'for (let i = 0; i <= GRID_SIZE; i++) pts.push(i - GRID_HALF, 0.006, -GRID_HALF, i - GRID_HALF, 0.006, GRID_HALF, -GRID_HALF, 0.006, i - GRID_HALF, GRID_HALF, 0.006, i - GRID_HALF)',
        "3D grid geometry")
    replace_exact(p, 'for (let i = 0; i < 24; i++) {\n      const t = -6 + i * 0.5 + 0.12\n      out.push({ p: [t, 0.008, -6.12], s: [0.24, 0.005, 0.07] }, { p: [t, 0.008, 6.12], s: [0.24, 0.005, 0.07] })\n      out.push({ p: [-6.12, 0.008, t], s: [0.07, 0.005, 0.24] }, { p: [6.12, 0.008, t], s: [0.07, 0.005, 0.24] })\n    }',
        'for (let i = 0; i < GRID_SIZE * 2; i++) {\n      const t = -GRID_HALF + i * 0.5 + 0.12\n      const edge = GRID_HALF + 0.12\n      out.push({ p: [t, 0.008, -edge], s: [0.24, 0.005, 0.07] }, { p: [t, 0.008, edge], s: [0.24, 0.005, 0.07] })\n      out.push({ p: [-edge, 0.008, t], s: [0.07, 0.005, 0.24] }, { p: [edge, 0.008, t], s: [0.07, 0.005, 0.24] })\n    }',
        "3D floor edge markings")
    replace_exact(p, 'for (let k = 0; k <= 6; k++) { const t = (k * N) / 6;',
                  'for (let k = 0; k <= 8; k++) { const t = (k * N) / 8;',
                  "16x16 floor slab seams every two cells")
    replace_exact(p, '{/* the 12×12 operating area: brighter polished concrete with crisp reflections */}',
                  '{/* the single 16×16 operating area: brighter polished concrete with crisp reflections */}',
                  "3D floor label")
    replace_exact(p, '<planeGeometry args={[12, 12]} />', '<planeGeometry args={[GRID_SIZE, GRID_SIZE]} />', "3D operating floor geometry")
    replace_exact(p,
        'cinematic: { pos: [0.4, 8.6, 9.4], target: [0, 0, 0.9] },\n  hero: { pos: [-3.2, 3.4, 9.2], target: [2.2, 1.0, -1.5] },\n  top: { pos: [0, 15.5, 0.01], target: [0, 0, 0] },',
        'cinematic: { pos: [0.5, 12.5, 14.2], target: [0, 0, 0.8] },\n  hero: { pos: [-4.4, 4.8, 13.5], target: [2.8, 1.0, -1.5] },\n  top: { pos: [0, 22, 0.01], target: [0, 0, 0] },',
        "3D camera fit")
    replace_exact(p, 'maxDistance={30}', 'maxDistance={45}', "3D camera orbit range")
    replace_exact(p, "<fog attach=\"fog\" args={['#070e24', 16, 38]} />",
                  "<fog attach=\"fog\" args={['#070e24', 22, 52]} />", "3D fog range")
    replace_exact(p, 'shadow-camera-left={-9} shadow-camera-right={9} shadow-camera-top={9} shadow-camera-bottom={-9}',
                  'shadow-camera-left={-12} shadow-camera-right={12} shadow-camera-top={12} shadow-camera-bottom={-12}',
                  "3D shadow camera bounds")

    p = root / "frontend/src/components/hud.tsx"
    replace_exact(p, 'const c = 50, size = 600', 'const size = 640, c = size / 16', "2D 16x16 grid scale")
    replace_exact(p, 'Array.from({ length: 13 })', 'Array.from({ length: 17 })', "2D grid line count")

    p = root / "frontend/src/pages/Simulation2D.tsx"
    replace_exact(p, '12 × 12 grid · same backend snapshots as 3D · no WebGL required',
                  '16 × 16 warehouse · same backend snapshots as 3D · no WebGL required',
                  "2D grid label")


def apply_omni_voice(root: Path) -> None:
    p = root / "frontend/src/voice/scheduler.ts"
    shutil.copy2(PACK / "PATCHES/scheduler.ts", p)
    p = root / "frontend/src/voice/tts.ts"
    shutil.copy2(PACK / "PATCHES/tts.ts", p)
    p = root / "frontend/src/voice/prefs.ts"
    shutil.copy2(PACK / "PATCHES/prefs.ts", p)

    p = root / "frontend/src/components/sound.tsx"
    replace_exact(p, 'grid grid-cols-4 gap-1', 'grid grid-cols-4 gap-1.5', "voice verbosity control spacing")
    replace_exact(p, 'text-[10.5px] py-1 rounded-md font-display font-bold border transition-colors',
                  'text-[11px] px-1.5 py-1.5 whitespace-nowrap rounded-md font-display font-bold border transition-colors',
                  "voice verbosity button readability")

    # VoicePage command handoff is applied atomically in the second-stage patcher.

    p = root / "frontend/src/stores/omni.tsx"
    txt = p.read_text(encoding="utf-8")
    if 'const play = useCallback(async (u: Utterance, signal: AbortSignal) =>' not in txt:
        fail("OMNI audio play() anchor not found; expected this repository's omnistock branch")
    if 'activeSourceRef' not in txt:
        # Keep a single explicit reference to the active Web Audio source for diagnostics/cleanup.
        replace_exact(p, '  const ctxRef = useRef<AudioContext | null>(null)\n',
                      '  const ctxRef = useRef<AudioContext | null>(null)\n  const activeSourceRef = useRef<AudioBufferSourceNode | null>(null)\n',
                      "active audio source reference")

    play_block = '''  /** One active source only. On abort, src.stop() is requested and this Promise resolves from onended. */
  const play = useCallback(async (u: Utterance, signal: AbortSignal) => {
    const mood: Mood = u.mood ?? 'EXPLAINING'
    window.clearTimeout(idleTimer.current)
    setBubble(u.text)
    setState(mood)
    const ac = ctxRef.current
    const audible = prefsRef.current.enabled && unlockedRef.current && ac && ac.state === 'running'

    if (!audible) {
      await new Promise<void>(resolve => {
        let settled = false
        const finish = () => {
          if (settled) return
          settled = true
          window.clearTimeout(timer)
          signal.removeEventListener('abort', finish)
          resolve()
        }
        const timer = window.setTimeout(finish, Math.min(6000, 1400 + u.text.length * 40))
        signal.addEventListener('abort', finish, { once: true })
        if (signal.aborted) finish()
      })
      if (!signal.aborted) backToIdle(400)
      return
    }

    let buf: AudioBuffer
    try {
      buf = await synthesize(ac!, u.text, prefsRef.current.rate, signal)
    } catch (e: any) {
      if (signal.aborted || e?.name === 'AbortError') return
      setAudioNote(e.message)
      backToIdle(2500)
      throw e
    }
    if (signal.aborted) return

    setAudioNote(null)
    const src = ac!.createBufferSource()
    src.buffer = buf
    activeSourceRef.current = src
    const an = ac!.createAnalyser()
    an.fftSize = 512
    src.connect(an)
    an.connect(gainRef.current!)
    const arr = new Float32Array(an.fftSize)
    let raf = 0
    let settled = false
    let guard: number | undefined
    setSpeaking(true)
    setState(mood === 'EXPLAINING' ? 'SPEAKING' : mood)

    await new Promise<void>(resolve => {
      const finish = () => {
        if (settled) return
        settled = true
        if (guard !== undefined) window.clearTimeout(guard)
        if (stopFallback !== undefined) window.clearTimeout(stopFallback)
        signal.removeEventListener('abort', abortPlayback)
        src.onended = null
        cancelAnimationFrame(raf)
        try { src.disconnect() } catch { /* already disconnected */ }
        try { an.disconnect() } catch { /* already disconnected */ }
        if (activeSourceRef.current === src) activeSourceRef.current = null
        level.current = 0
        setSpeaking(false)
        resolve()
      }
      let stopFallback: number | undefined
      const requestStop = () => {
        if (settled) return
        try {
          src.stop()
          // Web Audio normally fires onended immediately after stop; this bounded fallback
          // handles browsers that fail to dispatch it while ensuring the source is stopped first.
          stopFallback = window.setTimeout(finish, 250)
        } catch { finish() }
      }
      const abortPlayback = () => requestStop()
      const tick = () => {
        if (settled || signal.aborted) return
        an.getFloatTimeDomainData(arr)
        let sum = 0
        for (const v of arr) sum += v * v
        level.current = Math.sqrt(sum / arr.length)
        raf = requestAnimationFrame(tick)
      }
      src.onended = finish
      signal.addEventListener('abort', abortPlayback, { once: true })
      guard = window.setTimeout(requestStop, buf.duration * 1000 + 2000)
      if (signal.aborted) { abortPlayback(); return }
      try { src.start(); tick() } catch { finish() }
    })
    if (!signal.aborted) backToIdle(600)
  }, [backToIdle])'''
    replace_block(p,
        '  const play = useCallback(async (u: Utterance, signal: AbortSignal) => {',
        '  }, [backToIdle])', play_block, "single-source cancellable playback")

    prefs_block = '''  const setPrefs = useCallback((p: Partial<VoicePrefs>) => {
    const next = { ...prefsRef.current, ...p }
    prefsRef.current = next // scheduler reads this ref synchronously during live queue filtering
    setPrefsState(next)
    savePrefs(next)
    if (gainRef.current) gainRef.current.gain.value = next.volume
    if (p.enabled === false) scheduler.clear()
    if (p.verbosity !== undefined) scheduler.setVerbosity(p.verbosity)
  }, [scheduler])'''
    replace_block(p,
        '  const setPrefs = useCallback((p: Partial<VoicePrefs>) => {',
        '  }, [scheduler])', prefs_block, "live voice preference enforcement")

    listening_block = '''  const setListening = useCallback((on: boolean) => {
    window.clearTimeout(idleTimer.current)
    if (on) {
      scheduler.suspend() // stop current TTS and discard narration before opening the microphone
      setState('LISTENING')
      setBubble("I'm listening… speak now. OMNI will stay silent until your command is processed.")
    } else {
      scheduler.resume()
      backToIdle(400)
    }
  }, [backToIdle, scheduler])'''
    replace_block(p,
        '  const setListening = useCallback((on: boolean) => {',
        '  }, [backToIdle])', listening_block, "microphone owns the audio turn")

    replace_exact(p, '  const speakingRef = useRef(false)\n  speakingRef.current = speaking\n', '', "remove obsolete echo-ignore speaking flag")

    voice_block = '''  const stopVoice = useCallback(() => {
    voiceWanted.current = false
    setVoiceOn(false)
    const rec = recRef.current
    recRef.current = null
    try { rec?.abort?.() } catch { /* recognizer may already have ended */ }
    setListening(false)
  }, [setListening])

  const startVoice = useCallback(() => {
    if (!SR) {
      setVoiceNote('Speech recognition is not available in this browser — type commands on the Voice page.')
      return
    }
    if (recRef.current) return

    // Push-to-talk is intentionally half-duplex: OMNI is stopped before the mic starts.
    scheduler.suspend()
    setListening(true)
    voiceWanted.current = true
    let handled = false
    const r = new SR()
    r.lang = 'en-US'
    r.continuous = false
    r.interimResults = true
    r.onresult = (e: any) => {
      for (let i = e.resultIndex ?? 0; i < e.results.length; i++) {
        const result = e.results[i]
        if (!result.isFinal || handled) continue
        const transcript = String(result[0]?.transcript ?? '').trim()
        if (!transcript) continue
        handled = true
        setHeard(transcript)
        stopVoice() // stops microphone and releases the audio turn before OMNI replies
        void ask(transcript)
        break
      }
    }
    r.onerror = (e: any) => {
      if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
        setVoiceNote('Microphone permission denied.')
        stopVoice()
      } else if (e.error !== 'no-speech' && e.error !== 'aborted') {
        setVoiceNote(`Microphone: ${e.error}`)
        stopVoice()
      }
    }
    r.onend = () => {
      if (recRef.current === r) recRef.current = null
      if (voiceWanted.current && !handled) {
        setVoiceNote('No speech detected. Tap the microphone and try again.')
        stopVoice()
      }
      if (!voiceWanted.current) setVoiceOn(false)
    }
    try {
      r.start()
      recRef.current = r
      setVoiceOn(true)
      setVoiceNote(null)
    } catch (e: any) {
      setVoiceNote(`Microphone: ${e.message}`)
      stopVoice()
    }
  }, [SR, ask, scheduler, setListening, stopVoice])'''
    replace_block(p,
        '  const stopVoice = useCallback(() => {',
        '  }, [SR, ask])', voice_block, "one-command push-to-talk handoff")

    start_block = '''  const startWithVoice = useCallback(async (start: () => Promise<void> | void) => {
    // Start listening from the initiating user gesture, but never speak over the open microphone.
    startVoice()
    await unlock()
    sessionStorage.setItem(GREETED, '1')
    await start()
    if (voiceWanted.current && recRef.current) {
      setBubble('Simulation started. OMNI is listening; tap the microphone again after each command.')
      setState('LISTENING')
    } else if (!SR) {
      setBubble('Simulation started. Speech recognition is unavailable; use typed commands.')
      setState('IDLE')
    }
  }, [startVoice, unlock, SR])'''
    replace_block(p,
        '  const startWithVoice = useCallback(async (start: () => Promise<void> | void) => {',
        '  }, [startVoice, unlock, say, SR])', start_block, "no startup TTS over active mic")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    args = ap.parse_args()
    root = Path(args.project_root).resolve()
    if not (root / "backend/app/main.py").is_file() or not (root / "frontend/package.json").is_file():
        fail(f"{root} does not look like the target OMNISTOCK repository")

    # Every patch runs against the exact omnistock branch layout. Fail closed on unknown revisions.
    apply_layout(root)
    apply_state_encoder(root)
    apply_frontend_grid(root)
    apply_omni_voice(root)
    print("Applied checked source patches: 16x16 single-grid migration + OMNI serialized push-to-talk + live verbosity.")
    print("RobotModel / robot movement / pickup / delivery mechanism files were not modified.")
    print("Remaining bonuses and pixel-perfect visual implementation are specified in MASTER_ENGINEERING_DIRECTIVE.md and require the complete local repository test run.")

if __name__ == "__main__":
    main()
