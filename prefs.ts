/** OMNI voice preferences with defensive parsing of browser-persisted settings. */
export type Verbosity = 'all' | 'important' | 'critical' | 'off'
export type VoicePrefs = { enabled: boolean; volume: number; rate: number; verbosity: Verbosity }

const KEY = 'omnistock.voice.v1'
export const DEFAULT_PREFS: VoicePrefs = { enabled: true, volume: 0.85, rate: 172, verbosity: 'important' }
const VERBOSITIES = new Set<Verbosity>(['all', 'important', 'critical', 'off'])

const clamp = (value: unknown, fallback: number, min: number, max: number) => {
  const n = typeof value === 'number' ? value : Number.NaN
  return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback
}

export function loadPrefs(): VoicePrefs {
  try {
    const raw = localStorage.getItem(KEY)
    if (!raw) return { ...DEFAULT_PREFS }
    const value: unknown = JSON.parse(raw)
    if (!value || typeof value !== 'object' || Array.isArray(value)) return { ...DEFAULT_PREFS }
    const parsed = value as Record<string, unknown>
    const verbosity = parsed.verbosity as Verbosity
    return {
      enabled: typeof parsed.enabled === 'boolean' ? parsed.enabled : DEFAULT_PREFS.enabled,
      volume: clamp(parsed.volume, DEFAULT_PREFS.volume, 0, 1),
      rate: clamp(parsed.rate, DEFAULT_PREFS.rate, 130, 210),
      verbosity: VERBOSITIES.has(verbosity) ? verbosity : DEFAULT_PREFS.verbosity,
    }
  } catch {
    return { ...DEFAULT_PREFS }
  }
}

export function savePrefs(p: VoicePrefs) {
  try { localStorage.setItem(KEY, JSON.stringify(p)) } catch { /* private mode / storage disabled */ }
}

export const VERBOSITY_LABEL: Record<Verbosity, string> = {
  all: 'Chatty — task starts, progress and alerts',
  important: 'Key moments — deliveries, problems, summaries',
  critical: 'Critical only — failures and safety',
  off: 'Silent — only answers your commands',
}
