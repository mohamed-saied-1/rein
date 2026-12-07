/**
 * OMNI's single-owner speech scheduler.
 * Guarantees serial playback, hard microphone/listening suspension, live verbosity changes,
 * stale-message expiry, deduplication and deterministic priority handling.
 */
import type { Verbosity } from './prefs'

export type Priority = 'user' | 'critical' | 'high' | 'normal' | 'low'
export type Mood = 'GREETING' | 'EXPLAINING' | 'WARNING' | 'CELEBRATING'
export type Utterance = {
  text: string
  priority: Priority
  mood?: Mood
  key?: string
  cooldownMs?: number
  ttlMs?: number
  supersedes?: boolean
  robot?: string | null
  /** Explicitly mark direct user-requested speech; automatic greetings must obey Off. */
  allowWhenOff?: boolean
}
type Queued = Utterance & { at: number; seq: number }
export type SpeechLogEntry = { t: number; text: string; priority: Priority; outcome: 'spoken' | 'dropped' | 'interrupted' | 'expired'; reason?: string }

const RANK: Record<Priority, number> = { user: 4, critical: 3, high: 2, normal: 1, low: 0 }
const COOLDOWN: Record<Priority, number> = { user: 0, critical: 10_000, high: 15_000, normal: 25_000, low: 60_000 }
const TTL: Record<Priority, number> = { user: 20_000, critical: 15_000, high: 9_000, normal: 5_000, low: 6_000 }
const GAP_AFTER: Record<Priority, number> = { user: 250, critical: 600, high: 1_200, normal: 2_500, low: 2_500 }
const SAME_TEXT_WINDOW = 90_000
const MAX_QUEUE = 4

function allowed(u: Utterance, v: Verbosity) {
  if (u.priority === 'user') return v !== 'off' || u.allowWhenOff !== false
  if (v === 'off') return false
  if (v === 'critical') return u.priority === 'critical'
  if (v === 'important') return u.priority === 'critical' || u.priority === 'high'
  return true
}

type SchedulerOptions = {
  play: (u: Utterance, signal: AbortSignal) => Promise<void>
  verbosity: () => Verbosity
  onChange?: (speaking: Utterance | null) => void
}

export class SpeechScheduler {
  private queue: Queued[] = []
  private current: { u: Queued; abort: AbortController } | null = null
  private lastByKey = new Map<string, number>()
  private lastText = new Map<string, number>()
  private nextFreeAt = 0
  private seq = 0
  private timer: number | undefined
  private suspended = false
  readonly log: SpeechLogEntry[] = []
  private opts: SchedulerOptions

  constructor(opts: SchedulerOptions) { this.opts = opts }

  private note(u: Utterance, outcome: SpeechLogEntry['outcome'], reason?: string) {
    this.log.push({ t: Date.now(), text: u.text, priority: u.priority, outcome, reason })
    if (this.log.length > 120) this.log.shift()
  }

  private pruneReservations(now: number) {
    const cutoff = now - SAME_TEXT_WINDOW
    for (const [key, at] of this.lastByKey) if (at < cutoff) this.lastByKey.delete(key)
    for (const [text, at] of this.lastText) if (at < cutoff) this.lastText.delete(text)
  }

  enqueue(u: Utterance): boolean {
    const now = Date.now()
    this.pruneReservations(now)
    if (this.suspended) { this.note(u, 'dropped', 'microphone/listening owns the audio turn'); return false }
    if (!allowed(u, this.opts.verbosity())) { this.note(u, 'dropped', 'verbosity'); return false }
    const key = u.key ?? u.text
    const norm = u.text.toLowerCase().replace(/[^a-z0-9 ]/g, '').trim()
    if (u.priority !== 'user') {
      const lastK = this.lastByKey.get(key)
      if (lastK != null && now - lastK < (u.cooldownMs ?? COOLDOWN[u.priority])) { this.note(u, 'dropped', 'cooldown'); return false }
      const lastT = this.lastText.get(norm)
      if (lastT != null && now - lastT < SAME_TEXT_WINDOW) { this.note(u, 'dropped', 'duplicate'); return false }
      if (this.queue.some(q => (q.key ?? q.text) === key) || (this.current && (this.current.u.key ?? this.current.u.text) === key)) {
        this.note(u, 'dropped', 'already queued'); return false
      }
    }
    this.lastByKey.set(key, now)
    this.lastText.set(norm, now)
    const q: Queued = { ...u, at: now, seq: this.seq++ }
    if (u.priority === 'user' || u.supersedes) {
      const keep = (x: Queued) => u.priority === 'user' ? x.priority === 'user' : RANK[x.priority] >= RANK.critical
      this.queue.filter(x => !keep(x)).forEach(x => this.release(x, 'dropped', `superseded by ${u.key ?? u.priority}`))
      this.queue = this.queue.filter(keep)
    }
    this.queue.push(q)
    this.queue.sort((a, b) => RANK[b.priority] - RANK[a.priority] || a.seq - b.seq)
    while (this.queue.length > MAX_QUEUE) {
      const low = Math.min(...this.queue.map(x => RANK[x.priority]))
      const i = this.queue.findIndex(x => RANK[x.priority] === low)
      const [d] = this.queue.splice(i, 1)
      this.release(d, 'dropped', 'queue full (stale)')
    }
    if (this.current && (u.priority === 'user' || (u.priority === 'critical' && this.current.u.priority !== 'critical'))) {
      this.note(this.current.u, 'interrupted', `by ${u.priority}`)
      this.current.abort.abort()
    }
    this.pump()
    return true
  }

  private releaseReservation(q: Queued) {
    const key = q.key ?? q.text
    const norm = q.text.toLowerCase().replace(/[^a-z0-9 ]/g, '').trim()
    if (this.lastByKey.get(key) === q.at) this.lastByKey.delete(key)
    if (this.lastText.get(norm) === q.at) this.lastText.delete(norm)
  }

  private release(q: Queued, outcome: SpeechLogEntry['outcome'], reason?: string) {
    this.releaseReservation(q)
    this.note(q, outcome, reason)
  }

  /** Hard hand-off to the microphone: drop pending speech and abort the active source. */
  suspend() {
    this.suspended = true
    window.clearTimeout(this.timer)
    this.timer = undefined
    this.queue.forEach(q => this.release(q, 'dropped', 'interrupted by microphone'))
    this.queue = []
    if (this.current) {
      this.note(this.current.u, 'interrupted', 'microphone took the audio turn')
      this.current.abort.abort()
    }
  }

  /** Resume speech after recognition has stopped and the command response is ready. */
  resume() {
    this.suspended = false
    this.pump()
  }

  /** Apply All / Key / Critical / Off immediately, including already queued/current commentary. */
  setVerbosity(v: Verbosity) {
    this.queue = this.queue.filter(q => {
      if (allowed(q, v)) return true
      this.release(q, 'dropped', `verbosity changed to ${v}`)
      return false
    })
    if (this.current && !allowed(this.current.u, v)) {
      this.note(this.current.u, 'interrupted', `verbosity changed to ${v}`)
      this.current.abort.abort()
    }
    this.pump()
  }

  /** Mute / stop all output without taking ownership of the microphone. */
  clear() {
    window.clearTimeout(this.timer)
    this.timer = undefined
    this.queue.forEach(q => this.release(q, 'dropped', 'speech cleared'))
    this.queue = []
    this.current?.abort.abort()
  }

  get busy() { return this.current != null }
  get isSuspended() { return this.suspended }

  private pump() {
    window.clearTimeout(this.timer)
    this.timer = undefined
    if (this.current || this.suspended) return
    const now = Date.now()
    this.queue = this.queue.filter(q => {
      const fresh = now - q.at <= (q.ttlMs ?? TTL[q.priority])
      if (!fresh) this.release(q, 'expired')
      return fresh
    })
    const next = this.queue[0]
    if (!next) { this.opts.onChange?.(null); return }
    const wait = next.priority === 'user' || next.priority === 'critical' ? 0 : Math.max(0, this.nextFreeAt - now)
    if (wait > 0) { this.timer = window.setTimeout(() => this.pump(), wait); return }
    this.queue.shift()
    const abort = new AbortController()
    const active = { u: next, abort }
    this.current = active
    this.opts.onChange?.(next)
    this.opts.play(next, abort.signal)
      .then(() => { if (!abort.signal.aborted) this.note(next, 'spoken') })
      .catch(e => {
        this.releaseReservation(next)
        this.note(next, 'dropped', String(e?.message ?? e))
      })
      .finally(() => {
        // An interrupted sentence was not fully spoken; allow the next genuine occurrence through.
        if (abort.signal.aborted) this.releaseReservation(next)
        if (this.current === active) this.current = null
        this.nextFreeAt = Date.now() + GAP_AFTER[next.priority]
        this.pump()
      })
  }
}
