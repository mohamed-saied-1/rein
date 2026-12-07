const assert = require('node:assert/strict')
const path = require('node:path')

global.window = globalThis
const moduleRoot = process.argv[2]
if (!moduleRoot) throw new Error('Pass the directory containing compiled scheduler.js and prefs.js')
const { SpeechScheduler } = require(path.join(moduleRoot, 'scheduler.js'))
const { loadPrefs, savePrefs, DEFAULT_PREFS } = require(path.join(moduleRoot, 'prefs.js'))
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))
const make = (mode, play = async () => {}) => new SpeechScheduler({ verbosity: () => mode, play })

async function main() {
  const cases = [
    ['all',      [true, true, true, true]],
    ['important',[true, true, false, false]],
    ['critical', [true, false, false, false]],
    ['off',      [false, false, false, false]],
  ]
  const levels = ['critical', 'high', 'normal', 'low']
  for (const [mode, expected] of cases) {
    const s = make(mode)
    levels.forEach((priority, i) => {
      assert.equal(s.enqueue({ text: `${mode}-${priority}`, priority }), expected[i], `${mode}/${priority}`)
    })
    assert.equal(s.enqueue({ text: `${mode}-user-reply`, priority: 'user' }), true,
      'direct command replies must remain available in every verbosity mode')
    if (mode === 'off') {
      assert.equal(s.enqueue({ text: 'automatic greeting', priority: 'user', allowWhenOff: false }), false,
        'automatic greetings must respect Off')
    }
    s.clear()
  }

  let active = 0
  let maxActive = 0
  const heard = []
  const serial = make('all', async (u, signal) => {
    active += 1
    maxActive = Math.max(maxActive, active)
    heard.push(u.text)
    await new Promise(resolve => {
      const timer = setTimeout(resolve, 12)
      signal.addEventListener('abort', () => { clearTimeout(timer); resolve() }, { once: true })
    })
    active -= 1
  })
  serial.enqueue({ text: 'reply one', priority: 'user' })
  serial.enqueue({ text: 'reply two', priority: 'user' })
  await sleep(100)
  assert.equal(maxActive, 1, 'only one audio utterance may be active at a time')
  assert.deepEqual(heard, ['reply one', 'reply two'])

  const started = []
  const urgent = make('all', async (u, signal) => {
    started.push(u.priority)
    await new Promise(resolve => signal.addEventListener('abort', resolve, { once: true }))
  })
  urgent.enqueue({ text: 'routine', priority: 'normal' })
  await sleep(5)
  urgent.enqueue({ text: 'safety alert', priority: 'critical' })
  await sleep(30)
  assert(started.includes('critical'), 'critical alert must interrupt routine commentary')
  assert(urgent.log.some(entry => entry.outcome === 'interrupted'), 'interruption must be visible in speech log')
  urgent.clear()

  const criticalOverHigh = make('important', async (u, signal) => {
    started.push(u.priority)
    await new Promise(resolve => signal.addEventListener('abort', resolve, { once: true }))
  })
  criticalOverHigh.enqueue({ text: 'delivery commentary', priority: 'high' })
  await sleep(5)
  criticalOverHigh.enqueue({ text: 'collision safety alert', priority: 'critical' })
  await sleep(25)
  assert(criticalOverHigh.log.some(entry => entry.text === 'delivery commentary' && entry.outcome === 'interrupted'),
    'critical safety alerts must interrupt high-priority narration too')
  criticalOverHigh.clear()

  // Preference storage must tolerate corrupted or out-of-range browser values.
  let stored = JSON.stringify({ enabled: 'yes', volume: 4, rate: 999, verbosity: 'unknown' })
  global.localStorage = {
    getItem: key => key === 'omnistock.voice.v1' ? stored : null,
    setItem: (key, value) => { if (key === 'omnistock.voice.v1') stored = value },
  }
  const recovered = loadPrefs()
  assert.equal(recovered.enabled, DEFAULT_PREFS.enabled)
  assert.equal(recovered.volume, 1)
  assert.equal(recovered.rate, 210)
  assert.equal(recovered.verbosity, DEFAULT_PREFS.verbosity)
  savePrefs({ ...recovered, verbosity: 'critical' })
  assert.equal(loadPrefs().verbosity, 'critical')

  // A live verbosity change must abort current commentary and purge disallowed queued items.
  const live = make('all', async (_u, signal) => new Promise(resolve => signal.addEventListener('abort', resolve, { once: true })))
  live.enqueue({ text: 'currently speaking progress', priority: 'normal' })
  await sleep(5)
  live.enqueue({ text: 'queued routine progress', priority: 'low' })
  live.setVerbosity('critical')
  await sleep(25)
  assert(live.log.some(entry => entry.text === 'currently speaking progress' && entry.outcome === 'interrupted'),
    'changing to Critical must stop an already playing non-critical message')
  assert(live.log.some(entry => entry.text === 'queued routine progress' && entry.outcome === 'dropped'),
    'changing verbosity must remove disallowed queued messages')
  live.clear()
  const greeting = make('all', async (_u, signal) => new Promise(resolve => signal.addEventListener('abort', resolve, { once: true })))
  greeting.enqueue({ text: 'automatic greeting', priority: 'user', allowWhenOff: false })
  await sleep(5)
  greeting.setVerbosity('off')
  await sleep(15)
  assert(greeting.log.some(entry => entry.text === 'automatic greeting' && entry.outcome === 'interrupted'),
    'changing to Off must stop an automatic greeting while preserving direct user replies')
  greeting.clear()

  const mic = make('all', async (_u, signal) => new Promise(resolve => signal.addEventListener('abort', resolve, { once: true })))
  mic.suspend()
  assert.equal(mic.enqueue({ text: 'narration while mic open', priority: 'high' }), false)
  mic.resume()
  assert.equal(mic.enqueue({ text: 'reply after mic closes', priority: 'user' }), true)
  await sleep(10)
  mic.clear()

  console.log('OMNI scheduler runtime: PASS — four verbosity modes, automatic-greeting suppression, live preference changes, defensive storage, serial playback, critical-over-high interruption, mic suspension and direct replies')
}

main().catch(error => { console.error(error); process.exitCode = 1 })
