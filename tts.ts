/** Cancellable browser-side client for OMNI's offline backend TTS. */
const MAX = 40
const cache = new Map<string, AudioBuffer>()

export async function synthesize(ac: BaseAudioContext, text: string, rate: number, signal?: AbortSignal): Promise<AudioBuffer> {
  if (signal?.aborted) throw new DOMException('Speech cancelled', 'AbortError')
  const key = `${rate}|${text}`
  const hit = cache.get(key)
  if (hit) {
    cache.delete(key)
    cache.set(key, hit)
    return hit
  }

  const controller = new AbortController()
  let timedOut = false
  const abort = () => controller.abort()
  signal?.addEventListener('abort', abort, { once: true })
  const timeout = window.setTimeout(() => { timedOut = true; controller.abort() }, 10_000)
  try {
    const res = await fetch('/api/v1/ext/voice_interaction/speak', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, rate }),
      signal: controller.signal,
    })
    if (!res.ok) throw new Error(res.status === 503 ? 'TTS engine not installed on the backend' : `TTS failed (${res.status})`)
    const data: unknown = await res.json()
    if (signal?.aborted) throw new DOMException('Speech cancelled', 'AbortError')
    if (!data || typeof data !== 'object' || typeof (data as { audio_base64?: unknown }).audio_base64 !== 'string') {
      throw new Error('TTS returned an invalid audio payload')
    }
    const bytes = Uint8Array.from(atob((data as { audio_base64: string }).audio_base64), c => c.charCodeAt(0))
    const buffer = await ac.decodeAudioData(bytes.buffer)
    if (signal?.aborted) throw new DOMException('Speech cancelled', 'AbortError')
    cache.set(key, buffer)
    while (cache.size > MAX) cache.delete(cache.keys().next().value as string)
    return buffer
  } catch (error) {
    if (signal?.aborted) throw new DOMException('Speech cancelled', 'AbortError')
    if (timedOut) throw new Error('OMNI TTS request timed out after 10 seconds')
    throw error
  } finally {
    window.clearTimeout(timeout)
    signal?.removeEventListener('abort', abort)
  }
}
