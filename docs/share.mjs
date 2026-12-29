// Keep the experiment in the fragment so it stays out of HTTP requests.
export function readExperiment(hash, lastStep) {
  const params = new URLSearchParams(hash.replace(/^#/, ''))
  const steps = params.getAll('step')
  const offsets = params.getAll('offset')
  const step = steps.length === 1 && /^(0|[1-9]\d*)$/.test(steps[0]) ? Number(steps[0]) : NaN
  const offset = offsets.length === 1 && /^-?[0-3](\.\d{1,2})?$/.test(offsets[0])
    ? Number(offsets[0]) : 0
  return {
    step: step <= lastStep ? step : Math.min(75, lastStep),
    offset: Math.abs(offset) <= 3 ? offset || 0 : 0,
  }
}

export function experimentLink(href, step, offset) {
  // Start with just the public page address. Discard tracking and sign-in data.
  const { origin, pathname } = new URL(href)
  const params = new URLSearchParams({ step: String(step) })
  if (offset !== 0) params.set('offset', String(offset))
  return origin + pathname + '#' + params
}
