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

// The select stores k in h = 10^(-k). Existing links use k = 4.
export function readPrecision(hash) {
  const values = new URLSearchParams(hash.replace(/^#/, '')).getAll('k')
  return values.length === 1 && /^(0|2|4|8|12)$/.test(values[0]) ? Number(values[0]) : 4
}

export function experimentLink(href, step, offset, k = 4) {
  // Start with just the public page address. Discard tracking and sign-in data.
  const { origin, pathname } = new URL(href)
  const params = new URLSearchParams({ step: String(step) })
  if (offset !== 0) params.set('offset', String(offset))
  if (k !== 4) params.set('k', String(k))
  return origin + pathname + '#' + params
}
