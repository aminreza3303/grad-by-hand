import { evaluate, examples } from './model.mjs'

export function checkGradient(frame, offset = 0, h = 1e-4) {
  if (!Number.isFinite(offset)) throw new RangeError('Offset must be finite.')
  if (!Number.isFinite(h) || h <= 0) throw new RangeError('h must be finite and positive.')

  const { pred } = evaluate(frame, offset)
  const [weight, other, bias] = frame.hidden[0]
  const terms = examples.map(([x, y, target], i) => {
    const activation = Math.tanh((weight + offset) * x + other * y + bias)
    // Sigmoid cross-entropy gives p - target. Follow the output weight,
    // the tanh derivative, then the input x. Average over the whole batch.
    return (pred[i] - target) * frame.out[0] * (1 - activation ** 2) * x / examples.length
  })
  const analytic = terms.reduce((sum, term) => sum + term, 0)
  const plus = evaluate(frame, offset + h).loss
  const minus = evaluate(frame, offset - h).loss
  const numeric = (plus - minus) / (2 * h)
  return { analytic, numeric, error: Math.abs(analytic - numeric), plus, minus, terms }
}
