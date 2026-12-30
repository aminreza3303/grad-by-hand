import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { checkGradient } from '../docs/gradient.mjs'
import { evaluate, examples, predict } from '../docs/model.mjs'

const { frames } = JSON.parse(readFileSync(new URL('../docs/run.json', import.meta.url), 'utf8'))
const close = (a, b, tol) => assert.ok(Math.abs(a - b) < tol, a + ' vs ' + b)

test('the four signed terms reproduce every saved Python gradient', () => {
  assert.equal(frames.length, 201)
  for (const frame of frames) {
    const { analytic, terms, numeric, error } = checkGradient(frame)
    assert.equal(terms.length, 4)
    assert.equal(terms.reduce((a, b) => a + b, 0), analytic)
    close(analytic, frame.grad, 1e-12)
    close(numeric, analytic, 1e-8)
    assert.equal(error, Math.abs(analytic - numeric))
  }
})

test('each term matches its own example loss derivative divided by four', () => {
  const h = 1e-5
  for (const frame of [frames[0], frames[75], frames.at(-1)]) {
    for (const offset of [-3, 0, 0.41, 3]) {
      const { terms } = checkGradient(frame, offset, h)
      examples.forEach(([x, y, target], i) => {
        function loss(delta) {
          const p = predict(frame, x, y, offset + delta)
          return -Math.log(target ? p : 1 - p)
        }
        close(terms[i], (loss(h) - loss(-h)) / (2 * h) / 4, 1e-8)
      })
    }
  }
})

test('offset and step size control the central difference without modifying the snapshot', () => {
  const frame = frames.at(-1)
  const saved = structuredClone(frame)
  const offset = 3
  const h = 0.01
  const result = checkGradient(frame, offset, h)
  assert.notEqual(result.analytic, frame.grad)
  assert.equal(result.plus, evaluate(frame, offset + h).loss)
  assert.equal(result.minus, evaluate(frame, offset - h).loss)
  assert.equal(result.numeric, (result.plus - result.minus) / (2 * h))
  assert.deepEqual(checkGradient(frame), checkGradient(frame, 0, 1e-4))
  assert.deepEqual(frame, saved)
})

test('invalid finite difference steps and offsets are rejected before evaluation', () => {
  for (const h of [0, -0.01, NaN, Infinity, -Infinity, '0.1', null, true]) {
    assert.throws(() => checkGradient(frames[0], 0, h), /h must be finite and positive/)
  }
  for (const offset of [NaN, Infinity, '0', null]) {
    assert.throws(() => checkGradient(frames[0], offset), /Offset must be finite/)
  }
})
