import test from 'node:test'
import assert from 'node:assert/strict'
import { experimentLink, readExperiment, readPrecision } from '../docs/share.mjs'

const page = 'https://example.org/grad-by-hand/'

test('round-trips the first and last steps and every weight slider tick', () => {
  for (const step of [0, 75, 200]) {
    for (let tick = -300; tick <= 300; tick++) {
      const offset = tick / 100
      const url = new URL(experimentLink(page, step, offset))
      assert.deepEqual(readExperiment(url.hash, 200), { step, offset })
    }
  }
})

test('drops credentials, queries and old fragment data, including after resetting the weight', () => {
  const href = 'https://user:pass@example.org/grad-by-hand/?campaign=demo#step=9&offset=2&email=test'
  assert.equal(experimentLink(href, 200, 3), page + '#step=200&offset=3')
  assert.equal(experimentLink(href, 200, 0), page + '#step=200')
  assert.deepEqual(readExperiment('#step=200', 200), { step: 200, offset: 0 })
})

test('a missing experiment opens the original view or the last available step of a short run', () => {
  assert.deepEqual(readExperiment('', 200), { step: 75, offset: 0 })
  assert.deepEqual(readExperiment('#unrelated', 30), { step: 30, offset: 0 })
})

test('rejects invalid or ambiguous fields independently', () => {
  for (const step of ['-1', '201', '2.5', '1e2', 'Infinity', '', '4&step=2', '%FF']) {
    assert.deepEqual(readExperiment('#step=' + step + '&offset=-0.01', 200), { step: 75, offset: -0.01 })
  }
  for (const offset of ['-3.01', '3.01', '0.001', '1e-1', 'NaN', '1&offset=2', '%ZZ']) {
    assert.deepEqual(readExperiment('#step=0&offset=' + offset, 200), { step: 0, offset: 0 })
  }
})

test('the gradient check shares only supported step sizes and accepts old links', () => {
  for (const k of [0, 2, 4, 8, 12]) {
    const link = new URL(experimentLink(page, 200, 3, k))
    assert.equal(readPrecision(link.hash), k)
    assert.deepEqual(readExperiment(link.hash, 200), { step: 200, offset: 3 })
  }
  for (const hash of ['', '#step=0', '#k=-1', '#k=8&k=2', '#k=00', '#k=1e2']) {
    assert.equal(readPrecision(hash), 4)
  }
})
