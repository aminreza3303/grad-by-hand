import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { evaluate } from '../docs/model.mjs'

const { frames, rate } = JSON.parse(readFileSync('docs/run.json'))
const epsilon = 1e-5
const close = (x,y,limit=1e-12) => assert.ok(Math.abs(x-y)<limit, x+' vs '+y)
for (const [i,frame] of frames.entries()) {
  const { pred, loss } = evaluate(frame)
  close(loss,frame.loss)
  pred.forEach((p,j) => close(p,frame.pred[j]))
  const slope = (evaluate(frame,epsilon).loss-evaluate(frame,-epsilon).loss)/(2*epsilon)
  close(slope,frame.grad,1e-8)
  if (i+1 < frames.length) close(frame.hidden[0][0]-rate*frame.grad,frames[i+1].hidden[0][0])
}
console.log(frames.length+' frames match Python. First-weight derivatives and updates verified.')

// Reproduce the slider experiment from the README and verify that resetting
// the offset restores the original predictions without changing the snapshot.
const trained = frames.at(-1)
const saved = structuredClone(trained)
const shifted = evaluate(trained, 3)
close(shifted.loss - saved.loss, 0.9524123981, 1e-8)
assert.deepEqual(shifted.pred.map(p => Number(p >= 0.5)), [1, 1, 0, 0])
assert.deepEqual(trained, saved)
evaluate(trained, 0).pred.forEach((p, i) => close(p, saved.pred[i]))
console.log('Trained-model slider and reset verified.')
