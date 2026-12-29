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
