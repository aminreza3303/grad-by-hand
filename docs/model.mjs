export const examples = [[-1,-1,0], [-1,1,1], [1,-1,1], [1,1,0]]

// Recompute the forward pass from a Python snapshot. The optional offset
// changes just the first input weight and never mutates the saved run.
export function predict(frame, x, y, offset = 0) {
  const { hidden, out } = frame
  let z = out[4]
  for (let i = 0; i < 4; i++) {
    const [a,b,c] = hidden[i]
    z += out[i] * Math.tanh((a + (i === 0 ? offset : 0))*x + b*y + c)
  }
  return 1 / (1 + Math.exp(-z))
}

export function evaluate(frame, offset = 0) {
  const pred = examples.map(([x,y]) => predict(frame,x,y,offset))
  const loss = -examples.reduce((sum,[,,t],i) =>
    sum + Math.log(t ? pred[i] : 1-pred[i]), 0) / examples.length
  return { pred, loss }
}
