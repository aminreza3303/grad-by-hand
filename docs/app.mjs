import { experimentLink, readExperiment, readPrecision } from './share.mjs?v=2'
import { checkGradient } from './gradient.mjs'
import { examples, predict, evaluate } from './model.mjs'

const el = id => document.getElementById(id)
const canvas = document.querySelector('canvas')
const ctx = canvas.getContext('2d')
const n = canvas.width
const field = ctx.createImageData(n,n)
const classes = new Uint8Array(n*n)
const signed = x => (x>0 ? '+' : '') + x.toFixed(5)

function plot(frame, offset, pred) {
  // The dark contour lies where neighboring pixels disagree on class.
  const warm = [206,78,21], cool = [24,82,169], paper = [255,246,225]
  for (let j=0; j<n; j++) {
    for (let i=0; i<n; i++) {
      const k = j*n+i
      const p = predict(frame, 3.2*(i+.5)/n-1.6, 1.6-3.2*(j+.5)/n, offset)
      classes[k] = Number(p>=.5)
      const rgb = classes[k] ? cool : warm
      const intensity = Math.pow(Math.abs(2*p-1),.7)
      const boundary = (i && classes[k]!==classes[k-1]) || (j && classes[k]!==classes[k-n])
      for (let c=0; c<3; c++) {
        field.data[4*k+c] = boundary ? 25 : paper[c]*(1-intensity)+rgb[c]*intensity
      }
      field.data[4*k+3] = 255
    }
  }
  ctx.putImageData(field,0,0)
  let svg = '<path d="M0 200H400M200 0V400" stroke="#fff" stroke-opacity=".75" stroke-dasharray="4 5"/>'
  let correct = 0
  for (const [i,[x,y,target]] of examples.entries()) {
    if (Number(pred[i]>=.5) === target) correct++
    const marker = target
      ? '<rect x="-10" y="-10" width="20" height="20" rx="3" fill="#1056ae"/>'
      : '<circle r="11" fill="#c54b16"/>'
    svg += `<g transform="translate(${200+125*x} ${200-125*y})">
      <g stroke="white" stroke-width="3">${marker}</g>
      <rect x="-32" y="18" width="64" height="24" rx="6" fill="#11293d"/>
      <text y="35" text-anchor="middle" fill="white" font-size="14" font-family="monospace">${pred[i].toFixed(3)}</text></g>`
  }
  el('labels').innerHTML = svg
  el('correct').textContent = correct + ' / 4 correct'
  canvas.setAttribute('aria-label', examples.map(([x,y],i) => '('+x+', '+y+') '+pred[i].toFixed(3)).join(', '))
}

function inspectGradient(frame, offset) {
  const k = +el('h').value
  const { analytic, numeric, error, plus, minus, terms } = checkGradient(frame, offset, 10 ** -k)
  el('analytic').textContent = analytic.toFixed(9)
  el('numeric').textContent = numeric.toFixed(9)
  el('difference').textContent = error.toExponential(2)
  el('plus').textContent = plus.toPrecision(15)
  el('minus').textContent = minus.toPrecision(15)
  el('precision').textContent = k < 4
    ? 'A large step averages over a wider section of the curve. Reduce h to estimate the local slope.'
    : k > 4
      ? 'Subtracting nearly equal losses can amplify rounding error. Compare with h = 0.0001.'
      : 'Subtract the lower-weight loss from the higher-weight loss and divide by 2h. Try a larger step, then the smallest one.'
  const scale = Math.max(...terms.map(Math.abs)) || 1
  el('terms').replaceChildren()
  terms.forEach((value,i) => {
    const [x,y] = examples[i]
    const row = document.createElement('div')
    row.className = 'term'
    const track = document.createElement('div')
    const bar = document.createElement('span')
    track.setAttribute('aria-hidden', 'true')
    bar.className = value < 0 ? 'negative' : 'positive'
    bar.style.width = (50 * Math.abs(value) / scale) + '%'
    track.append(bar)
    const contribution = document.createElement('span')
    contribution.textContent = (value > 0 ? '+' : '') + value.toPrecision(5)
    row.append('(' + x + ', ' + y + ')', track, contribution)
    el('terms').append(row)
  })
}

function start({ frames, rate }) {
  const stop = frames.length-1
  const high = Math.max(...frames.map(f=>f.loss))
  const x = i => 6 + 448*i/stop
  const y = loss => 109 - 100*loss/high
  const path = frames.map((f,i) => x(i)+','+y(f.loss)).join(' ')
  el('step').max = stop
  const feedback = el('feedback')
  const manual = el('manual')
  let revision = 0

  function render() {
    revision++
    feedback.textContent = ''
    manual.hidden = true
    const index = +el('step').value
    const offset = +el('offset').value
    const frame = frames[index]
    const { pred, loss } = evaluate(frame,offset)
    const weight = frame.hidden[0][0]
    el('position').textContent = index+' / '+stop
    el('loss').textContent = frame.loss.toFixed(5)
    el('weight').textContent = (weight+offset).toFixed(5)
    el('delta').textContent = 'Loss change '+signed(offset === 0 ? 0 : loss-frame.loss)
    el('explain').textContent = offset !== 0
      ? `The weight moved by ${signed(offset)}. The new loss is ${loss.toFixed(5)}. Training resumes from the saved weights when you change steps.`
      : index === stop
        ? 'This is the last recorded update. Change the weight to test how much the classifier depends on this neuron.'
        : `The gradient is ${signed(frame.grad)}. Subtracting ${rate} times this gradient moves the weight to ${(weight-rate*frame.grad).toFixed(5)} on the next step.`
    el('curve').innerHTML = `<path d="M6 109H454" stroke="#bbc8d4"/>
      <polygon points="6,109 ${path} 454,109" fill="#e3eefc"/>
      <polyline points="${path}" fill="none" stroke="#1458b4" stroke-width="3"/>
      <path d="M${x(index)} 4V109" stroke="#172e41" stroke-dasharray="4 4"/>
      <circle cx="${x(index)}" cy="${y(frame.loss)}" r="5.5" fill="#172e41"/>`
    el('next').disabled = index === stop
    inspectGradient(frame, offset)
    plot(frame,offset,pred)
  }
  const move = (i, offset = 0) => {
    el('step').value = i
    el('offset').value = offset
    render()
  }
  el('step').oninput = () => move(el('step').value)
  el('offset').oninput = render
  el('h').onchange = render
  el('first').onclick = () => move(0)
  el('last').onclick = () => move(stop)
  el('next').onclick = () => move(+el('step').value+1)
  el('reset').onclick = () => move(el('step').value)
  el('copy').onclick = async () => {
    const link = experimentLink(location.href, +el('step').value, +el('offset').value, +el('h').value)
    const request = ++revision
    feedback.textContent = ''
    manual.hidden = true
    try {
      await navigator.clipboard.writeText(link)
      if (request === revision) feedback.textContent = 'Experiment link copied.'
    } catch {
      if (request !== revision) return
      feedback.textContent = 'Copy the selected link below.'
      manual.value = link
      manual.hidden = false
      manual.focus()
      manual.select()
    }
  }
  function restore() {
    const { step, offset } = readExperiment(location.hash, stop)
    el('h').value = readPrecision(location.hash)
    move(step, offset)
  }
  window.addEventListener('hashchange', restore)
  restore()
  el('lab').hidden = false
}

try {
  start(await (await fetch('run.json')).json())
} catch (error) {
  el('error').textContent = 'Could not load the training run. Serve docs over HTTP and reload.'
  el('error').hidden = false
  console.error(error)
}
