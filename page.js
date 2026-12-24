// The two outer colors converge on the model in the middle of the illustration.
const waves = document.querySelector('.waves g')
for (let i = -12; i <= 12; i++) {
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path')
  path.setAttribute('d', `M-10 ${80+i*5}
    C 80 ${10-i*2}, 160 ${170+i}, 265 ${88+i*1.8}
    S 408 ${25-i*3}, 540 82
    C 675 ${156+i*3}, 735 ${50-i*3}, 815 ${70-i*2}
    S 966 ${163+i*3}, 1090 ${50+i*4}`)
  waves.append(path)
}

for (const group of document.querySelectorAll('.switches')) {
  const buttons = group.querySelectorAll('button')
  for (const button of buttons) {
    button.addEventListener('click', () => {
      for (const option of buttons) {
        const selected = option === button
        option.setAttribute('aria-pressed', String(selected))
        document.getElementById(option.getAttribute('aria-controls')).hidden = !selected
      }
    })
  }
}

const copy = document.querySelector('#copy')
const label = copy.querySelector('span')
let reset
copy.addEventListener('click', async () => {
  const citation = document.querySelector('#citation code')
  try {
    await navigator.clipboard.writeText(citation.textContent)
    label.textContent = 'Copied!'
  } catch {
    const selection = window.getSelection()
    selection.selectAllChildren(citation)
    label.textContent = document.execCommand('copy') ? 'Copied!' : 'Select & copy'
  }
  clearTimeout(reset)
  reset = setTimeout(() => { label.textContent = 'Copy BibTeX' }, 2200)
})
