import { Application, Assets } from 'pixi.js'
import { hudColor, rockColor } from '../shared/params.js'
import { initCircleTexture } from './texture/circleTexture.js'
import { Client } from './client.js'
import { initStarTexture } from './texture/starTexture.js'

await Assets.load({ src: '/Lekton-Bold.ttf', data: { family: 'Lekton-Bold', weights: ['bold'] } })

const theaterDiv = document.getElementById('theater') as HTMLDivElement
const app = new Application()
await app.init({
  width: 1000,
  height: 1000,
  backgroundAlpha: 1,
  backgroundColor: rockColor,
  resizeTo: theaterDiv,
  antialias: true,
})
theaterDiv.appendChild(app.canvas)
initCircleTexture(app.renderer)
initStarTexture(app.renderer)

const cornerLabels = document.querySelectorAll<HTMLDivElement>('.cornerLabel')
cornerLabels.forEach(cornerLabel => {
  cornerLabel.style.color = hudColor
})

void new Client(app)
