import { Container, Graphics } from 'pixi.js'
import { Orb } from './orb.js'
import { agentColor, agentRadius, viewRadius } from '../../shared/params.js'

export class Agent extends Orb {
  score = 0
  constructor(parent: Container) {
    super(parent, agentRadius, agentColor)
    const viewRing = new Graphics()
    viewRing.circle(0, 0, viewRadius)
    viewRing.stroke({ width: 3, color: 'hsla(300, 100%, 73%, 0.51)' })
    this.container.addChild(viewRing)
  }
}
