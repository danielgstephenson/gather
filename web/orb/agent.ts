import { Orb } from './orb.js'
import type { Theater } from '../theater.js'
import type { OrbInfo } from '../../shared/messages.js'
import { attackerColor, harvesterColor } from '../../shared/params.js'

export class Agent extends Orb {
  score: number
  goal = 'none'

  constructor(theater: Theater) {
    super(theater.agentContainer, 15, 'black')
    theater.agents.push(this)
    this.score = 0
    // const viewRing = new Graphics()
    // viewRing.circle(0, 0, viewRadius)
    // viewRing.stroke({ width: 1, color: 'hsla(300, 100%, 73%, 0.51)' })
    // this.container.addChild(viewRing)
  }

  override setup(info: OrbInfo) {
    this.setRadius(info.radius)
    this.goal = info.goal ?? 'none'
    if (this.goal === 'harvest') this.color = harvesterColor
    if (this.goal === 'attack') this.color = attackerColor
    this.setColor(this.color)
  }
}
