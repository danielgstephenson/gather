import { Orb } from './orb.js'
import type { Theater } from '../theater.js'
import type { OrbInfo } from '../../shared/messages.js'
import { attackerBladeColor, harvesterBladeColor } from '../../shared/params.js'

export class Blade extends Orb {
  constructor(theater: Theater) {
    super(theater.bladeContainer, 10, 'black')
    theater.blades.push(this)
  }

  override setup(info: OrbInfo) {
    this.setRadius(info.radius)
    if (info.goal === 'harvest') this.color = harvesterBladeColor
    if (info.goal === 'attack') this.color = attackerBladeColor
    this.setColor(this.color)
  }
}
