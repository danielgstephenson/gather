import { Orb } from './orb.js'
import { rockColor } from '../../shared/params.js'
import type { Theater } from '../theater.js'
import type { OrbInfo } from '../../shared/messages.js'

export class Rock extends Orb {
  constructor(theater: Theater) {
    super(theater.rockContainer, 15, rockColor)
    theater.rocks.push(this)
  }

  override setup(info: OrbInfo) {
    this.setRadius(info.radius)
  }
}
