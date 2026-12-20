import { Orb } from './orb.js'
import { hazardColor } from '../../shared/params.js'
import type { Theater } from '../theater.js'

export class Hazard extends Orb {
  constructor(theater: Theater) {
    super(theater.bladeContainer, 25, hazardColor)
    theater.hazards.push(this)
  }
}
