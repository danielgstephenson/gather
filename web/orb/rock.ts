import { Orb } from './orb.js'
import { rockColor } from '../../shared/params.js'
import type { Theater } from '../theater.js'

export class Rock extends Orb {
  constructor(theater: Theater) {
    super(theater.rockContainer, 15, rockColor)
    theater.rocks.push(this)
  }
}
