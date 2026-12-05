import { Container } from 'pixi.js'
import { Orb } from './orb.js'
import { rockColor } from '../../shared/params.js'

export class Rock extends Orb {
  constructor(parent: Container) {
    super(parent, 15, rockColor)
  }
}
