import { Container } from 'pixi.js'
import { Orb } from './orb.js'
import { bladeColor, bladeRadius } from '../../shared/params.js'

export class Blade extends Orb {
  constructor(parent: Container) {
    super(parent, bladeRadius, bladeColor)
  }
}
