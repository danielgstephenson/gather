import { Container } from 'pixi.js'
import { Orb } from './orb.js'
import { starColor, starRadius } from '../../shared/params.js'
import { makeStarSprite } from '../texture/starTexture.js'

export class Star extends Orb {
  charge = 1

  constructor(parent: Container) {
    super(parent, starRadius, starColor, makeStarSprite)
  }
}
