import { Sprite } from 'pixi.js'
import { Orb } from './orb.js'
import { starColor, starRadius } from '../../shared/params.js'
import { makeStarSprite } from '../texture/starTexture.js'
import { makeCircleSprite, textureRadius } from '../texture/circleTexture.js'
import type { Theater } from '../theater.js'
import type { OrbInfo } from '../../shared/messages.js'

export class Star extends Orb {
  charge = 1
  seed: Sprite

  constructor(theater: Theater) {
    super(theater.starContainer, starRadius, starColor, makeStarSprite)
    theater.stars.push(this)
    this.seed = makeCircleSprite(0.45 * starRadius, starColor)
    this.container.addChild(this.seed)
  }

  override setup(_info: OrbInfo) {}

  update(): void {
    this.seed.scale.set((0.45 * starRadius * this.charge) / textureRadius)
    this.sprite.alpha = this.charge >= 1 ? 1 : 0.1
  }
}
