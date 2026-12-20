import { Container, type ColorSource, type Sprite } from 'pixi.js'
import { makeCircleSprite, textureRadius } from '../texture/circleTexture.js'
import type { OrbInfo } from '../../shared/messages.js'

export class Orb {
  parent: Container
  container: Container
  sprite: Sprite
  color: ColorSource
  id: number | null = null

  constructor(parent: Container, radius: number, color: ColorSource, makeSprite = makeCircleSprite) {
    this.parent = parent
    this.container = new Container()
    this.parent.addChild(this.container)
    this.sprite = makeSprite(radius, color)
    this.color = color
    this.container.addChild(this.sprite)
  }

  setup(info: OrbInfo) {
    this.setRadius(info.radius)
  }

  setRadius(radius: number): void {
    this.sprite.scale.set(radius / textureRadius)
  }

  setColor(color: ColorSource): void {
    this.sprite.tint = color
  }

  setPosition(x: number, y: number): void {
    this.container.position.set(x, y)
  }
}
