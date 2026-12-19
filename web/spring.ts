import { Sprite, Texture, type ColorSource } from 'pixi.js'
import type { Theater } from './theater.js'

export class Spring {
  sprite: Sprite

  constructor(theater: Theater) {
    this.sprite = new Sprite(Texture.WHITE)
    this.sprite.anchor.set(0, 0.5)
    this.sprite.height = 2
    theater.springContainer.addChild(this.sprite)
    theater.springs.push(this)
  }

  setEnds(x1: number, y1: number, x2: number, y2: number): void {
    this.sprite.position.set(x1, y1)
    this.sprite.width = Math.hypot(x2 - x1, y2 - y1)
    this.sprite.rotation = Math.atan2(y2 - y1, x2 - x1)
  }

  setColor(color: ColorSource): void {
    this.sprite.tint = color
  }
}
