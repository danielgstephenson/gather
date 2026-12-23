import type { Application } from 'pixi.js'
import { io, type Socket } from 'socket.io-client'
import { Theater } from './theater.js'
import type { InitMessage, StarsMessage, StateMessage } from '../shared/messages.js'
import { Input } from './input.js'
import { InputDevice } from 'pixijs-input-devices'
import { dirToAction, getMagnitude, normalize } from '../shared/math.js'
import { Hud } from './hud.js'

export class Client {
  input = new Input()
  app: Application
  hud: Hud
  socket: Socket
  token = ''
  theater: Theater
  action = 0

  constructor(app: Application) {
    this.app = app
    this.socket = io()
    this.socket.on('connect', () => {
      console.log('connected', this.socket.id)
      this.action = 0
    })
    this.socket.on('init', (message: InitMessage) => {
      this.theater.build(message)
      this.hud.build()
    })
    this.socket.on('stars', (message: StarsMessage) => {
      this.theater.placeStars(message.positions)
    })
    this.socket.on('state', (state: StateMessage) => {
      this.theater.receive(state)
    })
    this.socket.on('id', (id: number) => {
      this.theater.setId(id)
    })
    this.socket.on('token', (token: string) => this.checkToken(token))
    this.theater = new Theater(app)
    this.hud = new Hud(this)
    this.input.onZoom = () => {
      this.theater.camera.zoom = this.input.zoom
      this.theater.layout()
    }
    this.app.ticker.add(() => {
      const state = this.theater.draw() // at every refresh of the screen, whether or not a state has just arrived
      if (state != null) this.hud.update(state)
    })
    setInterval(() => this.act(), 10)
  }

  act(): void {
    let x = 0
    let y = 0
    for (const device of InputDevice.devices) {
      if (device.bindDown('North')) y -= 1
      if (device.bindDown('South')) y += 1
      if (device.bindDown('East')) x += 1
      if (device.bindDown('West')) x -= 1
      if (device.bindDown('ZoomIn')) {
        this.input.zoom += 0.1
        this.input.onZoom()
      }
      if (device.bindDown('ZoomOut')) {
        this.input.zoom -= 0.1
        this.input.onZoom()
      }
    }
    let dir = normalize([x, y])
    if (this.input.mouseButtons.get(0)) dir = normalize(this.input.mousePosition)
    if (getMagnitude(this.input.joystick.value) > 0.2) dir = this.input.joystick.value
    const action = dirToAction(dir)
    if (action !== this.action) {
      this.action = action
      this.socket.emit('action', this.action)
    }
  }

  checkToken(token: string): void {
    if (this.token === '') {
      this.token = token
      return
    }
    if (token !== this.token) {
      location.reload()
    }
  }
}
