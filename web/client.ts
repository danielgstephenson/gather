import type { Application } from 'pixi.js'
import { io, type Socket } from 'socket.io-client'
import { Theater } from './theater.js'
import type { InitMessage, StarsMessage, StateMessage } from '../shared/messages.js'
import { Input } from './input.js'
import { InputDevice } from 'pixijs-input-devices'
import { dirToAction, getMagnitude, normalize } from '../shared/math.js'
import { Hud } from './hud.js'
import { Menu } from './menu.js'

const refusals: Record<string, string> = {
  full: 'Every harvester is taken. Please try again soon.',
  starting: 'The game is starting up. Please try again in a minute.',
}

export class Client {
  input = new Input()
  app: Application
  hud: Hud
  socket: Socket
  token = ''
  theater: Theater
  menu = new Menu()
  playing = false // whether this visitor has a harvester
  action = 0

  constructor(app: Application) {
    this.app = app
    this.socket = io()
    this.socket.on('connect', () => {
      console.log('connected', this.socket.id)
      this.action = 0
      this.leave() // a new connection has no harvester, whatever the last one had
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
      this.theater.timeline.clear() // the states kept from an earlier game are of no use to this one
      this.theater.setId(id)
      this.playing = true
      this.menu.hide()
    })
    this.socket.on('refused', (reason: string) => this.menu.show(false, refusals[reason] ?? ''))
    this.socket.on('idle', () => this.leave('You were returned to the menu after a minute inactive.'))
    this.menu.onPlay = () => this.socket.emit('play')
    this.menu.onContinue = () => {
      this.socket.emit('active') // coming back from the menu counts as a sign of life
      this.menu.hide()
    }
    InputDevice.onBindDown('Pause', () => this.pause())
    const pauseButton = document.getElementById('pauseButton') as HTMLDivElement
    for (const name of ['mousedown', 'touchstart'] as const) {
      pauseButton.addEventListener(name, event => {
        event.stopPropagation() // a press here is not a press on the world, and steers nothing
        event.preventDefault() // nor is it followed by a second, made-up press
        this.pause()
      })
    }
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

  // pause opens the menu over the game, or closes it again. The player keeps the harvester, which stands still
  pause(): void {
    if (!this.playing) return
    if (this.menu.visible) this.menu.onContinue()
    else this.menu.show(true)
  }

  // leave puts a visitor who has no harvester, or no longer has one, back at the menu
  leave(note = ''): void {
    this.playing = false
    this.menu.show(false, note)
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
    const action = this.menu.visible ? 0 : dirToAction(dir) // nothing is steered from the menu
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
