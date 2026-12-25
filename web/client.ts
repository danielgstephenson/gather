import type { Application } from 'pixi.js'
import { io, type Socket } from 'socket.io-client'
import { Theater } from './theater.js'
import type { InitMessage, StarsMessage, StateMessage } from '../shared/messages.js'
import { Input } from './input.js'
import { InputDevice } from 'pixijs-input-devices'
import { dirToAction, getMagnitude, normalize } from '../shared/math.js'
import { Hud } from './hud.js'
import { Menu, type Mode } from './menu.js'

const refusals: Record<string, string> = {
  starting: 'The game is starting up. Please try again in a minute.',
}
const activeInterval = 2000 // milliseconds between the signs of life an observer sends while moving the view

export class Client {
  input = new Input()
  app: Application
  hud: Hud
  socket: Socket
  token = ''
  theater: Theater
  menu = new Menu()
  mode: Mode = 'menu' // whether this visitor is at the menu, has a harvester, or is observing
  piloted: number[] = [] // the harvesters that players steer, as the server last gave them
  zooms = { play: 0, observe: 0 } // the zoom last used in each mode, which it comes back to
  lastActive = 0 // when a sign of life was last sent, in milliseconds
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
      this.zooms = { play: 0, observe: this.theater.getFitZoom() } // an observer begins with the whole world in view
    })
    this.socket.on('stars', (message: StarsMessage) => {
      this.theater.placeStars(message.positions)
    })
    this.socket.on('state', (state: StateMessage) => {
      this.theater.receive(state)
    })
    this.socket.on('id', (id: number) => {
      this.enter('play', id)
      this.theater.setBlue([id])
      this.hud.setLabel('')
    })
    this.socket.on('observing', (full: boolean) => {
      if (this.mode !== 'observe') this.theater.camera.position = [0, 0] // from the centre, unless already observing
      this.enter('observe', null)
      this.theater.setBlue(this.piloted)
      this.hud.setLabel(full ? 'Every harvester is taken. Observing' : 'Observing')
    })
    this.socket.on('piloted', (ids: number[]) => {
      this.piloted = ids
      if (this.mode === 'observe') this.theater.setBlue(ids)
    })
    this.socket.on('refused', (reason: string) => this.menu.show('menu', refusals[reason] ?? ''))
    this.socket.on('idle', () => this.leave('You were returned to the menu after a minute inactive.'))
    this.menu.onPlay = () => this.socket.emit('play')
    this.menu.onObserve = () => this.socket.emit('observe')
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
      this.showLife() // zooming is a sign of life
    }
    this.app.ticker.add(() => {
      const state = this.theater.draw() // at every refresh of the screen, whether or not a state has just arrived
      if (state != null) this.hud.update(state)
    })
    setInterval(() => this.act(), 10)
  }

  // enter begins playing or observing: with this harvester, or with none. Each mode comes back to its own zoom
  enter(mode: 'play' | 'observe', id: number | null): void {
    if (this.mode !== 'menu') this.zooms[this.mode] = this.input.zoom
    if (this.mode !== mode) this.theater.timeline.clear() // states kept from before are of no use now
    this.mode = mode
    this.theater.setId(id)
    this.input.zoom = this.zooms[mode]
    this.input.onZoom()
    this.menu.hide()
  }

  // pause opens the menu over the game, or closes it again. A player keeps the harvester, which stands still
  pause(): void {
    if (this.mode === 'menu') return
    if (this.menu.visible) this.menu.onContinue()
    else this.menu.show(this.mode)
  }

  // leave puts a visitor who is neither playing nor observing, or no longer is, back at the menu
  leave(note = ''): void {
    if (this.mode !== 'menu') this.zooms[this.mode] = this.input.zoom
    this.mode = 'menu'
    this.menu.show('menu', note)
  }

  // showLife tells the server that an observer is still there. A player's changes of direction say as much
  showLife(): void {
    const now = performance.now()
    if (this.mode !== 'observe' || now - this.lastActive < activeInterval) return
    this.lastActive = now
    this.socket.emit('active')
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
    const steering = !this.menu.visible && getMagnitude(dir) > 0 // nothing is steered from the menu
    if (this.mode === 'observe' && steering) {
      this.theater.pan(dir, 0.01) // an observer steers the view
      this.showLife()
    }
    const action = this.mode === 'play' && steering ? dirToAction(dir) : 0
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
