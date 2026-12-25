import { KeyboardDevice, GamepadDevice, InputDevice, UINavigation, registerPixiJSNavigationMixin, type GamepadCode } from 'pixijs-input-devices'
import { Container, isMobile, Ticker } from 'pixi.js'
import { Joystick } from './joystick.js'
import { clamp } from '../shared/math.js'

// window.addEventListener('keydown', event => {
//   const keyCode = event.code
//   console.log(`Code: ${keyCode}`)
// })

export type InGameBind = 'North' | 'South' | 'East' | 'West' | 'ZoomIn' | 'ZoomOut' | 'Pause' | 'Select'

declare module 'pixijs-input-devices' {
  interface BindValues {
    inGame: InGameBind | 'Continue'
  }
}

KeyboardDevice.configureBinds({
  North: ['KeyW', 'ArrowUp'],
  South: ['KeyS', 'ArrowDown'],
  East: ['KeyD', 'ArrowRight'],
  West: ['KeyA', 'ArrowLeft'],
  ZoomIn: ['Equal'],
  ZoomOut: ['Minus'],
  Pause: ['Escape'],
  Select: ['Enter', 'Space'],
})

const gamepadContinueCodes: GamepadCode[] = [
  'Face1',
  'Face2',
  'Face3',
  'Face4',
  'Back',
  'Start',
  'LeftStickClick',
  'RightStickClick',
  'DpadUp',
  'DpadDown',
  'DpadLeft',
  'DpadRight',
]

const gamepadSelectCodes: GamepadCode[] = ['Face1', 'Face2', 'Face3', 'Face4']

GamepadDevice.configureDefaultBinds({
  North: ['LeftStickUp', 'RightStickUp', 'DpadUp'],
  South: ['LeftStickDown', 'RightStickDown', 'DpadDown'],
  East: ['LeftStickRight', 'RightStickRight', 'DpadRight'],
  West: ['LeftStickLeft', 'RightStickLeft', 'DpadLeft'],
  ZoomIn: ['RightShoulder', 'RightTrigger'],
  ZoomOut: ['LeftShoulder', 'LeftTrigger'],
  Pause: ['Start'],
  Continue: gamepadContinueCodes,
  Select: gamepadSelectCodes,
})

Ticker.shared.add(() => InputDevice.update())

registerPixiJSNavigationMixin(Container)

if (!isMobile.any) {
  UINavigation.options.events.press = ['mousedown']
  UINavigation.options.events.release = ['mouseup', 'click']
  UINavigation.options.events.focus = ['mouseover']
  UINavigation.options.events.blur = ['mouseout']
}

export class Input {
  theaterDiv = document.getElementById('theater') as HTMLDivElement
  joystick: Joystick = new Joystick()
  mousePosition: number[] = [0, 0]
  mouseButtons = new Map<number, boolean>()
  followMouse = false
  pinch: number | null = null // the distance between two fingers when they were last seen, or null with fewer than two
  pinched = false // whether two fingers have touched since all were last lifted. Until they are, no touch steers
  maxZoom = 20
  minZoom = -30 // -8
  zoom = 0
  onZoom = () => {}

  constructor() {
    window.addEventListener('wheel', (event: WheelEvent) => this.onwheel(event))
    window.addEventListener('mousemove', (event: MouseEvent) => this.onmousemove(event))
    window.addEventListener('mousedown', (event: MouseEvent) => this.onmousedown(event))
    window.addEventListener('mouseup', (event: MouseEvent) => this.onmouseup(event))
    this.theaterDiv.addEventListener('touchmove', (event: TouchEvent) => this.ontouchmove(event), { passive: false })
    this.theaterDiv.addEventListener('touchstart', (event: TouchEvent) => this.ontouchstart(event), { passive: false })
    this.theaterDiv.addEventListener('touchend', (event: TouchEvent) => this.ontouchend(event))
    this.theaterDiv.addEventListener('touchcancel', (event: TouchEvent) => this.ontouchend(event))
    window.addEventListener('contextmenu', event => event.preventDefault())
  }

  onwheel(event: WheelEvent): void {
    const change = -0.005 * event.deltaY
    this.zoom = clamp(this.minZoom, this.maxZoom, this.zoom + change)
    this.onZoom()
  }

  setMousePosition(clientX: number, clientY: number): void {
    const rect = this.theaterDiv.getBoundingClientRect()
    this.mousePosition[0] = clientX - (rect.left + 0.5 * rect.width)
    this.mousePosition[1] = clientY - (rect.top + 0.5 * rect.height)
  }

  onmousemove(event: MouseEvent): void {
    this.setMousePosition(event.clientX, event.clientY)
  }

  onmousedown(event: MouseEvent): void {
    this.mouseButtons.set(event.button, true)
    this.setMousePosition(event.clientX, event.clientY)
  }

  onmouseup(event: MouseEvent): void {
    this.mouseButtons.set(event.button, false)
    this.followMouse = !this.followMouse
  }

  // One finger steers toward where it is. Two fingers zoom: the view grows as they part and shrinks as they close.
  // Once two have touched, no finger steers until all are lifted, so that ending a pinch does not send the player off.
  ontouch(event: TouchEvent): void {
    event.preventDefault() // the page itself is neither scrolled nor zoomed
    const touches = event.touches
    if (touches.length === 0) this.pinched = false
    if (touches.length >= 2) {
      const spread = Math.hypot(touches[0].clientX - touches[1].clientX, touches[0].clientY - touches[1].clientY)
      if (this.pinch != null && this.pinch > 0 && spread > 0) {
        const change = 10 * Math.log(spread / this.pinch) // the view's scale is exp(0.1 * zoom), so it follows the fingers
        this.zoom = clamp(this.minZoom, this.maxZoom, this.zoom + change)
        this.onZoom()
      }
      this.pinch = spread
      this.pinched = true
    } else {
      this.pinch = null
    }
    const steering = touches.length === 1 && !this.pinched
    this.mouseButtons.set(0, steering)
    if (steering) this.setMousePosition(touches[0].clientX, touches[0].clientY)
  }

  ontouchmove(event: TouchEvent): void {
    this.ontouch(event)
  }

  ontouchstart(event: TouchEvent): void {
    this.ontouch(event)
  }

  ontouchend(event: TouchEvent): void {
    this.ontouch(event)
  }

  isMouseButtonDown(button: number): boolean {
    return this.mouseButtons.get(button) ?? false
  }
}
