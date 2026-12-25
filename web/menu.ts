import { InputDevice } from 'pixijs-input-devices'

export type Mode = 'menu' | 'play' | 'observe' // what a visitor is doing: neither, steering a harvester, or watching

// The menu covers the game. It is what a visitor sees first, and what a player or an observer sees while paused.
// It has two buttons. The first goes on with what the visitor was doing, or plays if they were doing nothing.
// The second changes to the other of playing and observing.
export class Menu {
  div = document.getElementById('menu') as HTMLDivElement
  note = document.getElementById('menuNote') as HTMLDivElement
  buttons: MenuButton[] = []
  firstButton: MenuButton
  secondButton: MenuButton
  onPlay = () => {} // the visitor asks for a harvester
  onObserve = () => {} // the visitor asks to watch
  onContinue = () => {} // a paused player or observer goes back to the game
  mode: Mode = 'menu' // what the visitor was doing when the menu opened

  constructor() {
    this.firstButton = new MenuButton(this, 'playButton', () => (this.mode === 'menu' ? this.onPlay() : this.onContinue()))
    this.secondButton = new MenuButton(this, 'observeButton', () => (this.mode === 'observe' ? this.onPlay() : this.onObserve()))
    InputDevice.onBindDown('South', () => this.step(1))
    InputDevice.onBindDown('North', () => this.step(-1))
    InputDevice.onBindDown('Select', () => this.select())
  }

  get visible(): boolean {
    return this.div.style.display !== 'none'
  }

  // show opens the menu for a visitor who was doing this
  show(mode: Mode, note = ''): void {
    this.mode = mode
    this.firstButton.div.textContent = mode === 'menu' ? 'PLAY' : 'CONTINUE'
    this.secondButton.div.textContent = mode === 'observe' ? 'PLAY' : 'OBSERVE'
    this.buttons.forEach(button => button.dim())
    this.note.textContent = note
    this.div.style.display = 'flex'
  }

  hide(): void {
    this.div.style.display = 'none'
  }

  select(): void {
    if (this.visible) (this.buttons.find(button => button.highlighted) ?? this.buttons[0]).onSelect() // the first, if none is
  }

  step(change: number): void {
    if (!this.visible) return
    const index = this.buttons.findIndex(button => button.highlighted)
    const count = this.buttons.length
    this.buttons[index < 0 ? 0 : (index + change + count) % count].highlight()
  }
}

export class MenuButton {
  div: HTMLDivElement
  menu: Menu
  highlighted = false
  onSelect: VoidFunction

  constructor(menu: Menu, divId: string, onSelect: VoidFunction) {
    this.menu = menu
    this.menu.buttons.push(this)
    this.onSelect = onSelect
    this.div = document.getElementById(divId) as HTMLDivElement
    this.div.addEventListener('mouseover', () => this.highlight())
    this.div.addEventListener('mouseout', () => this.dim())
    this.div.addEventListener('mousedown', () => {
      this.highlight()
      this.onSelect()
    })
    this.setStyle()
  }

  highlight(): void {
    this.menu.buttons.forEach(button => (button.highlighted = false))
    this.highlighted = true
    this.menu.buttons.forEach(button => button.setStyle())
  }

  dim(): void {
    this.highlighted = false
    this.setStyle()
  }

  setStyle(): void {
    this.div.style.color = this.highlighted ? 'hsl(200, 100%, 50%)' : 'hsl(200, 71%, 45%)'
    this.div.style.outlineColor = this.highlighted ? 'hsl(230, 100%, 30%)' : 'hsl(200, 71%, 45%)'
    this.div.style.backgroundColor = this.highlighted ? 'hsl(230, 100%, 30%)' : 'hsl(230, 100%, 10%)'
  }
}
