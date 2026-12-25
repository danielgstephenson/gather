import { Application, Container, Graphics } from 'pixi.js'
import { Orb } from './orb/orb.js'
import { agentCount, rockCount, selfBladeColor, selfColor, starCount } from '../shared/params.js'
import { Spring } from './spring.js'
import { range } from '../shared/math.js'
import { type InitMessage, type Position, type StateMessage } from '../shared/messages.js'
import { Star } from './orb/star.js'
import { Rock } from './orb/rock.js'
import { Agent } from './orb/agent.js'
import { Blade } from './orb/blade.js'
import { Timeline } from './timeline.js'

const leap = 100 // an orb that moves further than this between two states has respawned, and is not slid there
export type Camera = {
  position: Position
  zoom: number
}

export class Theater extends Container {
  div = document.getElementById('theater') as HTMLDivElement
  app: Application
  rockContainer = new Container()
  starContainer = new Container()
  springContainer = new Container()
  agentContainer = new Container()
  bladeContainer = new Container()
  boundary: Graphics
  rocks: Rock[] = []
  stars: Star[] = []
  agents: Agent[] = []
  blades: Blade[] = []
  springs: Spring[] = []
  orbs: Orb[] = []
  movers: Orb[] = []
  links: [number, number][] = []
  id: number | null = null // the harvester this visitor steers, or null for an observer
  blue: number[] = [] // the agents drawn in blue: the visitor's own when playing, every piloted one when observing
  worldRadius = 0
  timeline = new Timeline()
  camera = {
    position: [0, 0],
    zoom: 0,
  }

  constructor(app: Application) {
    super()
    this.app = app
    this.app.stage.addChild(this)
    this.visible = false
    this.boundary = new Graphics()
    this.addChild(this.boundary)
    this.addChild(this.rockContainer)
    this.addChild(this.starContainer)
    this.addChild(this.springContainer)
    this.addChild(this.agentContainer)
    this.addChild(this.bladeContainer)
    range(rockCount).forEach(_ => new Rock(this))
    range(starCount).forEach(_ => new Star(this))
    range(agentCount).forEach(_ => {
      void new Agent(this)
      void new Blade(this)
      void new Spring(this)
    })
    this.app.renderer.on('resize', () => this.layout())
    this.layout()
  }

  build(message: InitMessage): void {
    const unused = {
      rock: [...this.rocks],
      star: [...this.stars],
      agent: [...this.agents],
      blade: [...this.blades],
    }
    this.orbs = []
    this.links = []
    this.worldRadius = message.world_radius
    this.boundary.clear().circle(0, 0, message.world_radius).fill('black')
    message.orbs.forEach((orbInfo, i) => {
      const orb = unused[orbInfo.role].shift()
      if (orb == null) throw new Error(`init has more ${orbInfo.role} orbs than the theater built`)
      orb.id = i
      orb.setup(orbInfo)
      this.orbs.push(orb)
      if (orbInfo.owner != null) this.links.push([orbInfo.owner, i])
    })
    this.movers = this.orbs.filter(orb => !(orb instanceof Star))
    this.timeline.clear()
    this.visible = true
  }

  placeStars(positions: Position[]): void {
    positions.forEach(([x, y], i) => this.stars[i]?.setPosition(x, y))
  }

  receive(state: StateMessage): void {
    this.timeline.receive(state, performance.now())
  }

  // draw shows the world as it was a short time ago, and gives the state its scores and charges are from
  draw(): StateMessage | null {
    const moment = this.timeline.sample(performance.now())
    if (moment == null) return null
    const { before, after, share } = moment
    before.charges.forEach((charge, i) => (this.stars[i].charge = charge))
    before.scores.forEach((score, i) => (this.agents[i].score = score))
    before.positions.forEach(([x, y], i) => {
      const [dx, dy] = [after.positions[i][0] - x, after.positions[i][1] - y]
      const slide = Math.hypot(dx, dy) < leap ? share : 0 // an orb that respawned stays put until its new state
      this.movers[i]?.setPosition(x + slide * dx, y + slide * dy)
    })
    this.stars.forEach(star => star.update())
    this.links.forEach(([owner, blade], k) => {
      const a = this.orbs[owner]?.container.position
      const b = this.orbs[blade]?.container.position
      if (a != null && b != null) this.springs[k]?.setEnds(a.x, a.y, b.x, b.y)
    })
    if (this.id != null) {
      const agent = this.orbs[this.id]
      if (agent instanceof Agent) {
        this.camera.position = [agent.container.position.x, agent.container.position.y]
      }
    }
    this.layout()
    return before
  }

  // setId says which harvester this visitor steers, which the camera then follows, or null for an observer
  setId(id: number | null): void {
    this.id = id
    console.log('id', id)
  }

  // setBlue draws these agents in blue, with their blades and springs, and every other orb in its own colour
  setBlue(ids: number[]): void {
    this.blue = ids
    this.orbs.forEach(orb => orb.setColor(orb.color))
    this.links.forEach((link, k) => {
      const agent = this.orbs[link[0]]
      const blade = this.orbs[link[1]]
      const spring = this.springs[k]
      spring.setColor(blade.color)
      if (ids.includes(link[0])) {
        agent.setColor(selfColor)
        blade.setColor(selfBladeColor)
        spring.setColor(selfBladeColor)
      }
    })
  }

  // getFitZoom gives the zoom at which the whole world just fits the screen
  getFitZoom(): number {
    return this.worldRadius > 0 ? 10 * Math.log(400 / this.worldRadius) : 0 // layout shows 800 units at zoom 0
  }

  // pan moves an observer's camera in this direction for this many seconds, and keeps it inside the world.
  // The camera crosses the screen in the same time at every zoom, so it moves faster over the world when zoomed out.
  pan(dir: number[], seconds: number): void {
    const speed = 600 * Math.exp(-0.1 * this.camera.zoom) // world units a second
    const [x, y] = [this.camera.position[0] + speed * seconds * dir[0], this.camera.position[1] + speed * seconds * dir[1]]
    const shrink = Math.min(1, this.worldRadius / Math.max(1e-9, Math.hypot(x, y)))
    this.camera.position = [shrink * x, shrink * y]
  }

  layout(): void {
    const { width, height } = this.app.screen
    const vmin = Math.min(width, height)
    const base = vmin / 800
    const scale = base * Math.exp(0.1 * this.camera.zoom)
    this.scale.set(scale)
    const x = width / 2 - this.camera.position[0] * scale
    const y = height / 2 - this.camera.position[1] * scale
    this.position.set(x, y)
  }
}
