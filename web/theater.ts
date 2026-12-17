import { Application, Container, Graphics } from 'pixi.js'
import { Orb } from './orb/orb.js'
import { agentColor, agentCount, bladeColor, rockCount, selfBladeColor, selfColor, starCount } from '../shared/params.js'
import { Spring } from './spring.js'
import { range } from '../shared/math.js'
import { type InitMessage, type Position, type StateMessage } from '../shared/messages.js'
import { Star } from './orb/star.js'
import { Rock } from './orb/rock.js'
import { Agent } from './orb/agent.js'
import { Blade } from './orb/blade.js'

export type Camera = {
  position: Position
  zoom: number
}

export class Theater extends Container {
  div = document.getElementById('theater') as HTMLDivElement
  cornerLabels = document.querySelectorAll<HTMLDivElement>('.cornerLabel')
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
  private id: number | null = null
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
    range(rockCount).forEach(_ => this.rocks.push(new Rock(this.rockContainer)))
    range(starCount).forEach(_ => this.stars.push(new Star(this.starContainer)))
    range(agentCount).forEach(_ => {
      this.agents.push(new Agent(this.agentContainer))
      this.blades.push(new Blade(this.bladeContainer))
      this.springs.push(new Spring(this.springContainer, 2, bladeColor))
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
    this.boundary.clear().circle(0, 0, message.world_radius).fill('black')
    message.orbs.forEach((orbInfo, i) => {
      const orb = unused[orbInfo.type].shift()
      if (orb == null) throw new Error(`init has more ${orbInfo.type} orbs than the theater built`)
      orb.id = i
      if (orb instanceof Rock) orb.setRadius(orbInfo.radius)
      this.orbs.push(orb)
      if (orbInfo.owner != null) this.links.push([orbInfo.owner, i])
    })
    this.movers = this.orbs.filter(orb => !(orb instanceof Star))
    this.visible = true
  }

  placeStars(positions: Position[]): void {
    positions.forEach(([x, y], i) => this.stars[i]?.setPosition(x, y))
  }

  update(state: StateMessage): void {
    state.charges.forEach((charge, i) => (this.stars[i].charge = charge))
    state.scores.forEach((score, i) => (this.agents[i].score = score))
    state.positions.forEach(([x, y], i) => this.movers[i]?.setPosition(x, y))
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
        const scoreText = agent.score.toFixed(0)
        this.cornerLabels.forEach(cornerLabel => {
          if (cornerLabel.textContent !== scoreText) cornerLabel.textContent = agent.score.toFixed(0)
        })
      }
    }
    this.layout()
  }

  setId(id: number): void {
    this.id = id
    this.agents.forEach(agent => agent.setColor(agentColor))
    this.blades.forEach(blade => blade.setColor(bladeColor))
    this.springs.forEach(spring => spring.setColor(bladeColor))
    this.links.forEach((link, k) => {
      if (link[0] === id) {
        const agent = this.orbs[link[0]]
        const blade = this.orbs[link[1]]
        const spring = this.springs[k]
        agent.setColor(selfColor)
        blade.setColor(selfBladeColor)
        spring.setColor(selfBladeColor)
      }
    })
    console.log('id', id)
  }

  layout(): void {
    const { width, height } = this.app.screen
    const vmin = Math.min(width, height)
    const base = vmin / 500
    const scale = base * Math.exp(0.1 * this.camera.zoom)
    this.scale.set(scale)
    const x = width / 2 - this.camera.position[0] * scale
    const y = height / 2 - this.camera.position[1] * scale
    this.position.set(x, y)
  }
}
