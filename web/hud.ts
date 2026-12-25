import type { StateMessage } from '../shared/messages.js'
import { harvesterColor, hudColor, selfColor } from '../shared/params.js'
import type { Client } from './client.js'
import { Agent } from './orb/agent.js'

export class Hud {
  client: Client
  div = document.getElementById('hud') as HTMLDivElement
  cornerLabels = document.querySelectorAll<HTMLDivElement>('.cornerLabel')
  scoreTracks = document.querySelectorAll<HTMLDivElement>('.scoreTrack')
  modeLabel = document.getElementById('modeLabel') as HTMLDivElement
  harvesters: Agent[] = []
  lines: HTMLDivElement[][] = []

  constructor(client: Client) {
    this.client = client
    this.div.style.color = hudColor
  }

  build(): void {
    const orbs = this.client.theater.orbs
    this.harvesters = orbs.filter((orb): orb is Agent => orb instanceof Agent && orb.goal === 'harvest')
    this.lines = [...this.scoreTracks].map(track => {
      const lines = this.harvesters.map(() => {
        const line = document.createElement('div')
        line.className = 'scoreLine'
        return line
      })
      track.replaceChildren(...lines)
      return lines
    })
  }

  // setLabel shows a line under the menu button that says what the visitor is doing, or nothing when playing.
  // An observer has no score, so the corners are shown to a player alone.
  setLabel(text: string): void {
    this.modeLabel.textContent = text
    this.cornerLabels.forEach(cornerLabel => (cornerLabel.style.visibility = this.client.theater.id == null ? 'hidden' : 'visible'))
  }

  update(_state: StateMessage): void {
    const theater = this.client.theater
    if (theater.id != null) {
      const agent = theater.orbs[theater.id]
      if (agent instanceof Agent) {
        const scoreText = agent.score.toFixed(0)
        this.cornerLabels.forEach(cornerLabel => {
          if (cornerLabel.textContent !== scoreText) cornerLabel.textContent = scoreText
        })
      }
    }
    const top = Math.max(300, ...this.harvesters.map(agent => agent.score)) // the score at the top of the track
    this.lines.forEach(lines => {
      lines.forEach((line, i) => {
        const agent = this.harvesters[i]
        const self = agent.id != null && theater.blue.includes(agent.id) // blue in the world, and blue here
        line.style.bottom = `${(100 * agent.score) / top}%`
        line.style.background = self ? selfColor : harvesterColor
        line.style.zIndex = self ? '1' : '0' // a blue line is drawn over the others
      })
    })
  }
}
