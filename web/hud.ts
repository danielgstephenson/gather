import type { StateMessage } from '../shared/messages.js'
import { harvesterColor, hudColor, selfColor } from '../shared/params.js'
import type { Client } from './client.js'
import { Agent } from './orb/agent.js'

export class Hud {
  client: Client
  div = document.getElementById('hud') as HTMLDivElement
  cornerLabels = document.querySelectorAll<HTMLDivElement>('.cornerLabel')
  scoreTracks = document.querySelectorAll<HTMLDivElement>('.scoreTrack')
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
    const top = Math.max(100, ...this.harvesters.map(agent => agent.score)) // the score at the top of the track
    this.lines.forEach(lines => {
      lines.forEach((line, i) => {
        const agent = this.harvesters[i]
        const self = agent.id === theater.id
        line.style.bottom = `${(100 * agent.score) / top}%`
        line.style.background = self ? selfColor : harvesterColor
        line.style.zIndex = self ? '1' : '0' // the player's own line is drawn over the others
      })
    })
  }
}
