import { Container } from 'pixi.js'
import { Orb } from './orb.js'
import { agentColor, agentRadius } from '../../shared/params.js'

export class Agent extends Orb {
  constructor(parent: Container) {
    super(parent, agentRadius, agentColor)
  }
}
