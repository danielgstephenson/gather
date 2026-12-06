export interface OrbInfo {
  type: 'rock' | 'star' | 'agent' | 'blade'
  radius: number
  owner?: number
}

export type Position = [number, number]

export type InitMessage = { type: 'init'; orbs: OrbInfo[] }

export type StateMessage = {
  type: 'state'
  positions: Position[]
  charges: number[]
  scores: number[]
}

export type SimulationMessage = InitMessage | StateMessage
