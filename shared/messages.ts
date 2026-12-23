export interface OrbInfo {
  role: 'rock' | 'star' | 'agent' | 'blade'
  radius: number
  owner?: number
  goal?: string
}

export type Position = [number, number]

export type InitMessage = {
  type: 'init'
  world_radius: number
  orbs: OrbInfo[]
}

export type StarsMessage = {
  type: 'stars'
  positions: Position[]
}

export type StateMessage = {
  type: 'state'
  step: number // the steps the game has taken, which says when this state was
  positions: Position[]
  charges: number[]
  scores: number[]
}

export type SimulationMessage = InitMessage | StateMessage | StarsMessage
