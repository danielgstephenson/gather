export interface OrbInfo {
  role: 'rock' | 'star' | 'agent' | 'blade' | 'hazard'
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
  positions: Position[]
  charges: number[]
  scores: number[]
}

export type SimulationMessage = InitMessage | StateMessage | StarsMessage
