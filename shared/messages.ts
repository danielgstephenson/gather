export interface OrbInfo {
  type: 'rock' | 'star' | 'agent' | 'blade'
  radius: number
  owner?: number
}

export type Position = [number, number]

export type SimulationMessage = { type: 'init'; orbs: OrbInfo[] } | { type: 'state'; positions: Position[] }
