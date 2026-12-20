import params from './params.json' with { type: 'json' }

export const timeStep = params.time_step

export const rockCount = params.rock_count
export const hazardCount = params.hazard_count
export const starCount = params.star_count
export const harvesterCount = params.harvester_count
export const attackerCount = params.attacker_count
export const agentCount = harvesterCount + attackerCount

export const viewRadius = params.view_radius
export const starRadius = params.star_radius

export const rockColor = 'hsl(0 0% 20%)'
export const starColor = 'hsl(45, 100%, 40%)'
export const hudColor = 'hsl(60 0% 100% / 30%)'
export const harvesterColor = 'hsl(120 100% 27%)'
export const harvesterBladeColor = 'hsl(140 100% 45%)'
export const selfColor = 'hsl(220 100% 40%)'
export const selfBladeColor = 'hsl(195 100% 45%)'
export const attackerColor = 'hsl(0, 100%, 27%)'
export const attackerBladeColor = 'hsl(0, 100%, 50%)'
export const hazardColor = 'hsl(0, 100%, 50%)'
