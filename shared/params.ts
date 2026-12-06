import params from './params.json' with { type: 'json' }

export const timeStep = params.time_step
export const worldRadius = params.world_radius
export const agentRadius = params.agent_radius
export const bladeRadius = params.blade_radius
export const starRadius = params.star_radius
export const rockCount = params.rock_count
export const agentCount = params.agent_count
export const starCount = params.star_count

export const rockColor = 'hsl(0 0% 20%)'
export const starColor = 'hsl(60, 100%, 50%)'
export const ringColor = 'hsl(60, 100%, 20%)'
export const hudColor = 'hsl(60 0% 100% / 30%)'
export const selfColor = 'hsl(220 100% 40%)'
export const agentColor = 'hsl(120 100% 27%)'
export const selfBladeColor = 'hsl(195 100% 50%)'
export const bladeColor = 'hsl(140 100% 45%)'
