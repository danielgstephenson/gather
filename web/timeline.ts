import { clamp } from '../shared/math.js'
import { timeStep } from '../shared/params.js'
import type { StateMessage } from '../shared/messages.js'

// States leave the server evenly, one for each step, but they arrive unevenly: a few together after a gap.
// So the theater does not show the newest state. It shows the world as it was a short time ago, between two
// states it already has, which lets it move every orb smoothly however the states arrived.
export const lookBack = 60 // milliseconds behind the server that the theater shows. It should exceed the longest gap
const stepTime = 1000 * timeStep // milliseconds of game between one state and the next
const stateCount = 50 // states kept, a second's worth
const leadCount = 100 // arrivals over which the two clocks are compared, two seconds' worth
const stall = 500 // milliseconds. A state this much later than expected means the game stood still for a while

export type Moment = {
  before: StateMessage // the state at or before the moment shown
  after: StateMessage // the state after it, or the same one when there is none
  share: number // from 0 to 1, how far the moment is from the first toward the second
}

export class Timeline {
  states: StateMessage[] = [] // the newest states, oldest first
  leads: number[] = [] // for each recent arrival, how far the server's clock was ahead of this one when it came

  clear(): void {
    this.states = []
    this.leads = []
  }

  // now is this machine's clock in milliseconds, at the arrival
  receive(state: StateMessage, now: number): void {
    const newest = this.states.at(-1)
    if (newest != null && state.step <= newest.step) return // out of order, so of no use
    const lead = state.step * stepTime - now
    if (this.leads.length > 0 && lead < Math.max(...this.leads) - stall) this.leads = [] // the clocks are compared afresh
    this.leads.push(lead)
    if (this.leads.length > leadCount) this.leads.shift()
    this.states.push(state)
    if (this.states.length > stateCount) this.states.shift()
  }

  // The moment to show at this machine's time now, or null if no state has arrived.
  // The largest lead belongs to the state that travelled fastest, so it is the best measure of the server's clock.
  sample(now: number): Moment | null {
    if (this.states.length === 0) return null
    const time = now + Math.max(...this.leads) - lookBack // the moment to show, on the server's clock
    const last = this.states.length - 1
    const index = this.states.findLastIndex(state => state.step * stepTime <= time) // -1 if every state is later
    const before = this.states[Math.max(index, 0)]
    const after = this.states[Math.min(index + 1, last)]
    const span = (after.step - before.step) * stepTime
    const share = span > 0 ? clamp(0, 1, (time - before.step * stepTime) / span) : 0
    return { before, after, share }
  }
}
