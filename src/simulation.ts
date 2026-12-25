import { spawn, type ChildProcessByStdio } from 'node:child_process'
import { createInterface } from 'node:readline'
import { join } from 'node:path'
import type { Readable, Writable } from 'node:stream'
import type { InitMessage, SimulationMessage, StarsMessage, StateMessage } from '../shared/messages.js'

export class Simulation {
  init: InitMessage | null = null
  stars: StarsMessage | null = null
  onStars: (message: StarsMessage) => void = () => {}
  onInit: (message: InitMessage) => void = () => {}
  onState: (message: StateMessage) => void = () => {}
  private child: ChildProcessByStdio<Writable, Readable, null>

  constructor() {
    const pythonDir = join(import.meta.dirname, '..', '..', 'python')
    const command = process.env.PYTHON ?? 'python'
    this.child = spawn(command, ['game.py'], {
      cwd: pythonDir,
      stdio: ['pipe', 'pipe', 'inherit'],
    })
    this.child.on('error', error => {
      console.error(`could not start ${command}: ${error.message}`)
      process.exit(1)
    })
    this.child.on('exit', code => {
      console.error(`game.py exited with code ${code}`)
      process.exit(1)
    })
    this.child.stdin.on('error', () => {})
    createInterface({ input: this.child.stdout }).on('line', line => this.receive(line))
    process.on('exit', () => this.child.kill())
  }

  // sendActions gives the game the action of every piloted agent, and says whether anyone is observing
  sendActions(actions: Record<number, number>, watched: boolean): void {
    this.child.stdin.write(JSON.stringify({ type: 'actions', actions, watched }) + '\n')
  }

  private receive(line: string): void {
    let message: SimulationMessage
    try {
      message = JSON.parse(line) as SimulationMessage
    } catch {
      console.error('bad line from game.py:', line)
      return
    }
    if (message.type === 'init') {
      this.init = message
      this.onInit(message)
    } else if (message.type === 'stars') {
      this.stars = message
      this.onStars(message)
    } else if (message.type === 'state') {
      this.onState(message)
    }
  }
}
