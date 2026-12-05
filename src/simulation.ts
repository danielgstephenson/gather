import { spawn, type ChildProcessByStdio } from 'node:child_process'
import { createInterface } from 'node:readline'
import { join } from 'node:path'
import type { Readable, Writable } from 'node:stream'
import type { OrbInfo, Position, SimulationMessage } from '../shared/messages.js'

export class Simulation {
  orbs: OrbInfo[] | null = null
  positions: Position[] | null = null
  onInit: (orbs: OrbInfo[]) => void = () => {}
  onState: (position: Position[]) => void = () => {}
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

  sendActions(actions: Record<number, number>): void {
    this.child.stdin.write(JSON.stringify({ type: 'actions', actions }) + '\n')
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
      this.orbs = message.orbs
      this.onInit(message.orbs)
    } else if (message.type === 'state') {
      this.positions = message.positions
      this.onState(message.positions)
    }
  }
}
