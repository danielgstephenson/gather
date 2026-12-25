import express from 'express'
import { type Express } from 'express'
import { Server as HttpsServer } from 'node:https'
import { createServer as createHttp } from 'node:http'
import { createServer as createHttps } from 'node:https'
import { once } from 'node:events'
import { join } from 'node:path'
import { existsSync, readFileSync } from 'node:fs'
import { Server, type Socket, type DefaultEventsMap } from 'socket.io'
import { Simulation } from './simulation.js'
import { range } from '../shared/math.js'
import { agentCount } from '../shared/params.js'
import type { InitMessage } from '../shared/messages.js'

export type IOServer = Server<DefaultEventsMap, DefaultEventsMap, DefaultEventsMap, object>
export type IOSocket = Socket<DefaultEventsMap, DefaultEventsMap, DefaultEventsMap, object>
export type Player = {
  socket: IOSocket
  id: number | null
  action: number
}

export class Messenger {
  token = `${Math.random()}`
  app: Express
  io: IOServer
  sim: Simulation
  actions = range(agentCount).map(_ => 0)
  harvesterIds: number[] = []
  players: Player[] = []

  constructor() {
    this.app = express()
    const credentials = getCredentials()
    const webServer = credentials == null ? createHttp(this.app) : createHttps(credentials, this.app)
    this.io = new Server<DefaultEventsMap, DefaultEventsMap, DefaultEventsMap, object>(webServer, {
      connectionStateRecovery: {},
    })
    const publicDir = join(import.meta.dirname, '..', '..', 'public')
    this.app.get('/', (_req, res) => {
      res.sendFile(join(publicDir, 'index.html'))
    })
    this.app.use(express.static(publicDir, { index: false }))
    this.sim = new Simulation()
    this.sim.onInit = (message: InitMessage) => {
      const isHarvester = (i: number): boolean => message.orbs[i].role === 'agent' && message.orbs[i].goal === 'harvest'
      this.harvesterIds = range(message.orbs.length).filter(isHarvester)
      this.io.emit('init', message)
      this.token = `${Math.random()}`
      this.io.emit('token', this.token)
    }
    this.sim.onState = state => this.io.volatile.emit('state', state)
    this.sim.onStars = stars => this.io.emit('stars', stars)
    this.setupIo()
    const secure = this.io.httpServer instanceof HttpsServer
    const hasEnvPort = process.env.PORT != null
    const port = hasEnvPort ? Number(process.env.PORT) : secure ? 443 : 3000
    void this.listen(port)
    setInterval(() => this.sendActions(), 10)
  }

  setupIo(): void {
    this.io.on('connection', (socket: IOSocket) => {
      socket.emit('token', this.token)
      if (this.sim.init != null) socket.emit('init', this.sim.init)
      if (this.sim.stars != null) socket.emit('stars', this.sim.stars)
      const takenIds = this.players.map(player => player.id)
      const openIds = this.harvesterIds.filter(id => !takenIds.includes(id))
      const id = openIds.length > 0 ? Math.min(...openIds) : null
      const player = { socket, id, action: 0 }
      this.players.push(player)
      if (id !== null) {
        socket.emit('id', id)
        socket.on('action', (action: unknown) => {
          if (typeof action === 'number' && Number.isInteger(action) && action >= 0 && action <= 8) {
            player.action = action
          }
        })
      }
      socket.on('disconnect', () => {
        this.players = this.players.filter(p => p.socket.id !== socket.id)
      })
    })
  }

  sendActions(): void {
    const actions: Record<number, number> = {}
    this.players.forEach(player => {
      if (player.id !== null) actions[player.id] = player.action
    })
    this.sim.sendActions(actions)
  }

  async listen(port: number): Promise<void> {
    const server = this.io.httpServer
    const secure = server instanceof HttpsServer
    const location = secure ? `port ${port}` : `http://localhost:${port}`
    server.listen(port, () => console.log(`listening on ${location}`))
    await once(server, 'listening')
  }
}

interface Credentials {
  key: Buffer
  cert: Buffer
}

export function getCredentials(): Credentials | null {
  const keyPath = join(import.meta.dirname, '..', '..', 'abstract-key.pem')
  const certPath = join(import.meta.dirname, '..', '..', 'abstract-cert.pem')
  const exists = existsSync(keyPath) && existsSync(certPath)
  if (!exists) return null
  const key = readFileSync(keyPath)
  const cert = readFileSync(certPath)
  return { key, cert }
}
