import express from 'express'
import { type Express } from 'express'
import { Server as HttpsServer } from 'node:https'
import { createServer as createHttp } from 'node:http'
import { createServer as createHttps } from 'node:https'
import { once } from 'node:events'
import { join } from 'node:path'
import { existsSync, readFileSync } from 'node:fs'
import { Server, type Socket, type DefaultEventsMap } from 'socket.io'

export type IOServer = Server<DefaultEventsMap, DefaultEventsMap, DefaultEventsMap, object>
export type IOSocket = Socket<DefaultEventsMap, DefaultEventsMap, DefaultEventsMap, object>

export class Messenger {
  token = `${Math.random()}`
  app: Express
  io: IOServer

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
    this.setupIo()
    const secure = this.io.httpServer instanceof HttpsServer
    const hasEnvPort = process.env.PORT != null
    const port = hasEnvPort ? Number(process.env.PORT) : secure ? 443 : 3000
    void this.listen(port)
    setInterval(() => this.update(), 100)
  }

  setupIo(): void {
    this.io.on('connection', socket => {
      //
    })
  }

  update(): void {
    //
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
  const keyPath = join(import.meta.dirname, '..', '..', 'sis-key.pem')
  const certPath = join(import.meta.dirname, '..', '..', 'sis-cert.pem')
  const exists = existsSync(keyPath) && existsSync(certPath)
  if (!exists) return null
  const key = readFileSync(keyPath)
  const cert = readFileSync(certPath)
  return { key, cert }
}
