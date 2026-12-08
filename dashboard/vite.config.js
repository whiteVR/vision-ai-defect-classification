import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), {
    name: 'unity-brotli',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const match = req.url.match(/^\/unity\/Build\/[^?]+\.(js|wasm|data)\.br(?:\?|$)/)
        if (match) {
          res.setHeader('Content-Encoding', 'br')
          res.setHeader('Content-Type', {js:'application/javascript', wasm:'application/wasm', data:'application/octet-stream'}[match[1]])
        }
        next()
      })
    },
  }],
})
