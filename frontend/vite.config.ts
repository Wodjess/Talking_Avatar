import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// Vite config for the Talking Avatar demo SPA.
//
// - `base: '/testtask/ui/'` matches the public URL when deployed behind a
//   reverse proxy with PUBLIC_PATH_PREFIX=/testtask. For a clean local install
//   without a reverse proxy, override via env (e.g. VITE_BASE=/ui/).
// - Dev proxy: `/testtask/*` is forwarded to the API container at
//   http://127.0.0.1:8020 (the docker-compose port mapping). Override the
//   target via VITE_API_PROXY_TARGET if your compose binds a different host
//   port.

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const apiTarget = env.VITE_API_PROXY_TARGET || 'http://127.0.0.1:8020'
  return {
    plugins: [react(), tailwindcss()],
    // Served by the FastAPI app from /ui (see app/main.py). When deployed
    // behind a reverse proxy with PUBLIC_PATH_PREFIX=/testtask, the public
    // URL is `<host>/testtask/ui/` and asset URLs resolve under that prefix.
    base: '/testtask/ui/',
    server: {
      proxy: {
        // S9: regex with positional lookahead — proxy `/testtask`, `/testtask/`,
        // `/testtask/foo` but NOT a stray prefix like `/testtaskmgr`.
        '^/testtask(?:/.*)?$': {
          target: apiTarget,
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/testtask/, ''),
        },
      },
    },
  }
})
