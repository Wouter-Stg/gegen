import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// dev: the API runs on :8000 (python -m gegen.api)
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } },
})
