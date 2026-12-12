import test from 'node:test'
import assert from 'node:assert/strict'

import { post } from '../src/api.js'

test('post translates a network failure into a connection error', async () => {
  const originalFetch = globalThis.fetch
  globalThis.fetch = async () => {
    throw new Error('synthetic network failure')
  }

  try {
    await assert.rejects(
      post('/api/query', { question: 'synthetic question' }),
      { message: /无法连接服务，请检查前后端是否启动。/ },
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})
