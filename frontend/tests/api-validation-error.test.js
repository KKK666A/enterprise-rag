import assert from 'node:assert/strict'
import test from 'node:test'

import { post } from '../src/api.js'

test('post combines FastAPI validation messages for HTTP errors', async () => {
  const originalFetch = globalThis.fetch
  globalThis.fetch = async () => ({
    ok: false,
    status: 422,
    json: async () => ({
      detail: [
        { loc: ['body', 'question'], msg: 'Field is required' },
        { loc: ['body', 'question'], msg: 'Must be at most 200 characters' },
      ],
    }),
  })

  try {
    await assert.rejects(
      post('/api/query', {}),
      (error) => {
        assert.match(error.message, /Field is required/)
        assert.match(error.message, /Must be at most 200 characters/)
        assert.doesNotMatch(error.message, /422/)
        return true
      },
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})
