import assert from 'node:assert/strict'
import test from 'node:test'

import { post } from '../src/api.js'

test('post reports the HTTP status when an error response is not JSON', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => ({
    ok: false,
    status: 503,
    json: async () => {
      throw new SyntaxError('Unexpected token')
    },
  }))

  await assert.rejects(
    post('/api/query', { question: 'synthetic policy question' }),
    (error) => {
      assert.match(error.message, /503/)
      return true
    },
  )
})
