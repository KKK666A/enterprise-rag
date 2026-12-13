import assert from 'node:assert/strict'
import test from 'node:test'

import { post } from '../src/api.js'

test('post rejects a successful response with an invalid JSON body', async (t) => {
  const originalFetch = globalThis.fetch
  t.after(() => { globalThis.fetch = originalFetch })

  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    json: async () => { throw new SyntaxError('invalid JSON') },
  })

  await assert.rejects(
    post('/api/query', { question: 'synthetic policy question' }),
    { message: '服务返回了无效数据。' },
  )
})
