import assert from 'node:assert/strict'
import test from 'node:test'

import { post } from '../src/api.js'

test('post leaves multipart content type generation to fetch', async () => {
  const originalFetch = globalThis.fetch
  const form = new FormData()
  form.append('file', new Blob(['synthetic document']), 'example.txt')

  let capturedRequest
  globalThis.fetch = async (path, options) => {
    capturedRequest = { path, options }
    return { ok: true, json: async () => ({ uploaded: true }) }
  }

  try {
    const result = await post('/api/documents', form)

    assert.deepEqual(result, { uploaded: true })
    assert.equal(capturedRequest.path, '/api/documents')
    assert.equal(capturedRequest.options.method, 'POST')
    assert.equal(capturedRequest.options.body, form)
    assert.equal(capturedRequest.options.headers, undefined)
  } finally {
    globalThis.fetch = originalFetch
  }
})
