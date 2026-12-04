import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const appSource = readFileSync(
  new URL('../src/App.vue', import.meta.url),
  'utf8',
)

test('query results announce updates and expose their loading state', () => {
  const resultContainer = appSource.match(
    /<div class="result"[^>]*>/,
  )?.[0]

  assert.ok(resultContainer, 'expected the query result container')
  assert.match(resultContainer, /aria-live="polite"/)
  assert.match(resultContainer, /:aria-busy="querying"/)
})
