import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'

const appSource = await readFile(
  new URL('../src/App.vue', import.meta.url),
  'utf8',
)

test('search submits and displays the trimmed question', () => {
  assert.match(appSource, /const text = question\.value\.trim\(\)/)
  assert.match(appSource, /submittedQuestion\.value = text/)
  assert.match(
    appSource,
    /post\('\/api\/query', \{ question: text \}\)/,
  )
})
