import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const appSource = readFileSync(
  new URL('../src/App.vue', import.meta.url),
  'utf8',
)

test('upload and query actions remain mutually exclusive', () => {
  assert.match(
    appSource,
    /async function importDocument\(\) \{[\s\S]*?if \(!selected\.value \|\| busy\.value\) return/,
  )
  assert.match(
    appSource,
    /async function search\(\) \{[\s\S]*?if \(!text \|\| busy\.value\) return/,
  )
  assert.match(
    appSource,
    /:disabled="!selected \|\| querying"[^>]*@click="importDocument"/,
  )
  assert.match(
    appSource,
    /:disabled="!question\.trim\(\) \|\| uploading"[^>]*@click="search"/,
  )
})
