import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const appSource = readFileSync(new URL('../src/App.vue', import.meta.url), 'utf8')

test('a new query hides the previous result before the request starts', () => {
  const searchBody = appSource.match(
    /async function search\(\) \{(?<body>[\s\S]*?)\n\}/,
  )?.groups?.body

  assert.ok(searchBody, 'search() should be present in App.vue')

  const clearMatch = searchBody.match(/bestMatch\.value = null/)
  const resetMatch = searchBody.match(/queried\.value = false/)
  const requestMatch = searchBody.match(/await post\('\/api\/query'/)

  assert.ok(clearMatch, 'search() should clear the previous best match')
  assert.ok(resetMatch, 'search() should hide the previous empty-result state')
  assert.ok(requestMatch, 'search() should issue the query request')
  assert.ok(clearMatch.index < requestMatch.index)
  assert.ok(resetMatch.index < requestMatch.index)
})
