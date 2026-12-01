import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'

const appUrl = new URL('../src/App.vue', import.meta.url)

test('removing an upload clears the selected file and disables import', async () => {
  const source = await readFile(appUrl, 'utf8')

  assert.match(
    source,
    /<el-upload\b[^>]*:on-remove="\(\) => selected = null"/s,
    'the upload removal handler should clear the selected file',
  )
  assert.match(
    source,
    /<el-button\b[^>]*:disabled="!selected \|\| querying"[^>]*@click="importDocument"/s,
    'the import action should remain disabled without a selected file',
  )
})
