import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { runLoaderSmoke } from '@deepseek-ai/dsh-loader-smoke'

const configPath = fileURLToPath(new URL('./profile-longcat/cordis.yml', import.meta.url))
const tsconfigPath = fileURLToPath(new URL('../../../../../../tsconfig.json', import.meta.url))
const binScript = fileURLToPath(
  new URL('../../../../../../packages/test-support/loader-smoke/tests/fixtures/headless-driver.ts', import.meta.url),
)
const hasKey = Boolean(process.env.LONGCAT_API_KEY)

describe.skipIf(!hasKey)('llm-longcat real API (conversation + tool call)', () => {
  it('completes a text conversation', async () => {
    const { stdout } = await runLoaderSmoke({
      label: 'longcat-text',
      tempDirPrefix: 'longcat-text-',
      binScript,
      libBinScript: binScript,
      configPath,
      binArgs: [configPath, 'Reply with exactly the word: pong'],
      tsconfigPath,
      processTimeoutMs: 120_000,
    })
    console.log('TEXT STDOUT:', stdout.split('\n').slice(-3).join('\n'))
    const ok = /pong/i.test(stdout)
    expect(ok).toBe(true)
  }, 135_000)

  it('calls a tool (bash) and reports the result', async () => {
    let verified = ''
    const { stdout } = await runLoaderSmoke({
      label: 'longcat-tool',
      tempDirPrefix: 'longcat-tool-',
      binScript,
      libBinScript: binScript,
      configPath,
      binArgs: [
        configPath,
        'Read task.txt, replace its complete contents with exactly "value=after" followed by a newline, read it again, and report briefly.',
      ],
      tsconfigPath,
      processTimeoutMs: 120_000,
      prepare: cwd => writeFile(join(cwd, 'task.txt'), 'value=before\n'),
      inspect: async (cwd) => { verified = await readFile(join(cwd, 'task.txt'), 'utf8') },
    })
    console.log('TOOL STDOUT:', stdout.split('\n').slice(-3).join('\n'))
    console.log('TOOL VERIFIED:', JSON.stringify(verified))
    expect(verified).toBe('value=after\n')
  }, 135_000)
})
