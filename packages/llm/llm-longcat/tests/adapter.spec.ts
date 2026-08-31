import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { LlmError, resolveRetryPolicy } from '@deepseek-ai/dsh-llm'
import { credentialRef } from '@deepseek-ai/dsh-credentials'
import { getOrCreateAnonymousUserId } from '@deepseek-ai/dsh-anonymous-user-id'
import { httpErrorCode, LongCatAdapter } from '../src/adapter.ts'
import type { LongCatConnectionOptions } from '../src/adapter.ts'
import { closeMockServers, mockServer, textEvents, toolCallEvents } from './mock-server.ts'
import { assemble } from './assemble.ts'

/** Drain a stream to completion, surfacing any rejection. */
async function drain(stream: AsyncIterable<unknown>): Promise<void> {
  for await (const _chunk of stream) { /* drain */ }
}

const OPTIONS: LongCatConnectionOptions = {
  baseURL: 'http://localhost',
  apiKeyEnv: credentialRef('LONGCAT_API_KEY'),
  maxTokens: 131072,
  defaultContextWindow: 1_000_000,
  models: [{ id: 'LongCat-2.0', name: 'LongCat-2.0', contextWindow: 1_000_000, maxTokens: 131072 }],
  streamIdleTimeoutMs: 300_000,
  maxInlineRequestImageBytes: 20 * 1024 * 1024,
  maxImagesPerRequest: 600,
  inlineImageOffloadByteQuantum: 10 * 1024 * 1024,
  imageOffloadCountQuantum: 20,
  retryPolicy: resolveRetryPolicy({ mode: 'normal', maxRetries: 5, backoff: { maxDelayMs: 60_000, jitterRatio: 0.2 } }, 'test'),
}

afterEach(async () => {
  await closeMockServers()
})

describe('LongCatAdapter', () => {
  it('resolves the longcat provider metadata', () => {
    const adapter = new LongCatAdapter({
      options: () => OPTIONS,
      resolveApiKey: async () => 'k',
      resolveUserId: getOrCreateAnonymousUserId,
    })
    expect(adapter.providerInfo('longcat')).toEqual({ id: 'longcat', name: 'LongCat' })
    expect(adapter.listModels('longcat')).resolves.toEqual([
      { provider: 'longcat', id: 'LongCat-2.0', name: 'LongCat-2.0', inputModalities: ['text'] },
    ])
  })

  it('resolves exact model info with context and reasoning efforts', async () => {
    const adapter = new LongCatAdapter({
      options: () => OPTIONS,
      resolveApiKey: async () => 'k',
      resolveUserId: getOrCreateAnonymousUserId,
    })
    const info = await adapter.resolveModel('longcat', 'LongCat-2.0')
    expect(info.context).toEqual({ contextWindow: 1_000_000 })
    expect(info.defaultMaxTokens).toBe(131072)
    expect(info.reasoning?.efforts.map(e => e.id)).toEqual(['off', 'low', 'high', 'max'])
  })

  it('treats uncatalogued models as text-only', async () => {
    const adapter = new LongCatAdapter({
      options: () => OPTIONS,
      resolveApiKey: async () => 'k',
      resolveUserId: getOrCreateAnonymousUserId,
    })
    const info = await adapter.resolveModel('longcat', 'future-model')
    expect(info.inputModalities).toEqual(['text'])
    expect(info.name).toBe('future-model')
  })

  it('streams a text response and assembles it through the loop path', async () => {
    const server = await mockServer([{ kind: 'sse', events: textEvents }])
    const ctx = new Context()
    await ctx.plugin(LlmRuntime)
    const adapter = new LongCatAdapter({
      options: () => ({ ...OPTIONS, baseURL: server.url }),
      resolveApiKey: async () => 'k',
      resolveUserId: getOrCreateAnonymousUserId,
    })
    ctx.llm.registerAdapter(['longcat'], adapter)
    const result = await assemble(ctx, { model: 'LongCat-2.0', messages: [] })
    expect(result.message.content).toEqual([{ type: 'text', text: 'hello' }])
    expect(result.finish).toEqual({ kind: 'stop' })
    expect(result.usage).toEqual({ inputTokens: 3, outputTokens: 1, totalTokens: 4 })
    expect(server.headers[0]?.authorization).toBe('Bearer k')
    expect(server.headers[0]?.['x-deepseek-harness-user-id']).toBe(getOrCreateAnonymousUserId())
  })

  it('streams a tool-call response', async () => {
    const server = await mockServer([{ kind: 'sse', events: toolCallEvents }])
    const ctx = new Context()
    await ctx.plugin(LlmRuntime)
    const adapter = new LongCatAdapter({
      options: () => ({ ...OPTIONS, baseURL: server.url }),
      resolveApiKey: async () => 'k',
      resolveUserId: getOrCreateAnonymousUserId,
    })
    ctx.llm.registerAdapter(['longcat'], adapter)
    const result = await assemble(ctx, { model: 'LongCat-2.0', messages: [] })
    expect(result.message.content).toEqual([
      { type: 'tool-call', id: 'call_1', name: 'echo', arguments: '{"k":"v"}' },
    ])
    expect(result.finish).toEqual({ kind: 'tool-calls' })
  })

  it('throws MISSING_CREDENTIAL when no key resolves', async () => {
    const adapter = new LongCatAdapter({
      options: () => ({ ...OPTIONS, baseURL: 'http://localhost' }),
      resolveApiKey: async () => { throw new LlmError('no key', 'MISSING_CREDENTIAL') },
      resolveUserId: getOrCreateAnonymousUserId,
    })
    const request = { provider: 'longcat', model: 'LongCat-2.0', messages: [] }
    await expect(drain(adapter.stream(request))).rejects.toMatchObject({ code: 'MISSING_CREDENTIAL' })
  })

  it('maps non-2xx responses to stable codes', async () => {
    const server = await mockServer([
      { kind: 'http-error', status: 401, body: '{"error":{"message":"bad key"}}' },
    ])
    const adapter = new LongCatAdapter({
      options: () => ({ ...OPTIONS, baseURL: server.url }),
      resolveApiKey: async () => 'k',
      resolveUserId: getOrCreateAnonymousUserId,
    })
    const request = { provider: 'longcat', model: 'LongCat-2.0', messages: [] }
    await expect(drain(adapter.stream(request))).rejects.toMatchObject({ code: 'AUTH' })
  })

  it('throws STREAM_CLOSED when the stream ends without [DONE]', async () => {
    // A clean EOF without the [DONE] sentinel is a truncated response.
    const server = await mockServer([{ kind: 'sse', events: [
      '{"choices":[{"delta":{"content":"hi"}}]}',
    ] }])
    const adapter = new LongCatAdapter({
      options: () => ({ ...OPTIONS, baseURL: server.url }),
      resolveApiKey: async () => 'k',
      resolveUserId: getOrCreateAnonymousUserId,
    })
    const request = { provider: 'longcat', model: 'LongCat-2.0', messages: [] }
    await expect(drain(adapter.stream(request))).rejects.toMatchObject({ code: 'STREAM_CLOSED' })
  })

  it('throws TRANSPORT when the socket drops mid-stream', async () => {
    const server = await mockServer([{ kind: 'close-early', events: [
      '{"choices":[{"delta":{"content":"hi"}}]}',
    ] }])
    const adapter = new LongCatAdapter({
      options: () => ({ ...OPTIONS, baseURL: server.url }),
      resolveApiKey: async () => 'k',
      resolveUserId: getOrCreateAnonymousUserId,
    })
    const request = { provider: 'longcat', model: 'LongCat-2.0', messages: [] }
    await expect(drain(adapter.stream(request))).rejects.toMatchObject({ code: 'TRANSPORT' })
  })
})

describe('httpErrorCode', () => {
  it('maps 401/403 to AUTH, 429 to RATE_LIMIT, 5xx to SERVER', () => {
    expect(httpErrorCode(401)).toBe('AUTH')
    expect(httpErrorCode(403)).toBe('AUTH')
    expect(httpErrorCode(429)).toBe('RATE_LIMIT')
    expect(httpErrorCode(500)).toBe('SERVER')
    expect(httpErrorCode(503)).toBe('SERVER')
  })

  it('maps 413 and 400 to INVALID_REQUEST', () => {
    expect(httpErrorCode(413)).toBe('INVALID_REQUEST')
    expect(httpErrorCode(400)).toBe('INVALID_REQUEST')
  })

  it('recognizes context-overflow wording on 400', () => {
    expect(httpErrorCode(400, { message: 'context length exceeded' })).toBe('CONTEXT_WINDOW_EXCEEDED')
  })

  it('recognizes quota wording', () => {
    expect(httpErrorCode(429, { message: 'insufficient quota' })).toBe('QUOTA')
  })

  it('falls back to HTTP_<status>', () => {
    expect(httpErrorCode(418)).toBe('HTTP_418')
  })
})
