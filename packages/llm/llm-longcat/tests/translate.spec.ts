import { describe, expect, it } from 'vitest'
import { mapFinishReason, mapUsage, translate } from '../src/translate.ts'

async function* payloads(items: string[]): AsyncIterable<string> {
  for (const item of items) yield item
}

describe('mapFinishReason', () => {
  it('maps stop, tool_calls, length', () => {
    expect(mapFinishReason('stop')).toEqual({ kind: 'stop' })
    expect(mapFinishReason('tool_calls')).toEqual({ kind: 'tool-calls' })
    expect(mapFinishReason('length')).toEqual({ kind: 'max-tokens' })
  })

  it('maps unknown reasons to an error finish', () => {
    expect(mapFinishReason('content_filter')).toEqual({
      kind: 'error',
      failure: { message: 'model stopped: content_filter', code: 'CONTENT_FILTER' },
    })
  })
})

describe('mapUsage', () => {
  it('keeps disjoint prompt/completion counts (OpenAI convention)', () => {
    const usage = mapUsage({
      prompt_tokens: 10,
      completion_tokens: 5,
      total_tokens: 15,
      prompt_tokens_details: { cached_tokens: 4 },
      completion_tokens_details: { reasoning_tokens: 2 },
    })
    expect(usage).toEqual({
      inputTokens: 10,
      outputTokens: 5,
      totalTokens: 15,
      cacheReadTokens: 4,
      reasoningTokens: 2,
    })
  })

  it('omits total when it disagrees with the aggregate', () => {
    const usage = mapUsage({ prompt_tokens: 10, completion_tokens: 5, total_tokens: 99 })
    expect(usage.totalTokens).toBeUndefined()
  })

  it('derives total from prompt+completion when total_tokens is absent', () => {
    const usage = mapUsage({ prompt_tokens: 10, completion_tokens: 5 })
    expect(usage).toEqual({ inputTokens: 10, outputTokens: 5, totalTokens: 15 })
    expect(usage.cacheReadTokens).toBeUndefined()
    expect(usage.reasoningTokens).toBeUndefined()
  })
})

describe('translate', () => {
  it('assembles text blocks and defers block-end/usage/finish to [DONE]', async () => {
    const result = translate(payloads([
      '{"choices":[{"delta":{"role":"assistant","content":null}}]}',
      '{"choices":[{"delta":{"content":"hel"}}]}',
      '{"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}',
      '[DONE]',
    ]))
    const chunks = []
    for await (const chunk of result) chunks.push(chunk)
    expect(chunks).toEqual([
      { type: 'block-start', index: 0, blockType: 'text' },
      { type: 'text-delta', index: 0, text: 'hel' },
      { type: 'text-delta', index: 0, text: 'lo' },
      { type: 'block-end', index: 0, block: { type: 'text', text: 'hello' } },
      { type: 'usage', usage: { inputTokens: 3, outputTokens: 2, totalTokens: 5 } },
      { type: 'finish', reason: { kind: 'stop' } },
    ])
  })

  it('assembles fragmented tool calls', async () => {
    const result = translate(payloads([
      '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"echo","arguments":"{\\"k\\":"}}]}}]}',
      '{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"v\\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":4}}',
      '[DONE]',
    ]))
    const chunks = []
    for await (const chunk of result) chunks.push(chunk)
    expect(chunks).toEqual([
      { type: 'block-start', index: 0, blockType: 'tool-call' },
      {
        type: 'tool-call-delta',
        index: 0,
        id: 'c1',
        name: 'echo',
        argumentsDelta: '{"k":',
      },
      {
        type: 'tool-call-delta',
        index: 0,
        id: 'c1',
        name: 'echo',
        argumentsDelta: '"v"}',
      },
      {
        type: 'block-end',
        index: 0,
        block: { type: 'tool-call', id: 'c1', name: 'echo', arguments: '{"k":"v"}' },
      },
      { type: 'usage', usage: { inputTokens: 5, outputTokens: 4, totalTokens: 9 } },
      { type: 'finish', reason: { kind: 'tool-calls' } },
    ])
  })

  it('maps a terminal stop with no content to EMPTY_RESPONSE', async () => {
    const result = translate(payloads([
      '{"choices":[{"delta":{"role":"assistant","content":null}}]}',
      '{"choices":[{"delta":{"content":""},"finish_reason":"stop"}]}',
      '[DONE]',
    ]))
    const chunks = []
    for await (const chunk of result) chunks.push(chunk)
    const finish = chunks[chunks.length - 1]
    expect(finish).toEqual({
      type: 'finish',
      reason: { kind: 'error', failure: { message: expect.stringContaining('no content'), code: 'EMPTY_RESPONSE' } },
    })
  })

  it('throws MALFORMED_RESPONSE on invalid JSON', async () => {
    const result = translate(payloads(['not json']))
    await expect(async () => {
      for await (const _c of result) void _c
    }).rejects.toMatchObject({ code: 'MALFORMED_RESPONSE' })
  })
})
