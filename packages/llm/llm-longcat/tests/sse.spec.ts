import { describe, expect, it } from 'vitest'
import { DONE, parseSse } from '../src/sse.ts'

function streamFrom(lines: string[]): ReadableStream<BufferSource> {
  let index = 0
  return new ReadableStream<BufferSource>({
    pull(controller) {
      if (index < lines.length) {
        controller.enqueue(new TextEncoder().encode(lines[index]))
        index++
      } else {
        controller.close()
      }
    },
  })
}

describe('parseSse', () => {
  it('yields data payloads and stops at [DONE]', async () => {
    const stream = streamFrom([
      'data: {"choices":[{"delta":{"content":"a"}}]}\n\n',
      'data: [DONE]\n\n',
    ])
    const payloads: string[] = []
    for await (const payload of parseSse(stream)) payloads.push(payload)
    expect(payloads).toEqual(['{"choices":[{"delta":{"content":"a"}}]}', '[DONE]'])
  })

  it('reassembles chunks split across reads', async () => {
    const stream = streamFrom([
      'data: {"choices":[{"delta":{"con',
      'tent":"b"}}]}\n\n',
      'data: [DONE]\n\n',
    ])
    const payloads: string[] = []
    for await (const payload of parseSse(stream)) payloads.push(payload)
    expect(payloads).toEqual(['{"choices":[{"delta":{"content":"b"}}]}', '[DONE]'])
  })

  it('throws STREAM_CLOSED when the stream ends without [DONE]', async () => {
    const stream = streamFrom(['data: {"choices":[{"delta":{"content":"a"}}]}\n\n'])
    await expect(async () => {
      for await (const _payload of parseSse(stream)) void _payload
    }).rejects.toMatchObject({ code: 'STREAM_CLOSED' })
  })

  it('skips comment lines', async () => {
    const stream = streamFrom([
      ': keep-alive\n\n',
      'data: {"choices":[{"delta":{"content":"a"}}]}\n\n',
      'data: [DONE]\n\n',
    ])
    const payloads: string[] = []
    for await (const payload of parseSse(stream)) payloads.push(payload)
    expect(payloads).toEqual(['{"choices":[{"delta":{"content":"a"}}]}', '[DONE]'])
  })

  it('reports comments through the callback', async () => {
    const stream = streamFrom([
      ': keep-alive\n\n',
      'data: [DONE]\n\n',
    ])
    const comments: string[] = []
    for await (const _payload of parseSse(stream, (c) => { comments.push(c) })) void _payload
    expect(comments).toEqual(['keep-alive'])
  })
})

describe('DONE sentinel', () => {
  it('is the literal [DONE]', () => {
    expect(DONE).toBe('[DONE]')
  })
})
