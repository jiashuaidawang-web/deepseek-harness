import { describe, expect, it } from 'vitest'
import { createMessage, createUserMessage, ToolCallId } from '@deepseek-ai/dsh-llm'
import { serializeRequest } from '../src/serialize.ts'
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'

function user(content: string) {
  return createUserMessage({ content: [{ type: 'text', text: content }], source: { kind: 'user' } })
}

function assistant(content: string, toolCalls: { id: string; name: string; arguments: string }[] = []) {
  return createMessage({
    role: 'assistant',
    content: [
      ...content.length > 0 ? [{ type: 'text' as const, text: content }] : [],
      ...toolCalls.map(tc => ({ type: 'tool-call' as const, id: ToolCallId(tc.id), name: tc.name, arguments: tc.arguments })),
    ],
    source: { kind: 'model', provider: 'longcat', model: 'LongCat-2.0' },
  })
}

function toolResult(toolCallId: string, content: string) {
  return createMessage({
    role: 'user',
    content: [{ type: 'tool-result', toolCallId: ToolCallId(toolCallId), content: [{ type: 'text', text: content }] }],
    source: { kind: 'tool', callId: ToolCallId(toolCallId) },
  })
}

describe('serializeRequest', () => {
  it('serializes a minimal text-only request', () => {
    const options: GenerateOptions = {
      provider: 'longcat',
      model: 'LongCat-2.0',
      system: 'You are a helper.',
      messages: [user('hi')],
    }
    expect(serializeRequest(options)).toEqual({
      model: 'LongCat-2.0',
      messages: [
        { role: 'system', content: 'You are a helper.' },
        { role: 'user', content: 'hi' },
      ],
      stream: true,
      stream_options: { include_usage: true },
    })
  })

  it('always omits optional fields rather than sending null', () => {
    const body = serializeRequest({ provider: 'longcat', model: 'LongCat-2.0', messages: [user('x')] })
    expect(body).not.toHaveProperty('tools')
    expect(body).not.toHaveProperty('temperature')
    expect(body).not.toHaveProperty('max_tokens')
    expect(body).not.toHaveProperty('stop')
  })

  it('maps tools to the OpenAI function shape', () => {
    const body = serializeRequest({
      provider: 'longcat',
      model: 'LongCat-2.0',
      messages: [user('x')],
      tools: [{ name: 'echo', description: 'echo', parameters: { type: 'object', properties: {} } }],
    })
    expect(body.tools).toEqual([
      { type: 'function', function: { name: 'echo', description: 'echo', parameters: { type: 'object', properties: {} } } },
    ])
  })

  it('serializes assistant tool calls and reasoning-free content', () => {
    const body = serializeRequest({
      provider: 'longcat',
      model: 'LongCat-2.0',
      messages: [assistant('done', [{ id: 'c1', name: 'echo', arguments: '{"k":"v"}' }])],
    })
    expect(body.messages).toEqual([
      { role: 'assistant', content: 'done', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'echo', arguments: '{"k":"v"}' } }] },
    ])
  })

  it('expands tool results into role:tool messages', () => {
    const body = serializeRequest({
      provider: 'longcat',
      model: 'LongCat-2.0',
      messages: [toolResult('c1', 'output')],
    })
    expect(body.messages).toEqual([
      { role: 'tool', tool_call_id: 'c1', content: 'output' },
    ])
  })

  it('sends empty string (never null) for tool-call-only assistant turns', () => {
    const body = serializeRequest({
      provider: 'longcat',
      model: 'LongCat-2.0',
      messages: [assistant('', [{ id: 'c1', name: 'echo', arguments: '{}' }])],
    })
    expect(body.messages[0]).toEqual({ role: 'assistant', content: '', tool_calls: expect.any(Array) })
  })

  it('passes through temperature, max_tokens, stop', () => {
    const body = serializeRequest({
      provider: 'longcat',
      model: 'LongCat-2.0',
      messages: [user('x')],
      temperature: 0.5,
      maxTokens: 100,
      stop: ['END'],
    })
    expect(body.temperature).toBe(0.5)
    expect(body.max_tokens).toBe(100)
    expect(body.stop).toEqual(['END'])
  })
})
