import React from 'react'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import { LlamaIndexForm } from '@/features/knowledge/components/engines/EngineDetail'

const fixture = vi.hoisted(() => ({
  config: {} as Record<string, unknown>,
  save: vi.fn(),
}))
vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}))
vi.mock('@/features/knowledge/api/engines', async original => ({
  ...(await original<typeof import('@/features/knowledge/api/engines')>()),
  getLlamaIndexConfig: async () => fixture.config,
  updateLlamaIndexConfig: async (update: Record<string, unknown>) => {
    fixture.save(update)
    const { reranker_api_key: key, ...rest } = update
    fixture.config = {
      ...fixture.config,
      ...rest,
      ...(key === undefined ? {} : { reranker_api_key_set: key !== '' }),
    }
    return fixture.config
  },
}))

const NOTICE = /sends your question and the candidate passages to Jina AI/

beforeEach(() => {
  fixture.save.mockClear()
  fixture.config = {
    version: 1,
    retrieval_profile: 'hybrid',
    top_k: 5,
    vector_top_k_multiplier: 2,
    bm25_top_k_multiplier: 2,
    reranker_provider: 'local',
    reranker_model: 'BAAI/bge-reranker-base',
    reranker_api_key_set: false,
    reranker_timeout_seconds: 10,
    rerank_top_k: 50,
    vector_index_type: 'flat',
    hnsw_m: 32,
    hnsw_ef_construction: 200,
    hnsw_ef_search: 64,
    chunk_size: 512,
    chunk_overlap: 50,
    image_description_concurrency: 4,
    image_description_timeout_seconds: 60,
  }
})

function renderForm() {
  render(<LlamaIndexForm onChanged={vi.fn()} onError={vi.fn()} />)
}

it('explains data egress and saves the key when Jina is selected', async () => {
  renderForm()
  const provider = await screen.findByRole('combobox', {
    name: 'Reranking provider',
  })
  expect(screen.queryByText(NOTICE)).toBeNull()
  expect(screen.queryByLabelText('API key')).toBeNull()

  fireEvent.change(provider, { target: { value: 'jina' } })
  expect(screen.getByText(NOTICE)).toBeTruthy()
  const model = screen.getByLabelText<HTMLInputElement>(/^Reranker model/)
  // A local model id is meaningless to the hosted provider.
  expect(model.value).toBe('')
  fireEvent.change(model, { target: { value: 'jina-reranker-v3.5' } })
  const key = screen.getByLabelText<HTMLInputElement>('API key')
  fireEvent.change(key, { target: { value: ' new-key ' } })
  fireEvent.click(screen.getByRole('button', { name: 'Save changes' }))

  await waitFor(() => expect(fixture.save).toHaveBeenCalledOnce())
  expect(fixture.save.mock.calls[0][0]).toMatchObject({
    reranker_provider: 'jina',
    reranker_model: 'jina-reranker-v3.5',
    reranker_api_key: 'new-key',
    reranker_timeout_seconds: 10,
  })
  await waitFor(() => expect(key.value).toBe(''))
})

it('does not send a key when the field is left blank', async () => {
  Object.assign(fixture.config, {
    reranker_provider: 'jina',
    reranker_api_key_set: true,
  })
  renderForm()
  fireEvent.change(await screen.findByLabelText('Reranking timeout (seconds)'), {
    target: { value: '20' },
  })
  fireEvent.click(screen.getByRole('button', { name: 'Save changes' }))

  await waitFor(() => expect(fixture.save).toHaveBeenCalledOnce())
  expect(fixture.save.mock.calls[0][0]).not.toHaveProperty('reranker_api_key')
})

it('removes the stored key without discarding other edits', async () => {
  Object.assign(fixture.config, {
    reranker_provider: 'jina',
    reranker_api_key_set: true,
  })
  renderForm()
  const timeout = await screen.findByLabelText<HTMLInputElement>('Reranking timeout (seconds)')
  fireEvent.change(timeout, { target: { value: '20' } })
  fireEvent.click(screen.getByRole('button', { name: 'Remove stored key' }))

  await waitFor(() =>
    expect(screen.queryByRole('button', { name: 'Remove stored key' })).toBeNull()
  )
  expect(fixture.save.mock.calls).toEqual([[{ reranker_api_key: '' }]])
  expect(timeout.value).toBe('20')
})
