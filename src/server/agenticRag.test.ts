import assert from 'node:assert/strict';
import test from 'node:test';
import { Document } from '@langchain/core/documents';
import { answerQuestion, createQuestionWorkflow, splitKnowledgeText } from './agenticRag.js';

const sampleText = [
  '# Library access',
  '',
  'Students can use the Jnana Chetana Library during the hours displayed by the library office.',
  'For a current schedule or overdue charge, consult the library office because this document does not specify a time or fee.'
].join('\n');

function adapters(options: {
  score?: number;
  inScope?: boolean;
  generated?: string;
  retrieveError?: Error;
  persistError?: Error;
} = {}) {
  return {
    classify: async () => options.inScope ?? true,
    retrieve: async () => {
      if (options.retrieveError) throw options.retrieveError;
      const chunks = await splitKnowledgeText(sampleText);
      return chunks.map(chunk => new Document({
        pageContent: chunk.pageContent,
        metadata: {
          score: options.score ?? 0.8,
          title: 'Library access',
          sourceUrl: 'https://www.kletech.ac.in/belagavi/library/',
          provenance: 'OFFICIAL_KLE'
        }
      }));
    },
    generate: async (_question: string, documents: Document[]) =>
      options.generated ?? 'The document says to check with the library office for current details [S1].',
    persist: async () => {
      if (options.persistError) throw options.persistError;
    }
  };
}

test('sample document chunks flow through the graph and return a known citation', async () => {
  const workflow = createQuestionWorkflow(adapters());
  const result = await workflow({ message: 'How do I confirm current library details?', provenance: 'OFFICIAL_KLE' });
  assert.equal(result.grounded, true);
  assert.match(result.answer, /\[S1\]/);
  assert.equal(result.citations[0]?.title, 'Library access');
  assert.equal(result.citations[0]?.source_url, 'https://www.kletech.ac.in/belagavi/library/');
});

test('out of scope questions return a clear insufficient answer without citations', async () => {
  const workflow = createQuestionWorkflow(adapters({ inScope: false }));
  const result = await workflow({ message: 'Explain a movie plot', provenance: 'OFFICIAL_KLE' });
  assert.equal(result.grounded, false);
  assert.equal(result.citations.length, 0);
  assert.match(result.answer, /could not find enough reliable information/i);
});

test('empty retrieval returns insufficient evidence', async () => {
  const workflow = createQuestionWorkflow({
    ...adapters(),
    retrieve: async () => []
  });
  const result = await workflow({ message: 'What does the campus library say?', provenance: 'OFFICIAL_KLE' });
  assert.equal(result.grounded, false);
  assert.equal(result.citations.length, 0);
});

test('weak retrieval is rejected before answer generation', async () => {
  let generated = false;
  const workflow = createQuestionWorkflow({
    ...adapters({ score: 0.1 }),
    generate: async () => { generated = true; return 'Unsupported answer [S1].'; }
  });
  const result = await workflow({ message: 'What does the source say?', provenance: 'OFFICIAL_KLE' });
  assert.equal(generated, false);
  assert.equal(result.grounded, false);
});

test('unknown citation markers fail closed', async () => {
  const workflow = createQuestionWorkflow(adapters({ generated: 'The campus charges a fee [S9].' }));
  const result = await workflow({ message: 'What is the fee?', provenance: 'OFFICIAL_KLE' });
  assert.equal(result.grounded, false);
  assert.equal(result.citations.length, 0);
});

test('retrieval and persistence failures propagate instead of being swallowed', async () => {
  const retrievalWorkflow = createQuestionWorkflow(adapters({ retrieveError: new Error('vector unavailable') }));
  await assert.rejects(
    retrievalWorkflow({ message: 'Ask about campus', provenance: 'OFFICIAL_KLE' }),
    /vector unavailable/
  );
  const persistenceWorkflow = createQuestionWorkflow(adapters({ persistError: new Error('mongo unavailable') }));
  await assert.rejects(
    persistenceWorkflow({ message: 'Ask about campus', provenance: 'OFFICIAL_KLE' }),
    /mongo unavailable/
  );
});
test('missing Gemini credentials produce an explicit configuration error', async () => {
  const previous = process.env.GEMINI_API_KEY;
  process.env.GEMINI_API_KEY = '';
  try {
    await assert.rejects(
      answerQuestion({ message: 'Where is the campus library?', provenance: 'OFFICIAL_KLE' }),
      /Gemini is not configured/
    );
  } finally {
    if (previous === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = previous;
  }
});