import { continuationOf, MAX_REQUEST_CHARS, splitRequests, textAfterClauses } from './speech-text';

describe('splitRequests', () => {
  it('asks sentence by sentence, keeping short ones and abbreviations with their neighbour', () => {
    expect(
      splitRequests('Yes. Dr. Kim told me it would cost 3.5 million won. We should leave.', 'en'),
    ).toEqual(['Yes. Dr. Kim told me it would cost 3.5 million won.', 'We should leave.']);
  });

  it('never exceeds the server limit and loses no word', () => {
    const text = Array.from({ length: 150 }, (_, i) => `word${i}`).join(' ');
    const parts = splitRequests(text, 'en');
    expect(parts.every((part) => part.length <= MAX_REQUEST_CHARS)).toBe(true);
    expect(parts.join(' ')).toBe(text);
  });

  it('splits text without spaces', () => {
    const text = '가'.repeat(MAX_REQUEST_CHARS + 5);
    expect(splitRequests(text, 'ko').join('')).toBe(text);
  });
});

describe('textAfterClauses', () => {
  const text = 'If we leave now, we make it. Hurry up, please.';

  it('drops exactly the words the server says it spoke', () => {
    expect(textAfterClauses(text, ['If we leave now, we make it.'], 'en')).toBe(
      'Hurry up, please.',
    );
    expect(textAfterClauses(text, ['If we leave', 'now, we make it.'], 'en')).toBe(
      'Hurry up, please.',
    );
    expect(textAfterClauses(text, [text], 'en')).toBe('');
  });

  it('counts clauses when the server does not tell the words', () => {
    expect(textAfterClauses(text, [], 'en')).toBe(text);
    expect(textAfterClauses(text, [undefined], 'en')).toBe('we make it. Hurry up, please.');
    expect(textAfterClauses(text, Array(4).fill(undefined), 'en')).toBe('');
  });

  it('does not take a decimal comma or point for a clause', () => {
    expect(textAfterClauses('It costs 3,500 won, or 2.5 dollars.', [undefined], 'en')).toBe(
      'or 2.5 dollars.',
    );
  });

  it('splits Chinese without spaces', () => {
    expect(textAfterClauses('你好，世界。', [undefined], 'zh')).toBe('世界。');
  });
});

describe('continuationOf', () => {
  it('returns only the added words, and null for other text', () => {
    expect(continuationOf('Yes', 'Yes we can', 'en')).toBe('we can');
    expect(continuationOf('Yes', 'Yes', 'en')).toBe('');
    expect(continuationOf('Yes', 'Yesterday', 'en')).toBeNull();
    expect(continuationOf('Yes', 'No', 'en')).toBeNull();
    expect(continuationOf('你好', '你好世界', 'zh')).toBe('世界');
  });
});
