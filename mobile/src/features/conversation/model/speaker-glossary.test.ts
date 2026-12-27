import {
  contextChanges,
  conversationContext,
  describeTerm,
  EMPTY_CONTEXT,
  glossaryTerm,
  MAX_GLOSSARY_TERM_LENGTH,
  MAX_GLOSSARY_TERMS,
  MAX_PINNED_TERMS,
  pinGlossaryTerm,
  renameSpeaker,
  sanitizeTopic,
  startingContext,
  wordsOf,
} from './speaker-glossary';

describe('speaker names', () => {
  it('names, renames and clears a speaker', () => {
    const named = renameSpeaker({}, 'Speaker 1', '  Emma   Whitfield ');
    expect(named).toEqual({ 'Speaker 1': 'Emma Whitfield' });
    expect(renameSpeaker(named, 'Speaker 1', 'Emma')).toEqual({ 'Speaker 1': 'Emma' });
    expect(renameSpeaker(named, 'Speaker 1', ' ')).toEqual({});
  });

  it('gives two labels one spelling when the same name is typed twice', () => {
    expect(renameSpeaker({ 'Speaker 1': 'Emma' }, 'Speaker 3', 'emma')).toEqual({
      'Speaker 1': 'Emma',
      'Speaker 3': 'Emma',
    });
  });
});

describe('terms', () => {
  it('writes and shows a term with or without a translation', () => {
    expect(glossaryTerm(' 을지로 ', ' Euljiro ')).toBe('을지로=Euljiro');
    expect(glossaryTerm('을지로', '')).toBe('을지로');
    expect(describeTerm('을지로=Euljiro')).toBe('을지로 → Euljiro');
    expect(describeTerm('을지로')).toBe('을지로');
  });

  it('keeps one translation per word and stays within the limits', () => {
    expect(pinGlossaryTerm(['A=1', 'B'], 'a=2')).toEqual(['a=2', 'B']);
    expect(pinGlossaryTerm(['A'], '  ')).toEqual(['A']);
    expect(pinGlossaryTerm([], 'x'.repeat(100))[0]).toHaveLength(MAX_GLOSSARY_TERM_LENGTH);
    const many = Array.from({ length: MAX_PINNED_TERMS }, (_, i) => `T${i}`);
    expect(pinGlossaryTerm(many, 'New')).toHaveLength(MAX_PINNED_TERMS);
    expect(sanitizeTopic(` a  b${'x'.repeat(200)}`)).toHaveLength(120);
  });

  it('splits a line into words without punctuation or repeats', () => {
    expect(wordsOf('네, "을지로"에서 만나요. 네!')).toEqual(['네', '을지로"에서', '만나요']);
  });
});

describe('what the server is told', () => {
  it('sends speaker names before terms, once each, up to the server limit', () => {
    const context = conversationContext({
      topic: 'Lease',
      glossaryTerms: ['Emma', ...Array.from({ length: 40 }, (_, i) => `T${i}`)],
      speakerNames: { 'Speaker 1': 'Emma', 'Speaker 3': 'Emma', 'Speaker 2': 'Kim' },
    });
    expect(context.glossary.slice(0, 3)).toEqual(['Emma', 'Kim', 'T0']);
    expect(context.glossary).toHaveLength(MAX_GLOSSARY_TERMS);
  });

  it('names only what changed', () => {
    const before = { topic: 'Lease', glossary: ['A'] };
    expect(contextChanges(before, { ...before })).toBeNull();
    expect(contextChanges({ topic: 'Lease', glossary: [] }, before)).toEqual({ glossary: [] });
    expect(contextChanges({ topic: '', glossary: ['A'] }, before)).toEqual({ topic: '' });
  });

  it('sends the whole list of names when one changes', () => {
    const none = { topic: '', glossary: [] };
    const named = { ...none, speakerNames: { 'Speaker 1': 'Emma', 'Speaker 2': 'Kim' } };
    const swapped = { ...none, speakerNames: { 'Speaker 1': 'Kim', 'Speaker 2': 'Emma' } };
    expect(contextChanges(named, none)).toEqual({ speakerNames: named.speakerNames });
    expect(contextChanges(swapped, named)).toEqual({ speakerNames: swapped.speakerNames });
    expect(contextChanges(none, named)).toEqual({ speakerNames: {} });
    expect(startingContext(named, EMPTY_CONTEXT)).toEqual({ speakerNames: named.speakerNames });
    expect(startingContext(EMPTY_CONTEXT, named)).toEqual({ speakerNames: {} });
  });

  it('starts with filled fields, and clears one the server had', () => {
    expect(startingContext(EMPTY_CONTEXT, EMPTY_CONTEXT)).toEqual({});
    expect(startingContext({ topic: '', glossary: ['A'] }, EMPTY_CONTEXT)).toEqual({
      glossary: ['A'],
    });
    expect(startingContext(EMPTY_CONTEXT, { topic: 'x', glossary: ['A'] })).toEqual({
      topic: '',
      glossary: [],
    });
  });
});
