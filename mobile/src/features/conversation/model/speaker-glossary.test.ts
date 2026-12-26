import {
  acousticCoachMessage,
  formatSpeakerChipLabel,
  MAX_GLOSSARY_TERMS,
  pinGlossaryTerm,
  renameSpeaker,
  syncGlossaryWithSpeakers,
} from './speaker-glossary';

describe('speaker-glossary UX helpers', () => {
  it('formats and renames speaker chips and syncs unique names into room glossary', () => {
    expect(formatSpeakerChipLabel('Speaker 1', {})).toBe('S1');
    const renamed = renameSpeaker({}, 'Speaker 1', 'Emma Whitfield');
    expect(formatSpeakerChipLabel('Speaker 1', renamed)).toBe('Emma Whitfield');
    const glossary = syncGlossaryWithSpeakers(['Euljiro', 'Emma Whitfield'], {
      'Speaker 1': 'Emma Whitfield',
      'Speaker 2': 'Kim Tae-ho',
    });
    expect(glossary).toEqual(['Euljiro', 'Emma Whitfield', 'Kim Tae-ho']);
  });

  it('pins terms with deduplication and server length/count caps', () => {
    const pinned = pinGlossaryTerm(['A', 'B'], '  C  ');
    expect(pinned).toEqual(['C', 'A', 'B']);
    expect(pinGlossaryTerm(pinned, 'B')).toEqual(['B', 'C', 'A']);
    const many = Array.from({ length: MAX_GLOSSARY_TERMS }, (_, i) => `T${i}`);
    expect(pinGlossaryTerm(many, 'NewTerm')).toHaveLength(MAX_GLOSSARY_TERMS);
    expect(pinGlossaryTerm(many, 'NewTerm')[0]).toBe('NewTerm');
  });

  it('maps acoustic coaching hints cleanly', () => {
    expect(acousticCoachMessage('')).toBeNull();
    expect(acousticCoachMessage('move_closer')).toMatch(/closer/i);
    expect(acousticCoachMessage('high_noise')).toMatch(/noise/i);
    expect(acousticCoachMessage('audio_clipping')).toMatch(/clipping/i);
  });
});
