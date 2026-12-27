import { ApiError } from '@/api';

import { RecordNames, SAVE_RETRY_MS } from './record-names';

const MINJI = { 'Speaker 1': 'Minji' };
const MINSU = { 'Speaker 1': 'Minsu' };

let warn: jest.SpyInstance;
beforeEach(() => {
  jest.useFakeTimers();
  warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
});
afterEach(() => {
  jest.useRealTimers();
  warn.mockRestore();
});

const settle = () => jest.advanceTimersByTimeAsync(0);

describe('RecordNames', () => {
  it('sends one list at a time and ends on the newest', async () => {
    const finish: (() => void)[] = [];
    const save = jest.fn(() => new Promise<void>((resolve) => finish.push(resolve)));
    const names = new RecordNames('rec-1', save);
    names.update(MINJI);
    names.update({ 'Speaker 1': 'Min' });
    names.update(MINSU);
    expect(save).toHaveBeenCalledTimes(1);
    finish[0]!();
    await settle();
    finish[1]!();
    await settle();
    expect(save.mock.calls).toEqual([
      ['rec-1', MINJI],
      ['rec-1', MINSU],
    ]);
  });

  it('tries again after a lost connection, and at once when the user renames', async () => {
    const save = jest.fn(async (..._args: unknown[]) => {});
    save.mockRejectedValueOnce(new ApiError('offline'));
    save.mockRejectedValueOnce(new ApiError('server'));
    const names = new RecordNames('rec-1', save);
    names.update(MINJI);
    await jest.advanceTimersByTimeAsync(SAVE_RETRY_MS[0]!);
    expect(save).toHaveBeenCalledTimes(2);
    names.update(MINSU);
    await settle();
    expect(save).toHaveBeenLastCalledWith('rec-1', MINSU);
    await jest.runAllTimersAsync();
    expect(save).toHaveBeenCalledTimes(3);
  });

  it('gives up for good on a deleted record, without the name in the log', async () => {
    const save = jest.fn().mockRejectedValue(new ApiError('notFound'));
    new RecordNames('rec-1', save).update(MINJI);
    await jest.runAllTimersAsync();
    expect(save).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(JSON.stringify(warn.mock.calls)).not.toContain('Minji');
  });

  it('stops after the last retry, and a later change starts over', async () => {
    const save = jest.fn().mockRejectedValue(new ApiError('offline'));
    const names = new RecordNames('rec-1', save);
    names.update(MINJI);
    await jest.runAllTimersAsync();
    expect(save).toHaveBeenCalledTimes(SAVE_RETRY_MS.length + 1);
    save.mockResolvedValue(undefined);
    names.update(MINJI);
    await settle();
    expect(save).toHaveBeenCalledTimes(SAVE_RETRY_MS.length + 2);
  });
});
