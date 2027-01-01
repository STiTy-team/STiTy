import { create } from 'zustand';

export const useScreenOpened = create<{ opened: boolean }>(() => ({ opened: false }));
