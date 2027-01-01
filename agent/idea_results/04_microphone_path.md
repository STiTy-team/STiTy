# Idea 4: what the browser does to the microphone

**Result: merged. The web app no longer asks the browser for noise suppression.**

Six recorded conversations (75 s each) were fed to real Chrome as its microphone, with today's setting, without noise suppression, and without suppression and gain control. Cohere then read each turn with exact boundaries. Errors in percent of words (letters in Korean):

| Clip | Recording itself | Suppression on | Suppression off | Both off |
|---|---|---|---|---|
| Quiet room, scene 2 | 4.3 | 4.3 | 5.0 | 5.0 |
| Quiet room, scene 5 | 7.5 | 9.5 | 8.2 | 7.8 |
| Scene 5 from far away | 7.8 | 9.2 | 7.5 | 7.8 |
| Noisy, chaos01 | 19.7 | 24.8 | 18.4 | 19.7 |
| Noisy, chaos05 | 31.9 | 38.4 | 34.5 | 34.5 |
| Noisy, chaos07 | 18.8 | 27.5 | 18.8 | 18.8 |
| **All** | **13.9** | **17.3** | **14.3** | **14.6** |

- Pass mark, written before: at least 1 point better over all, no group more than 1 point worse.
- Echo: the saved scores of M32 (seq 178) already had this setting. With our voice as loud as the people, Chrome lost 34.9% of the words without suppression and 38.2% with it, Firefox 38.0% and 38.7%. None of our own words were recognized without it.
- Not covered: phones (Android and iOS use the system's call mode), Safari, real loudspeakers, and the whole live pipeline on these recordings.
- Scripts and recordings: `/mnt/T7/skkai/scratch/idea4/`.
