# Idea 20: backup translator on the CPU

**Result: kept as a second backup, not as a replacement.** When the GPU has no room for the local backup translator, alpha and hybrid now load the same model (Hy-MT2-1.8B) in 4-bit on the CPU. Before, lines stayed untranslated if the cloud was down at that moment.

200 saved dev lines, both directions, with the voice speaking at the same time:

| | Mark | Result |
|---|---|---|
| Nine of ten lines | within 1.5 s | 1.41 s; median .74 s |
| COMET against the GPU build | at most .010 below | .0054 below (.8419 against .8473) |
| Memory | under 3 GB | about 2.1 GB |

As a replacement for the GPU backup it missed its first mark (nine of ten lines within .8 s: 1.01 s even without the voice). So it frees no GPU memory. Hy-MT3-1.8B was slower.

It needs `llama-server` and a 1.1 GB download; `make server-check` says so if they are missing. Switch: `cpu_backup: true` under `local_fallback`.

Material: `/mnt/T7/skkai/scratch/idea20/`.
