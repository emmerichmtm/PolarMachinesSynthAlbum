# polar_machines

A tiny Python-based mini-album generator and release bundle.

## Track order (requested)

1. `01_Aika_v6.wav`
2. `02_Kone_v9.wav`
3. `03_Snow_v9.wav`
4. `04_Lelu.wav`  *(generated; rhythm-only ABABCCA + wooden tic-tac)*
5. `05_Kelo_v9.wav`

## What’s in this repo

- `src/generate_lelu.py` — generates **Lelu** (formerly `aika_v23`): rhythm-only ABABCCA, no sustained lead notes, with wooden tic-tac.
- `generate_polar_machines.py` — builds the full album in the order above and zips it.
- `renders/` — pre-exported WAVs in the prescribed order (included for convenience).
- `assets/starting_shot.wav` — your recorded opener sample (used by Lelu).

## Regenerate Lelu

```bash
pip install -r requirements.txt
python src/generate_lelu.py --out renders/04_Lelu.wav --overlay assets/starting_shot.wav
```

## Build the album ZIP from a workspace folder

Place these source files into some folder (e.g. `exports/`):

- `01_Aika_v6.wav`
- `02_Kone_v6.wav`
- `03_Lumi_v6.wav`
- `04_Suomidi_v6.wav`

Then run:

```bash
pip install -r requirements.txt
python generate_polar_machines.py --workspace exports --overlay assets/starting_shot.wav --outdir renders
```

This will output `polar_machines_album.zip` with the prescribed order/names.

## License

This repo contains generated audio and a recorded sample. Make sure you have the rights to distribute the sample recording.
