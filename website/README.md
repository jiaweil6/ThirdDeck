# ThirdDeck demo page

The project page at https://davidliu.io/ThirdDeck/, built with Astro from [RomanHauksson/academic-project-astro-template](https://github.com/RomanHauksson/academic-project-astro-template). The source lives here on `main`; the built site is published from the `gh-pages` branch.

## Edit

Needs Node 24 or later. From this folder:

```
npm ci
npm run dev
```

Then open http://localhost:4321; the page reloads as you save.

- `src/paper.mdx`: all the text, sections and figures. Section numbers are written into the headings (`## <span class="td-num">5</span> Results`), and the sidebar reads them from there.
- `src/components/Hero.astro`: the dark opening band, the three decks and the scratch easter egg on the middle deck.
- `src/components/TransitionPlayer.tsx`: the audio player.
- `src/components/Contents.astro`: the sidebar and the phone contents bar. Short labels for subsections are in its `SHORT` map.
- `src/assets/fig/`: figures, copied from `docs/poster/figures/`. Replace a PNG with the same name to update it.
- `src/styles/global.css`: colours and type, under "ThirdDeck".

## Audio and player data

`public/audio/*.mp3` and `src/data/demo.json` are committed, so editing the page needs nothing else. To rebuild them you need the hybrid test run in `outputs/cuda/hybrid`, which is not in git. From the repo root:

```
.venv/bin/python website/scripts/build_demo.py
```

It encodes the 32 clips (8 examples x 4 methods, seed 0), the scratch sample, the waveform peaks, the 32 target beats and each clip's scores from `results/hybrid/jamendo_l4`. `scripts/songs.json` caches the songs' Creative Commons licences from the Jamendo API. The examples are the first test pair per tempo x key cell whose songs allow derivatives, in both cue modes.

## Publish

From the repo root:

```
cd website && npx astro build --site https://davidliu.io --base /ThirdDeck && touch dist/.nojekyll && cd ..
git worktree add ../ThirdDeck-pages gh-pages
rsync -a --delete --exclude .git website/dist/ ../ThirdDeck-pages/
cd ../ThirdDeck-pages && git add -A && git commit -m "Update the demo page" && git push
cd ../ThirdDeck && git worktree remove ../ThirdDeck-pages
```

GitHub redeploys about a minute after the push.
