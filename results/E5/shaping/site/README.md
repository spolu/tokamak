# [TCV · Shaping and turbulence](https://tokamak-tcv.s3-website.fr-par.scw.cloud/)

- [Shaping atlas](https://tokamak-tcv.s3-website.fr-par.scw.cloud/shaping/) — 1,020 model trajectories, 255 shapes, four powers. The archive comparison uses 220 training runs. [Results and limitations](../README.md)
- [Eddy comparison](https://tokamak-tcv.s3-website.fr-par.scw.cloud/eddies/) — Gkeyll and Deep XL MSE on four 1 MW validation clips. Switch between free rollout and reset forecasts. The viewer loads only the requested field and plane.

## Midplane playback

Double-click an atlas tile, or pin it and choose **View frames**. Escape closes the player without changing the selected radius or run. The nine native fields, full/fluctuation toggle, contours, cell probe, playback and timeline use the same midplane and raster convention as the separate validation viewer. Smoothing affects display only.

| Map | Window (inclusive frame IDs) | Paired playback |
|---|---|---:|
| Dense 2 ms | 901–1,000 | None · Deep XL only |
| Fixed 2 ms | 901–1,000 | None · one source |
| Matched time | Last 100 through min(archive end, 1,000) | 220 of 220 |
| Gkeyll archive | Last 100 through archive end | None · Gkeyll only |

Dense profiles default to **No comparison**, even at training coordinates. Opposite δ, another power and the preceding window remain manual choices. Only **Matched time** overlays model and Gkeyll profiles and plays both sources. Fixed 2 ms defaults to the model. Its Gkeyll layer has ten supported runs; earlier endpoints stay blank. The explicit difference layer changes the map, not the model profile below it.

Pairs use identical frame IDs; the clock shown is nominal (2 µs per step). No partial comparison, extrapolation or nearest-coordinate substitution. Nine archive windows end after the model horizon. They play Gkeyll alone. Only training observations are included. A validation or test **coordinate** on the dense grid plays predictions only. The four warm validation clips remain separate. All atlas predictions are uninterrupted cold rollouts; no reset baseline exists. Numerical completion is not physical validation: none passed the whole-grid screen.

The displayed correlation is the normalized inner product of the two instantaneous binormal fluctuation fields over all 36 × 24 cells. Single-source traces show fluctuation RMS instead. The atlas profiles use only the 34 interior radial cells and their own weighted diagnostics. See [shaping results](../README.md).

## Packaging

This directory contains the landing page and web styles, not the datasets. For the approved 29 December exports, `pages.render(html, name)` takes the offline HTML text and either `shaping` or `eddies`. It adds the stylesheet and credits and generates a content security policy for the embedded script. Serve the result at `<name>/index.html`. The eddy viewer also requires its 576 unchanged `eddies/maps/*.js` slices. Serve precompressed files with `Content-Encoding: gzip` and the appropriate HTML or JavaScript content type. Do not publish a research directory or change the research bucket's permissions.

For integrated playback, put the checkout and its `e1/` directory on the Python path. Call `pages.render(html, "shaping", clips=hashes)` with a complete dictionary of clip stems to SHA-256 digests of the **decoded** bytes. Serve `shaping/frames/v1/<stem>.bin` on the same HTTPS origin with MIME type `application/octet-stream` and gzip encoding when precompressed. The atlas downloads only the selected window (one or two files) and checks each digest before showing it. The original standalone HTML still builds without this dictionary.

- Stems: `<dense ID>-<last frame>` for 1,230 model clips, `<training ID>-<last frame>` for 229 Gkeyll clips. Reuse an identical source/window across modes.
- [Extractor](../../../../e1/frame_clip.py): FP32 little-endian, C order `[9, 100, 24, 36]` (native field order, time, binormal, radial), physical units, z index 8. No other planes or metadata. Each decoded clip is 3,110,400 bytes.
- Test: `python check_frames.py <precompressed-site-directory>` with Playwright and Chrome. The test serves only the allowlisted files to the browser. Pass an explicit HTTPS atlas URL for a live smoke test.

Co-author: Antoine C. D. Hoffmann. Gkeyll TCV Miller scan: [dataset](https://doi.org/10.5281/zenodo.20146930) · [paper](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use.
