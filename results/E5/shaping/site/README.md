# [TCV · Shaping and turbulence](https://tokamak-tcv.s3-website.fr-par.scw.cloud/)

- [Shaping atlas](https://tokamak-tcv.s3-website.fr-par.scw.cloud/shaping/) — 1,020 model trajectories, 255 shapes, four powers. The archive comparison uses 220 training runs. [Results and limitations](../README.md)
- [Eddy comparison](https://tokamak-tcv.s3-website.fr-par.scw.cloud/eddies/) — Gkeyll and Deep XL MSE on four 1 MW validation clips. Switch between free rollout and reset forecasts. The viewer loads only the requested field and plane.

This directory contains the landing page and web styles, not the datasets. For the approved 29 December exports, `pages.render(html, name)` takes the offline HTML text and either `shaping` or `eddies`. It adds the stylesheet and credits and generates a content security policy for the embedded script. Serve the result at `<name>/index.html`. The eddy viewer also requires its 576 unchanged `eddies/maps/*.js` slices. Serve precompressed files with `Content-Encoding: gzip` and the appropriate HTML or JavaScript content type. Do not publish a research directory or change the research bucket's permissions.

Co-author: Antoine C. D. Hoffmann. Gkeyll TCV Miller scan: [dataset](https://doi.org/10.5281/zenodo.20146930) · [paper](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use.
