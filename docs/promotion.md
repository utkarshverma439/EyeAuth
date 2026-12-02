# Launch and promotion checklist (v1.0.0)

A practical checklist for launching Auvora EyeAuth 1.0.0 on GitHub. Steps marked **[owner]** need the repository
owner's GitHub account, PyPI account or personal social accounts and cannot be done by a contributor or an AI
agent. This page is excluded from the docs site (`exclude_docs` in `mkdocs.yml`).

Golden rule for every post: **be accurate.** Say "research prototype", say that trained weights are not
distributed and are non-commercial, and quote only numbers from `docs/results/` with their caveats. Version 1.0.0
means a stable API, not a production certification. Overclaiming in biometrics gets called out fast and costs more
reputation than it gains.

## 1. Before the repository goes public

- [x] `SECURITY.md` aligned with the 1.0.0 anti-spoofing features; supported version 1.0.x.
- [ ] **[owner]** Turn on private vulnerability reporting (Settings → Code security), which `SECURITY.md` relies on.
- [x] `version` in `pyproject.toml` is `1.0.0` (the release workflow refuses a tag that does not match).
- [ ] Run `python -m pytest`, `ruff check .`, `mkdocs build` and `python3 scripts/build_llms_full.py --check`.
- [ ] Confirm `git ls-files` contains no weights, keys, photos, `.cache/` or database files.
- [x] `site/` (MkDocs output) is in `.gitignore`.
- [ ] **[owner]** Push the repository to `https://github.com/utkarshverma439/EyeAuth`.

## 2. Repository settings (GitHub web UI)

- [ ] **[owner]** *About → Description*, paste:

  > Open-source eye-region biometric authentication that works with masks: liveness checks, head-turn challenge, calibrated thresholds, encrypted templates, web app, CLI and Python API. Research prototype; weights not distributed.

- [ ] **[owner]** *About → Website*: `https://utkarshverma439.github.io/EyeAuth/`
- [ ] **[owner]** *About → Topics* (GitHub allows up to 20):

  `biometrics`, `biometric-authentication`, `periocular-recognition`, `eye-recognition`, `masked-face-recognition`,
  `face-recognition`, `face-verification`, `liveness-detection`, `anti-spoofing`, `face-anti-spoofing`,
  `authentication`, `passwordless`, `knowledge-distillation`, `onnx`, `onnxruntime`, `pytorch`, `computer-vision`,
  `deep-learning`, `python`, `fastapi`

- [ ] **[owner]** *Settings → General → Social preview*: upload `docs/assets/social-preview.png` (1280 × 640).
- [ ] **[owner]** *Settings → General → Features*: enable **Discussions** (form templates are in
      `.github/DISCUSSION_TEMPLATE/`; create the categories **Ideas** and **Q&A** so the slugs `ideas` and `q-a`
      match, and create the labels `idea` and `question`).
- [ ] **[owner]** *Settings → Pages*: Source = **GitHub Actions**. The `Docs` workflow deploys on pushes to `main`.
- [ ] **[owner]** *Settings → Code security*: enable **private vulnerability reporting**, **Dependabot alerts**,
      **Dependabot security updates**, **secret scanning** and **push protection**. CodeQL runs from
      `.github/workflows/codeql.yml` (use "advanced" setup, not default setup, to avoid a conflict).
- [ ] **[owner]** *Settings → Branches*: protect `main` (require the CI check and pull requests). This also
      improves the OpenSSF Scorecard result.
- [ ] **[owner]** Pin the repository on your GitHub profile.

## 3. Release 1.0.0

- [ ] **[owner]** On PyPI, add a **trusted publisher** (pending publisher) for project `auvora-eyeauth`: owner
      `utkarshverma439`, repository `EyeAuth`, workflow `release.yml`, environment `pypi`.
- [ ] **[owner]** In *Settings → Environments*, create the `pypi` environment (optionally require your approval).
- [x] Write `docs/releases/v1.0.0.md` (the release workflow uses it as the GitHub release notes if present;
      otherwise notes are generated). Move the `CHANGELOG.md` entry from "Unreleased" to the release date.
- [ ] **[owner]** Tag and push: `git tag -s v1.0.0 -m "Auvora EyeAuth 1.0.0" && git push origin v1.0.0`. The
      `Release` workflow builds the sdist and wheel, publishes to PyPI, creates the GitHub release and pushes the
      container image `ghcr.io/utkarshverma439/eyeauth` built from the `Dockerfile`.
- [ ] **[owner]** After the first image push, set the GHCR package visibility to public and link it to the
      repository.
- [ ] Add README badges once live: PyPI version, docs, OpenSSF Scorecard
      (`https://api.securityscorecards.dev/projects/github.com/utkarshverma439/EyeAuth/badge`).

## 4. Demo GIF / video

- [ ] **[owner]** Record a 10-20 second screen capture of the web app: sign up → Profile → Face ID set-up with
      a mask on → sign out → Face ID sign-in. Use **only your own face** (consent), crop out anything personal,
      keep it under ~5 MB (for example 960 px wide, 12-15 fps; `ffmpeg` + `gifski`).
- [ ] Optionally a second clip of the head-turn challenge and of a photo being refused.
- [ ] Save as `docs/assets/demo.gif` and put it near the top of the README. (`.gitignore` allows images under
      `docs/`; check `*.gif` is not ignored.)

## 5. Announce (honest framing)

Suggested one-line pitch:

> Auvora EyeAuth: an open-source (Apache-2.0) Python framework that signs you in from the eye region, so it still
> works with a mask. Passive liveness plus a head-turn challenge, calibrated thresholds, encrypted templates. It is
> a research prototype and the trained weights are not distributed (non-commercial upstream terms), but the full
> training pipeline is included.

Always include: research prototype, not independently security-tested; weights not distributed and
non-commercial; CelebA test 96.07% / 4.75% EER as the realistic figure, LFW 99.22% as an optimistic upper bound;
not yet evaluated on webcams, real masks, spoofs or demographic groups; Face ID (no user name) limited to 100
accounts.

| Where | How | Owner only |
|---|---|---|
| Hacker News | "Show HN: Auvora EyeAuth – open-source eye-region authentication that works with masks". Link to the repo, post a first comment with the motivation, how it works, the limits and the licensing caveat; reply to questions for the first few hours. Post on a weekday morning US time. | yes |
| r/MachineLearning | Use the `[P]` (project) tag. Lead with the distillation approach (full-face teacher → eye-band student), the person-disjoint evaluation and the honest comparison with the full-face teacher (4.75% vs 3.25% EER). | yes |
| r/computervision | Focus on the pipeline: two-point alignment, eye-band masking, liveness, threshold calibration for 1:N. | yes |
| r/Python | Focus on the package: ONNX Runtime inference, CLI, web app, tests, tooling. Check the subreddit's self-promotion rules (some require a showcase thread). | yes |
| dev.to | A longer write-up: "How I built mask-tolerant face sign-in from the eye region", with diagrams from `docs/ARCHITECTURE.md` and the limits section. | yes |
| LinkedIn | Short post with the social preview image and demo GIF, link to the repo and docs; mention licensing. | yes |
| X | Thread: 1) what and why + GIF, 2) how it works diagram, 3) accuracy with caveats, 4) privacy and licensing, 5) link. | yes |

Do not buy stars, use star-for-star schemes or post the same text to many communities at once; spread posts over
a week or two and engage with feedback.

## 6. Listings and indexes

- [ ] **[owner]** **Hugging Face:** only if a model with clear redistribution rights ever exists (for example a full
      retrain on commercially licensed inputs, see `models/README.md`), publish it with a model card based on
      `docs/model-card.md`, including licence, training data and evaluation caveats. Do **not** upload
      `eyeband_ir50_v0.1` or derivatives of AdaFace/WebFace, CelebA or InsightFace models.
- [ ] **Papers with Code / arXiv:** only if you write a technical report; link the code and keep the protocol and
      caveats from `docs/results/results.md`.
- [ ] **Awesome lists:** open pull requests to relevant curated lists (for example lists on face recognition,
      biometrics, anti-spoofing or computer vision). Follow each list's contribution rules and describe the project
      in one neutral sentence with the "research prototype" note.
- [ ] **Zenodo** (optional): enable the GitHub integration to mint a DOI per release; `CITATION.cff` provides the
      metadata.
- [ ] **PyPI** page: the README renders there; check that relative links and images work or use absolute URLs.

## 7. After launch

- [ ] Answer issues and discussions quickly in the first two weeks; label `good first issue` items.
- [ ] Release cadence: patch releases (`1.0.x`) for fixes as needed; a minor release (`1.x.0`) roughly every 6-8
      weeks with a changelog entry and short notes. Keep the API stable within 1.x.
- [ ] Keep `CHANGELOG.md`, `CITATION.cff`, `codemeta.json`, `llms.txt` and `llms-full.txt` in step with each
      release.
- [ ] Watch the OpenSSF Scorecard and Dependabot PRs; merge dependency updates after CI passes.
