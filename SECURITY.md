# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 1.0.x | yes |
| < 1.0 | no |

EyeAuth 1.0 includes passive liveness, an adaptive head-turn challenge, replay (frozen-frame) detection and
virtual-camera blocking. It has **not** had independent security or presentation-attack testing, and the reference
model is research-only. Do not use it as the only authentication factor for sensitive data.

## Reporting a vulnerability

Report vulnerabilities **privately** through GitHub: open the repository's **Security** tab and choose **Report a
vulnerability** (private vulnerability reporting). If that is unavailable, open a
public issue that says only "security contact requested", without any details, and the maintainer will reach out.

Do **not** put vulnerability details in a public issue. Include:
- affected version / commit and component (`eyeauth/inference.py`, `eyeauth/auth/`, the web app, training code, …);
- steps to reproduce, using synthetic data only (never real biometric data);
- impact, as you understand it.

We aim to acknowledge reports within 7 days and to agree on a disclosure date with you. Coordinated disclosure
is normally within 90 days. We will credit you if you wish.

## In scope

- Code execution, path traversal or unsafe deserialisation in EyeAuth code.
- Flaws in encrypted model handling, integrity checks or key handling.
- Ways to make `EyeBand` accept a tampered model or return a wrong decision without a malformed input.
- Bypasses of the web app's protections: Host/Origin checks, rate limits, sessions and cookies, lockouts, capture
  sessions (for example reusing or hijacking a capture across workers).
- Bypasses of the head-turn challenge, frozen-frame detection or virtual-camera blocking that work with a **flat**
  photo, a screen or a simple injected stream.
- Leaks of biometric data, keys or embeddings through logs, errors or files.

## Out of scope

- Presentation attacks with 3D masks or skilled, high-quality video replay: EyeAuth does not claim to resist them.
- Passive liveness scores on a single frame (decisions are made over a window of frames).
- Accuracy limits documented in the README.
- Vulnerabilities in third-party dependencies; report those upstream. Tell us too if EyeAuth is affected.

## Guidance for deployers

- Verify model files with `EYEAUTH_MODEL_SHA256`. Keep `EYEAUTH_MODEL_KEY` in a secrets manager, never in code,
  images or logs.
- Store embeddings encrypted and access-controlled. Treat them as biometric personal data.
- Keep `active_liveness` on (the default), run behind HTTPS with `EYEAUTH_COOKIE_SECURE=1`, and set
  `EYEAUTH_ALLOWED_HOSTS`.
- Combine EyeAuth with a second factor for sensitive data.
- Work through the production checklist in [deploy/README.md](deploy/README.md#production-checklist).
- Keep dependencies (onnxruntime, opencv, cryptography, FastAPI, uvicorn, psycopg, redis) and the base images up to
  date; Dependabot is configured for this repository.
