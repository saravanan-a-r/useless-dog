# Security Policy

## Supported versions

Only the latest commit on the `main` branch receives security fixes.

## Reporting a vulnerability

Please **do not** open a public issue for security problems.

Report them privately through GitHub:
**Security tab -> "Report a vulnerability"**
(<https://github.com/saravanan-a-r/useless-dog/security/advisories/new>).

Please include:

* a description of the problem and its impact,
* steps to reproduce (or a proof of concept),
* the commit you tested against.

We aim to acknowledge reports within a few days. Once an issue is confirmed we
will work on a fix and coordinate disclosure with you.

## Scope notes

* The demo server (`server.py`) is meant for local use and demos. It has no
  authentication, keeps one global "dog state" shared by all clients, and
  should not be exposed to the public internet as-is.
* The frontend loads `onnxruntime-web` from the jsDelivr CDN at a pinned
  version (`1.20.1`).
* Checkpoints are loaded with `torch.load` (`DogEmotionModel.load`). Only load
  checkpoints that you trained yourself or that come from a source you trust.
