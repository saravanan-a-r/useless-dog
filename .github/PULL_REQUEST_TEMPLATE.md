## What does this change?

<!-- A short description of the change and why it is needed. Link the issue if there is one. -->

## How was it tested?

<!-- Commands you ran, new/updated tests, manual checks in the browser, etc. -->

## Checklist

- [ ] `make lint` and `make test` pass locally
- [ ] New behaviour is covered by tests
- [ ] Docs (`README.md`, `docs/`) and `CHANGELOG.md` are updated if needed
- [ ] If the vocabulary, preprocessing rules or model architecture changed: the model was retrained and re-exported, and the browser preprocessing in `static/index.html` still matches the Python pipeline (`make test` checks this when Node.js is installed)
