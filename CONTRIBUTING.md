# Contributing to Gegen

Thanks for helping. Gegen is open source under the **GNU Affero General Public License v3.0** (see `LICENSE`):
anyone can use, change and host it, and anyone who runs a changed version as a network service must offer its
source to that service's users.

## Contributor licence agreement

The project is also offered as a hosted service and may be licensed commercially to organisations that cannot
use AGPL software. That is only possible if the project maintainer (the owner of this repository) can license
every part of the code. So before a contribution is merged, you agree to the following by adding the sign-off line
below to your pull request.

1. **You keep your copyright.** This is a licence, not a transfer of ownership.
2. **Licence to the maintainer.** You grant the project maintainer a perpetual, worldwide, non-exclusive,
   royalty-free, irrevocable licence to use, copy, modify, distribute and sublicense your contribution, under the
   AGPL-3.0 **or under any other licence, including proprietary ones**.
3. **Patent licence.** If your contribution is covered by patents you can license, you grant the same rights under
   them, for your contribution as submitted and combined with gegen.
4. **It is yours to give.** The contribution is your original work, or you have the right to submit it under these
   terms (for example, your employer allows it). You identify any third-party code it contains and that code's licence.
5. **The project stays open.** Every contribution you make will also remain available under the AGPL-3.0 in this
   repository.

Add this line to the description of your pull request:

```
I agree to the Gegen contributor licence agreement in CONTRIBUTING.md for this contribution.
```

Pull requests without it can't be merged.

## Third-party code and models

- Only bring in code under licences compatible with the AGPL-3.0 (MIT, BSD, Apache-2.0, LGPL, GPL-2.0-or-later,
  GPL-3.0, AGPL-3.0). Say which licence in the pull request; the maintainer cannot relicense it, so it may be kept
  out of the commercial edition.
- Do not add model weights trained on data whose terms forbid commercial use (for example SoccerNet videos, which
  are licensed for research only).
- Do not commit match footage: test videos are for local use only.

## Development

See the README for running the pipeline, the fast benchmark loop (`python -m gegen.iterate`), the tests in
`tests/`, and the web app in `web/`. Changes to detection or event rules should show their effect on both
benchmark matches; log experiments in `reports/overnight_benchmark.md`.

*This agreement is a plain-language draft; have it reviewed by a lawyer before relying on it commercially.*
