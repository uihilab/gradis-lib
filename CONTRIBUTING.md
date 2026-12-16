# Contributing to gradis-lib

Bug reports, questions and pull requests are welcome.

## Issues

Open an issue at <https://github.com/uihilab/gradis-lib/issues> with the browser and GPU used,
the scenario or code that shows the problem, and what you expected.

## Pull requests

1. Fork the repository and branch from `main`.
2. Keep a change focused on one problem, and add or update tests in `tests/` where they apply.
3. Run `npm run typecheck` and `npm test` before opening the pull request (and `npm run shaders`
   if you edited `shaders/*.wgsl`).
4. Sign the Contributor License Agreement (below) when the bot asks.

## Contributor License Agreement

gradis-lib is released under the [PolyForm Noncommercial License 1.0.0](LICENSE), and the
Hydroinformatics Lab also offers it under commercial licenses. To make that possible, every
contributor signs the [gradis-lib Contributor License Agreement](CLA.md) once. You keep the
copyright in your work; the agreement grants the lab the right to include it in gradis-lib
under both kinds of license.

When you open your first pull request, the CLA Assistant bot comments with a link to the
agreement. To sign, reply on the pull request with:

    I have read the CLA Document and I hereby sign the CLA

The bot records your signature, and it covers your later pull requests as well. A pull
request cannot be merged until the check passes. If the check does not update, comment
`recheck`.

If you contribute as part of your job, make sure your employer or institution allows you to
sign the agreement.
