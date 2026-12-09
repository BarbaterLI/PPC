---
title: "Extension Dev Tutorial Is Live"
date: 2026-12-09
tags: [tutorial, extensions]
excerpt: "Three parts end to end: scaffold with ppc ext create, write a ppc.tts.v1 backend, pass the security scan and ship."
---

The recurring question "how do I add a feature to PPC" now has a proper answer beyond forking: the **`.ppcext` ecosystem** — with a three-part official tutorial.

## The map

1. **[Your first extension](/en/docs/extensions)**: scaffold in one command with `ppc ext create`; manifest.yml field by field; how to declare the 8 permissions; mounting CLI subcommands (fanqie's 7 commands are the template)
2. **[Writing a TTS backend](/en/docs/ext-tts)**: the six-method `ppc.tts.v1` protocol; an 80-line minimal implementation wrapping an OpenAI-compatible service; why the error trio (NetworkError / TransientError / PermanentError) drives retry behavior
3. **[Sandbox, security & publishing](/en/docs/ext-ref)**: the install-time scanner's red lines (eval / exec / pickle / shell=True); strict / warn / allow sandbox levels; single-source packaging — the directory is the truth, `build_ext_zip.py` rebuilds the zip

## Why it's worth learning

- **Zero registration code**: `tts_backend` extensions auto-register into the backend registry, auto-unregister on unload
- **Host-guaranteed compatibility**: plugins use the `src/cli/extension_api.py` seam (`console` / `ColorTokens` / `get_icon`); host refactors never break you
- **Three real templates in-repo**: fanqie (tool integration + WebUI page), balcon (external exe), blb2txt (34 e-book formats) — all production code

## Start here

```bash
ppc ext create my_extension    # scaffold + package in one step
ppc ext install ./my_extension.ppcext.zip
ppc ext list                   # seeing it listed = you're in
```

Built something? Open a PR adding your link to the README, or show it off in an issue. What capability should be "extension-ized" next? [Wish away](https://github.com/BarbaterLI/PPC/issues).
