# Plugins that are installed separately

LumaCryst itself is BSD-3-Clause and never depends on GPL software. Two features
rest on GPL-licensed tools, so they are **separate packages with their own licence**,
installed only by those who want them:

| Package | Adds | Rests on | Licence |
|---|---|---|---|
| `lumacryst-abtem` | Analyze → TEM / STEM Image (H11) | [abTEM](https://github.com/abTEM/abTEM) | GPL-3.0-or-later |
| `lumacryst-boltztrap` | Electronic → Transport (L02) | [BoltzTraP2](https://gitlab.com/sousaw/BoltzTraP2) | GPL-3.0-or-later |

Install one next to LumaCryst and it appears in the ribbon and under Help → Plugins.
From the source:

```bash
pip install ./plugins/lumacryst-abtem
pip install ./plugins/lumacryst-boltztrap
```

Once they are published on PyPI (`docs/publishing.md`), `pip install lumacryst-abtem
lumacryst-boltztrap` does the same, and the installed app offers them under
**Help → Add-ons**.

Neither is part of `pip install lumacryst`, of `lumacryst[all]`, or of the installers.
Each uses only `lumacryst.api`, the public plugin interface.
