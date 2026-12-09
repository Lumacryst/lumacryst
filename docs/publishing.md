# Publishing to PyPI

Nothing here happens by itself. Publishing is public and permanent: once a version
is on PyPI anyone can download it, and that version number can never be uploaded
again, even after deleting it. Do it when the repository is public, or when you are
content for the code to be.

There are three projects:

| PyPI project | What it is | Licence |
|---|---|---|
| `lumacryst` | The program | BSD-3-Clause |
| `lumacryst-abtem` | Plugin: TEM / STEM images with abTEM | GPL-3.0-or-later |
| `lumacryst-boltztrap` | Plugin: Boltzmann transport with BoltzTraP2 | GPL-3.0-or-later |

## Once: tell PyPI that this repository may publish

1. Make an account at <https://pypi.org> and turn on two-factor authentication.
2. Under *Your account → Publishing*, add a **pending publisher** for each of the
   three project names, with:
   - Owner: `Lumacryst`
   - Repository: `lumacryst`
   - Workflow: `publish.yml`
   - Environment: `pypi`
3. In the GitHub repository, *Settings → Environments → New environment*, name it
   `pypi`. Adding yourself as a required reviewer there means every upload waits
   for your approval.

No password or token is stored: PyPI trusts the workflow run itself.

## Each time

1. `lumacryst`: publish the GitHub release first, so the tag exists. Then *Actions →
   Publish to PyPI → Run workflow*, choose the **tag** (not `main`) as the branch,
   choose `lumacryst`, type `publish`. The workflow refuses to run from anything
   but the tag of the version in the source.
2. Plugins: the same, choosing `plugins`. Raise the `version` in
   `plugins/*/pyproject.toml` first if that version is already on PyPI.

Publish `lumacryst` before the plugins: both plugins require it.

## After the plugins are on PyPI

Set `PLUGINS_ON_PYPI = True` in `src/lumacryst/core/addons.py`. From the next
release, **Help → Add-ons** offers the two plugins, and

```bash
pip install lumacryst-abtem lumacryst-boltztrap
```

works for a pip install. Until then the window does not list them, because pip
could not find them.

In the installed app a plugin is installed without its requirements, after the
library it wraps: its one other requirement is LumaCryst, which the app already
is. BoltzTraP2 publishes only its source, so the transport plugin needs a C++
compiler on the user's machine; it cannot be shipped in the installers because it
is GPL.
