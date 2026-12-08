# Feature Flags

Flags are compiled into `src/grok_search/features.py`; there is no runtime registry service.
Registry edits are code changes, so they ship and get reviewed with the package.

## Stages

| Stage | Meaning |
| --- | --- |
| `experimental` | Prototype; may change or disappear. Not production-safe. |
| `under-development` | Incomplete behaviour. Not production-safe. |
| `stable` | Supported; default-on is allowed. |
| `deprecated` | Still resolves, scheduled for removal. |
| `removed` | Inert: resolves `False`, never raises, default ignored. |

## Precedence

Compiled `default_enabled` < repo-root `.features.local.json` (git-ignored, flat JSON keyed
by flag key) < the session environment variable named by the flag's `key`.

## Values

`1/true/yes/on` enable and `0/false/no/off` disable, case-insensitive with whitespace
stripped. A blank value resolves to disabled, matching the pre-registry behaviour. Any other
value raises `ValueError` naming the variable without echoing the value.

This fail-closed parse is intentional. Before FF-01, `Config.tavily_enabled` /
`Config.firecrawl_enabled` treated any token other than `true`/`1`/`yes` as false, so a
typo such as `TAVILY_ENABLED=maybe` silently disabled extras. After FF-01 the same value
raises when extras, `get_config_info`, or `web_search` resolve the flag. Fix the env var
rather than relying on the old silent-disable behaviour.

## Promotion and invariant

Flip `stage` to `stable` only after the flag has shipped default-on and been reviewed.
`check_invariant()` rejects an unknown stage, a duplicate id, a duplicate key, and a
`default_enabled=True` flag outside `stable`/`removed` unless listed in `EXCEPTIONS`.

## Production rule

With `GROK_SEARCH_ENV=production`, explicitly enabling an `experimental` or
`under-development` flag via env or local file raises `ValueError` naming the flag id, key,
and stage. Explicit disable is allowed; an unset or other value keeps development behaviour.

## Registry test coverage

`tests/test_features.py` and `tests/test_config_info.py` own flag-token, precedence, and
`get_config_info` coverage. Both use the `isolated_config` fixture, which deletes
`TAVILY_ENABLED` and `FIRECRAWL_ENABLED` before each test. Prefixing the whole suite with
those variables therefore does not exercise the registry:

    uv run --frozen --extra dev pytest -q tests/test_features.py tests/test_config_info.py

The four `TAVILY_ENABLED=0|1` / `FIRECRAWL_ENABLED=0|1` pytest prefixes only affect tests
that leave those variables in the process environment. They are not a substitute for the
registry file above.

Proposal: `projects/grok-search/architecture/2026-10-28-ff01-feature-flag-proposal.md`.
