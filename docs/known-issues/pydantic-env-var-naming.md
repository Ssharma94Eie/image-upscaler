# pydantic-settings env var naming

## Problem

You set an env var:

```bash
export UPSCALER_REMOTE_WORKER=http://gpu-vm:9000
```

You expect the field `remote_worker_url: str` in your settings to be
populated. It's not — `settings.remote_worker_url` is `""`.

## Cause

`pydantic-settings` builds the env var name from the **field name** plus
the `env_prefix`. The field is `remote_worker_url` (with `_URL` suffix);
the prefix is `UPSCALER_`. So the env var must be:

```
UPSCALER_ + REMOTE_WORKER_URL = UPSCALER_REMOTE_WORKER_URL
```

`UPSCALER_REMOTE_WORKER` (without `_URL`) does nothing.

## Fix

Either:

1. **Rename the env var** to match the field name:
   ```bash
   export UPSCALER_REMOTE_WORKER_URL=http://gpu-vm:9000
   ```

2. **Add an alias** so the field accepts the old name too:
   ```python
   remote_worker_url: str = Field(
       default="",
       validation_alias=AliasChoices("remote_worker_url", "remote_worker"),
   )
   ```

   Then both `UPSCALER_REMOTE_WORKER_URL` and `UPSCALER_REMOTE_WORKER` work.
   But this is confusing — pick one and stick with it.

## How to verify

```python
from app.config import settings
import os
print('field:', repr(settings.remote_worker_url))
print('env  :', repr(os.environ.get('UPSCALER_REMOTE_WORKER_URL')))
```

Both should be the same string. If `field == ''` and `env == 'http://...'`,
the env var name is wrong.

## Lesson

Pydantic-settings has no "alias" by default. The env var name is a strict
function of the field name + prefix. Don't expect flexibility.

If you need multiple names to work (e.g. during a migration), use
`AliasChoices` (pydantic v2) or `env_names` (pydantic v1).
