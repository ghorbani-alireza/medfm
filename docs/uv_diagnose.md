# Diagnosing uv setup problems

Fixes for problems seen while creating the environment with
`uv sync --locked --group notebook` (see the [README](../README.md)).

## `uv: command not found`

If uv is not installed, use the [official installer](https://docs.astral.sh/uv/getting-started/installation/). For Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

If uv is installed but the terminal cannot find it:

```bash
source "$HOME/.local/bin/env"
uv --version
```

## `No locks available` during installation or model download

On servers with this error, from the project directory, run:

```bash
export MEDFM_CACHE="$(mktemp -d /tmp/medfm-cache-XXXXXXXX)"
export UV_CACHE_DIR="$MEDFM_CACHE/uv"
export TABPFN_MODEL_CACHE_DIR="$MEDFM_CACHE/tabpfn"
export HF_HOME="$MEDFM_CACHE/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export UV_LINK_MODE=copy

uv sync --locked --group notebook
```
