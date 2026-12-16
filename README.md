# Coupons and prices in Ben & Jerry's household purchase data

**Work in progress:** a Python rebuild of a 2020 class project. The original R scripts and report are in [`original-2020/`](original-2020/), and the analysis plan, written before any results, is in [`docs/analysis_plan.md`](docs/analysis_plan.md).

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync                    # Python 3.13 and the exact package versions
uv run icecream fetch      # download the data once (checksum-pinned)
uv run icecream validate   # check it against the data contract
uv run pytest              # tests (offline)
```

## License

[MIT](LICENSE)
