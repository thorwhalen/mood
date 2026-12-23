# About this build

This documentation was built on **2026-12-23 19:28 UTC** from commit 5e1a1bd on branch main, for **mood 0.0.20** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 5e1a1bd3f6f67bb99f02942645b242015e78eb38 |
| Branch              | main                                     |
| Tags at this commit | 0.0.20                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/mood       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/mood                                                               |
| Run          | 51418477980                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | f2fad08f6bb0b3fb04ce00821e4042a443cecc7e (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #923144                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.0.20, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/mood && cd mood
git checkout 5e1a1bd3f6f67bb99f02942645b242015e78eb38
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
