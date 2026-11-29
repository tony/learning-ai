# AGENTS.md

Personal, hands-on curriculum for learning AI concepts in Python: numbered
lesson modules with doctests, type hints, and a runnable CLI, built one
concept at a time from stdlib up to earned libraries.

Follow the conventions already in the tree, and keep a change scoped to what
was asked for.

## What is here

| Path                        | What it is                                         |
| ---------------------------- | --------------------------------------------------- |
| `src/`                       | Lesson modules (e.g. `src/001_intro.py`); the curriculum itself. Empty except `.gitkeep` until the first lesson is copied in. |
| `notes/lesson_template.py`   | Authoritative runnable template every lesson copies from. |
| `notes/LESSON_TEMPLATE.md`   | What to edit in a new lesson, and its quality gates. |
| `notes/lesson_plan.md`       | Curriculum order, prerequisites, and per-lesson scope. |
| `notes/libs/`                | Reference notes on library usage patterns.         |
| `.github/workflows/tests.yml`| CI: ruff check, ruff format --check, ty, pytest. |
| `pyproject.toml`             | Project metadata; ruff, ty, and pytest config.   |

## Which policy applies

- Documentation, user-facing text, commit messages, docstrings, and source
  comments: [.github/WRITING.md](.github/WRITING.md)
- Environment, the gates, tests, and pull requests:
  [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md)

Each of those is the single home for its subject. Where a rule seems to be
stated twice, the file listed above is the one that governs.

## Change discipline

- Make the smallest coherent change that solves the verified problem; keep
  unrelated cleanup out of it.
- Reuse an existing file, helper, API, or test before adding a new one.
- Add a file only for a durable boundary — a distinct responsibility,
  independent reuse, or splitting an oversized module — not for a single-use
  helper or a one-line re-export.
- Add a doctest for every function and method; add a working example before
  claiming a lesson is done.
- A passing gate is evidence only once it has been shown capable of failing.
  Pair a new test with a deliberate break that proves it bites.

New lessons start from `notes/lesson_template.py`; lesson implementations
live only in `src/`. `notes/` is reference material — templates and
planning — never lesson code. `./scripts/typecheck` and `requires-python
>=3.14,<4.0` apply to the lessons and the runnable template.

## Python typing

Give callers the most precise signature that covers supported behavior. Use
`object` for a parameter only when every value is valid or when the function
accepts unknown input for validation. Narrow unknown values before using them.
Reserve `Any` for an inherently dynamic interface where Python cannot express
the input contract. Explain the reason there and keep unchecked values out of
the rest of the API.

Before weakening a type, inspect real callers and try a precise alternative.
A union can describe known alternatives, a protocol can name the operations a
caller must provide, and a type parameter can preserve the relationship between
an input and its result. Try both a supported call and a plausible misuse with
ty. Check what downstream callers infer, whether the error is understandable,
and whether existing valid calls still work. Never widen a type, cast a value,
or suppress a diagnostic solely to make the checker pass.

## References

- `notes/lesson_plan.md` — curriculum order and prerequisites.
- [NumPy docstring convention](https://numpydoc.readthedocs.io/en/latest/format.html) —
  the dialect `ruff`'s `pydocstyle` rule enforces here.
