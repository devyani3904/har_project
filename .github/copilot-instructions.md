<!-- Auto-generated guidance for AI coding agents. Keep concise and repo-specific. -->
# Copilot instructions for this repository

Purpose: give AI agents the minimal, actionable context needed to be productive in this repo.

- **Repo snapshot:** Contains a single file `har.py` whose contents are a short shell snippet:
  ```
  mkdir har_project
  cd har_project
  code .
  ```
  Treat `har.py` as a placeholder scaffold note, not a Python module. See `har.py` for the exact lines.

- **Big picture:** This repository has a virtual environment with Python 3.14.0 and data science libraries (numpy, pandas, scikit-learn, matplotlib, seaborn, streamlit) installed. TensorFlow is not compatible with Python 3.14; use Python 3.11 or earlier for TensorFlow. Dependencies are listed in `requirements.txt`. The repo is still minimal, with `har.py` as a scaffold note. Any non-trivial change should be proposed before implementation.

- **Primary entry / examples:** `har.py` is the only file. Reference it directly when explaining changes.

- **What an agent should do first:**
  1. Read `har.py` and acknowledge that it contains shell commands (not runnable Python).
 2. Ask the repository owner or PR author a clarifying question before adding new source files or dependencies (e.g., "Do you want a Python package scaffold or a single script?").

- **When implementing features:**
  - If you add Python code, create a minimal packaging surface: add `requirements.txt` (or `pyproject.toml`) and a `README.md` describing how to run the code.
  - Prefer a `src/` layout if you expect to expand into a package, e.g. `src/har_project/`.
  - Add a simple runnable entrypoint and document it in `README.md`.

- **Running & testing notes (discoverable facts):**
  - There are no test files; do not assume a test runner exists.
  - There are no CI configs; do not add CI without asking.

- **Conventions & style expectations (inferred):**
  - Keep changes minimal and clearly described in the PR description.
  - When proposing scaffolding (project layout, deps), show the exact files to be added and the commands to run them.

- **Examples of safe agent actions:**
  - Propose a patch that adds `README.md` and `requirements.txt` and show a short usage snippet.
  - Implement a small PoC in `src/` and include a one-line run command in the `README.md`.

- **What to never assume:**
  - Do not assume this is a Python project with external dependencies beyond what's in `requirements.txt` (currently numpy, pandas, scikit-learn, matplotlib, seaborn, streamlit, tensorflow – note: tensorflow requires Python <=3.12).
  - Do not modify or delete `har.py` without explaining why; it's an explicit scaffold note from the author.

If anything in this file is unclear or you want the agent to behave differently (e.g., auto-scaffold without asking), reply with the preferred policy and I will update these instructions.
