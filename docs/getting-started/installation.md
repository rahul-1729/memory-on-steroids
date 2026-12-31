# Installation

This guide explains how to install **Memory on Steroids** in an existing Python project or set up the repository for development.

## 1. Requirements

| Requirement | Version |
|---|---|
| Python | 3.12 or newer |
| Package installer | `pip` or `uv` |
| Operating system | Any platform supported by the required Python version and NumPy |

The package declares Python `>=3.12` and has NumPy as a runtime dependency.

You do not need to install an LLM provider, agent framework, or vector database to use the core package. Those integrations are application-specific and are not bundled as mandatory dependencies.

## 2. Install from PyPI

### Using pip

Install the published package into the active Python environment:

```bash
python -m pip install memory-on-steroids
```

If your system has multiple Python installations, use the Python interpreter that belongs to the environment in which you want to install the package.

### Using uv

Add the package to a project managed by `uv`:

```bash
uv add memory-on-steroids
```

`uv add` records the dependency in the project's configuration and updates its lockfile.

## 3. Verify the installation

Check that Python can import the package and read its version:

```bash
python -c "import memory_on_steroids; print(memory_on_steroids.__version__)"
```

The import name uses underscores (`memory_on_steroids`), while the distribution name used by package installers uses hyphens (`memory-on-steroids`).

For the initial published release, the expected version is:

```text
0.1.0
```

If the import fails, verify that the package was installed into the same Python environment used to run the command.

## 4. Create an isolated environment

An isolated environment helps prevent project dependencies from conflicting with packages installed for other projects.

### With Python's built-in `venv`

Create an environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Then install the package:

```bash
python -m pip install memory-on-steroids
```

If PowerShell blocks activation because of the local execution policy, follow your organization's policy or use the environment's interpreter directly:

```powershell
.venv\Scripts\python.exe -m pip install memory-on-steroids
```

### With uv

For a new project:

```bash
uv init my-memory-project
cd my-memory-project
uv add memory-on-steroids
```

For an existing project, run `uv add memory-on-steroids` from the directory containing its `pyproject.toml`.

## 5. Install from source for development

Use a source checkout when you want to contribute, inspect the implementation, or test local changes.

Clone the repository:

```bash
git clone https://github.com/vichleet/memory-on-steroids.git
cd memory-on-steroids
```

Synchronize the project and its development dependency group:

```bash
uv sync --group dev
```

This creates or updates the project environment using the dependencies declared in `pyproject.toml` and the lockfile.

Run the test suite:

```bash
uv run pytest
```

Run Ruff:

```bash
uv run ruff check
```

Build the distribution packages:

```bash
uv build
```

The build artifacts are written to the `dist/` directory.

> Run tests and quality checks before submitting changes. A successful local build does not, by itself, verify that a package can be published or installed on every supported platform.

## 6. Install a local checkout into another environment

If you are developing the library and want another local project to use your working copy, install the checkout in editable mode:

```bash
python -m pip install -e path/to/memory-on-steroids
```

Replace `path/to/memory-on-steroids` with the path to your local repository.

Editable installation makes changes to the source package visible to the environment without reinstalling the project after every source edit. It does not replace the need to run tests.

## 7. Common installation issues

### `ModuleNotFoundError: No module named 'memory_on_steroids'`

The package may have been installed into a different Python environment.

Check the interpreter:

```bash
python --version
python -m pip show memory-on-steroids
```

On Windows, also check which executable is being used:

```powershell
Get-Command python
```

If you use `uv`, prefer running the command through the project environment:

```bash
uv run python -c "import memory_on_steroids; print(memory_on_steroids.__version__)"
```

### Python version is too old

The project requires Python 3.12 or newer. Check the active interpreter:

```bash
python --version
```

Select a supported interpreter and recreate or update the virtual environment if necessary.

### Dependency resolution or installation fails

The project declares `numpy>=2.5.5`. Check that your package index can resolve a version satisfying that requirement and that your Python/platform combination is supported.

With `pip`, inspect the environment and retry with the selected interpreter:

```bash
python -m pip install --upgrade pip
python -m pip install memory-on-steroids
```

With `uv`, inspect the resolver output from:

```bash
uv add memory-on-steroids
```

Do not work around a dependency-resolution error by silently changing the package's declared dependency constraint. Confirm the intended compatibility range first.

### PowerShell cannot activate `.venv`

If activation is restricted by the machine's execution policy, you can invoke the environment's Python executable directly:

```powershell
.venv\Scripts\python.exe --version
.venv\Scripts\python.exe -m pip install memory-on-steroids
```

## 8. What installation provides

Installing the package provides the core memory-management components, including:

- structured memory models and memory types;
- the memory-store interface and in-memory store;
- retrieval and ranking abstractions, including BM25 and semantic ranking through an injected embedding provider;
- lifecycle strategies;
- adaptive lifecycle learning and adaptive-state storage;
- consolidation interfaces and workflow components;
- retrieval evaluation metrics;
- observability interfaces.

Installation does **not** automatically provide:

- durable storage for ordinary memory records;
- an LLM or agent execution runtime;
- a concrete embedding model or embedding API;
- a built-in LLM-based consolidation provider;
- automatic integration with a specific agent framework.

See the [Quickstart](quickstart.md) for a first working example and [Configuration](configuration.md) for the package's main configuration options.
