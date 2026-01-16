# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-01-13
### Added
- Initial project scaffolding.
- Basic documentation (README.md, Changelog.md).
- CLI arguments for output mode (`--mode`: replace, append, prepend).
- Core functionality: Process files, call Ollama API, save results to `ollama_loop` directory.
- Comprehensive test suite.
- Dynamic model selection: Fetches models from Ollama, supports interactive selection, and saves user preference.
- File sorting: Control processing order with `--sort` (asc/desc).
- Context window: Include previous/next file content in the prompt with `--context` lines.
- `combine` command: Consolidate text files in a folder into a single file.

