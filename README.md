# ollama_loop

A simple Python-powered CLI to process files in a folder using Ollama.

## Overview

`ollama_loop` takes a directory path and a prompt, then sends each file's content along with the prompt to an Ollama model.

The tool creates an `ollama_loop` directory inside the target folder to store the results. The response for each file is saved with the original filename. You can choose how the response is saved relative to the file's content:

- **replace** (default): Save only the model's response.
- **append**: Append the response to the end of the original file content.
- **prepend**: Prepend the response to the beginning of the original file content.

## Installation

(Coming soon)

## Usage

To process files in a directory:

```bash
ollama-loop /path/to/folder -p "Summarize this file"
```

### Options

- `--prompt` / `-p` (Required): The prompt to send to Ollama.
- `--model` / `-m` (Optional): The Ollama model to use. If not specified, the tool will look for a saved default or ask you to select one.
- `--mode` (Optional): Output mode (`replace`, `append`, `prepend`). Defaults to `replace`.

## Configuration

The tool automatically saves your preferred model selection. If you run the command without specifying a model and no default is saved, it will fetch available models from your running Ollama instance and ask you to choose one. You can choose to save this selection as your default.

Configuration is stored in your system's standard application data directory (e.g., `~/.config/ollama_loop/config.json` on Linux/macOS).
