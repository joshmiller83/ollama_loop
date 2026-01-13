import os
import json
import pathlib
import pytest
from click.testing import CliRunner
import requests_mock
from ollama_loop.main import main, OLLAMA_GENERATE_URL, OLLAMA_TAGS_URL, save_config, APP_NAME
import click

@pytest.fixture
def runner():
    return CliRunner()

@pytest.fixture
def mock_ollama():
    with requests_mock.Mocker() as m:
        yield m

@pytest.fixture
def mock_config(tmp_path):
    # Determine the config path that the app will use
    # We need to mock click.get_app_dir to return our tmp_path
    # But patching click might be hard. 
    # Instead, we can set the env var CLICK_APP_DIR if supported, 
    # but standard click doesn't respect it easily for get_app_dir.
    # So we will patch the 'get_config_path' in main if possible, 
    # or just use 'fs' isolation from CliRunner if it handles it.
    
    # CliRunner isolates file system, but 'click.get_app_dir' typically points to the real user config dir.
    # We should patch 'ollama_loop.main.get_config_path' to return a path in our tmp_path.
    pass

def test_process_replace_mode(runner, mock_ollama, tmp_path, monkeypatch):
    # Patch config path to use tmp_path
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    
    # Save a default model
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    # Setup input directory
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "test.txt"
    input_file.write_text("Original Content")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "Generated Response"})
    
    # Run
    result = runner.invoke(main, [str(input_dir), "--prompt", "Summarize", "--mode", "replace"])
    
    # Assert
    assert result.exit_code == 0
    output_file = input_dir / "ollama_loop" / "test.txt"
    assert output_file.exists()
    assert output_file.read_text() == "Generated Response"
    
    # Verify API call
    assert mock_ollama.called
    history = mock_ollama.request_history[0]
    payload = json.loads(history.text)
    assert payload["prompt"] == "Summarize\n\nOriginal Content"
    assert payload["model"] == "test-model"

def test_process_append_mode(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "note.md"
    input_file.write_text("# Title")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "## Summary"})
    
    result = runner.invoke(main, [str(input_dir), "--prompt", "Analyze", "--mode", "append"])
    
    assert result.exit_code == 0
    output_file = input_dir / "ollama_loop" / "note.md"
    assert output_file.read_text() == "# Title\n\n## Summary"

def test_process_prepend_mode(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "code.py"
    input_file.write_text("print('hello')")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "# Explanation"})
    
    result = runner.invoke(main, [str(input_dir), "--prompt", "Explain", "--mode", "prepend"])
    
    assert result.exit_code == 0
    output_file = input_dir / "ollama_loop" / "code.py"
    assert output_file.read_text() == "# Explanation\n\nprint('hello')"

def test_skip_non_text_files(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    # Create a binary file (simulated with invalid utf-8 byte)
    binary_file = input_dir / "image.png"
    binary_file.write_bytes(b'\x80\x81')
    
    # Create a normal file too
    text_file = input_dir / "text.txt"
    text_file.write_text("Hello")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "Hi"})
    
    result = runner.invoke(main, [str(input_dir), "--prompt", "Test"])
    
    assert result.exit_code == 0
    assert "Skipped (Not a text file)" in result.output
    
    # Binary file shouldn't be in output
    assert not (input_dir / "ollama_loop" / "image.png").exists()
    # Text file should be
    assert (input_dir / "ollama_loop" / "text.txt").exists()

def test_skip_directories_and_hidden(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "subfolder").mkdir()
    (input_dir / ".hidden").write_text("secret")
    (input_dir / "visible.txt").write_text("content")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "ok"})
    
    result = runner.invoke(main, [str(input_dir), "--prompt", "Test"])
    
    assert result.exit_code == 0
    assert (input_dir / "ollama_loop" / "visible.txt").exists()
    assert not (input_dir / "ollama_loop" / ".hidden").exists()
    assert not (input_dir / "ollama_loop" / "subfolder").exists()

def test_api_failure_handling(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "test.txt"
    input_file.write_text("content")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, status_code=500)
    
    result = runner.invoke(main, [str(input_dir), "--prompt", "Test"])
    
    assert result.exit_code == 0
    assert "Failed (API Error)" in result.output
    assert not (input_dir / "ollama_loop" / "test.txt").exists()

def test_interactive_model_selection(runner, mock_ollama, tmp_path, monkeypatch):
    # Mock config path
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    
    # Ensure config does not exist
    if config_file.exists():
        config_file.unlink()

    # Mock fetching tags
    mock_ollama.get(OLLAMA_TAGS_URL, json={"models": [{"name": "llama3:latest"}, {"name": "codellama:latest"}]})
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "ok"})
    
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "test.txt"
    input_file.write_text("content")
    
    # Interactive input: 2 (select codellama), y (save default)
    result = runner.invoke(main, [str(input_dir), "--prompt", "Test"], input="2\ny\n")
    
    assert result.exit_code == 0
    assert "Fetching available models from Ollama..." in result.output
    assert "1. llama3:latest" in result.output
    assert "2. codellama:latest" in result.output
    assert "Configuration saved." in result.output
    assert "Using model: codellama:latest" in result.output
    
    # Verify it was saved
    with open(config_file, 'r') as f:
        config = json.load(f)
        assert config['default_model'] == "codellama:latest"

def test_cli_overrides_config(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    
    # Save a default
    with open(config_file, 'w') as f:
        json.dump({"default_model": "saved-model"}, f)
        
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "ok"})
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "test.txt"
    input_file.write_text("content")
    
    # Run with explicit model
    result = runner.invoke(main, [str(input_dir), "--prompt", "Test", "--model", "cli-model"])
    
    assert result.exit_code == 0
    assert "Using model: cli-model" in result.output
    
    # Verify API used the override
    history = mock_ollama.request_history[0]
    payload = json.loads(history.text)
    assert payload['model'] == "cli-model"