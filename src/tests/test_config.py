"""Configuration files and loading."""

from pathlib import Path

import pytest

from app.capture import Region
from app.config import SRC_DIR, load_puzzle_configs, load_yaml, resolve_path

REQUIRED_SECTIONS = ("hotkeys", "window", "solver", "input", "panel", "debug", "record")


def test_settings_have_every_section_and_a_panic_key(settings) -> None:
    for section in REQUIRED_SECTIONS:
        assert section in settings, section
    assert settings["hotkeys"]["panic"]


def test_every_puzzle_config_has_a_valid_region() -> None:
    for name, config in load_puzzle_configs().items():
        region = Region.from_config(config["region"])
        assert region.width > 0 and region.height > 0, name


def test_example_template_is_valid_but_not_loaded(tmp_path: Path) -> None:
    (tmp_path / "_draft.yaml").write_text("region: {x: 0, y: 0, width: 1, height: 1}\n")
    (tmp_path / "lockpick.yaml").write_text("display_name: Lockpick\n")
    assert list(load_puzzle_configs(tmp_path)) == ["lockpick"]
    example = load_yaml(SRC_DIR / "config" / "puzzles" / "_example.yaml")
    assert Region.from_config(example["region"]).width > 0


def test_yaml_root_must_be_a_mapping(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n")
    with pytest.raises(ValueError):
        load_yaml(path)


def test_resolve_path() -> None:
    assert resolve_path("data/captures") == SRC_DIR / "data" / "captures"
    assert resolve_path(Path("C:/absolute")) == Path("C:/absolute")
