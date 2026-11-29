import configparser
from unittest.mock import Mock

from pynbody import configuration


def test_bundled_config_is_read_as_utf8(monkeypatch, tmp_path):
    # The UTF-8 bytes for é are also valid GBK, but decode to a different character.
    config_file = tmp_path / "default_config.ini"
    config_file.write_text("[example]\nvalue = é\n", encoding="utf-8")
    monkeypatch.setattr(configuration, "__file__", str(tmp_path / "configuration.py"))

    # Simulate a GBK default without changing the shared io module.
    local_io = Mock(wraps=configparser.io)
    local_io.text_encoding.side_effect = (
        lambda encoding: "gbk" if encoding is None else encoding
    )
    monkeypatch.setattr(configparser, "io", local_io)

    parser = configuration._get_config_parser_with_defaults()

    assert parser.get("example", "value") == "é"
