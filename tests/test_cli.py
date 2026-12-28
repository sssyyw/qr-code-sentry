from qr_code_sentry.cli import EXIT_ERROR, EXIT_OK, main


def test_help_lists_commands(capsys):
    assert main([]) == EXIT_OK
    out = capsys.readouterr().out
    for command in ("scan", "download-model", "train", "evaluate", "export", "download-data"):
        assert command in out


def test_unknown_command(capsys):
    assert main(["nope"]) == EXIT_ERROR
    assert "unknown command" in capsys.readouterr().err


def test_missing_file(capsys, tmp_path):
    assert main(["scan", str(tmp_path / "missing.pdf")]) == EXIT_ERROR
    assert "file not found" in capsys.readouterr().err
