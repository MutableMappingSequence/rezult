from pathlib import Path

import pytest

from rezult import PanicError, panic, result_eval, resulty

PANIC_SOURCE = str(Path("rezult") / "panic.py")


def _stderr(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """Return the captured stderr lines, asserting nothing went to stdout."""
    captured = capsys.readouterr()
    assert captured.out == ""
    return captured.err.splitlines()


def _failure(capsys: pytest.CaptureFixture[str]) -> str:
    """Return the last stderr line, which reports the error."""
    return _stderr(capsys)[-1]


def test_panic_reports_default_error_and_code(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        panic("boom")

    assert info.value.code == -1
    lines = _stderr(capsys)
    assert lines[0] == "Traceback (most recent call last):"
    assert lines[-1].endswith("PanicError: boom")


def test_panic_without_message(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        panic()

    assert _failure(capsys).endswith("PanicError")


def test_panic_none_message_is_empty(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        panic(None)

    assert _failure(capsys).endswith("PanicError")


def test_panic_reports_the_call_site(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        panic("boom")

    report = "\n".join(_stderr(capsys))
    assert "test_panic.py" in report
    assert 'panic("boom")' in report
    assert PANIC_SOURCE not in report, "the frames inside panic() must not be reported"


def test_panic_custom_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        panic("boom", code=78)

    assert info.value.code == 78
    assert _failure(capsys).endswith("PanicError: boom")


def test_panic_custom_exception(capsys: pytest.CaptureFixture[str]) -> None:
    class ConfigError(Exception):
        pass

    with pytest.raises(SystemExit) as info:
        panic("missing DATABASE_URL", exception=ConfigError)

    assert info.value.code == -1
    assert _failure(capsys).endswith("ConfigError: missing DATABASE_URL")


def test_panic_custom_exception_and_code(capsys: pytest.CaptureFixture[str]) -> None:
    class ConfigError(Exception):
        pass

    with pytest.raises(SystemExit) as info:
        panic("missing DATABASE_URL", exception=ConfigError, code=2)

    assert info.value.code == 2
    assert _failure(capsys).endswith("ConfigError: missing DATABASE_URL")


def test_panic_keeps_exception_instances(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        panic(ValueError("bad config"))

    assert _failure(capsys).endswith("ValueError: bad config")


def test_panic_rejects_non_exception_types(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        panic("boom", exception="ValueError")  # type: ignore[arg-type]

    assert info.value.code == -1
    assert "TypeError: panic() expects an exception type" in _failure(capsys)


def test_panic_error_is_not_an_exception() -> None:
    assert issubclass(PanicError, BaseException)
    assert not issubclass(PanicError, Exception)


def test_panic_error_carries_its_message() -> None:
    error = PanicError("boom")
    assert error.args == ("boom",)
    assert str(error) == "boom"


def test_panic_escapes_except_exception(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        try:
            panic("boom")
        except Exception:  # pragma: no cover
            pytest.fail("panic() must not be caught by `except Exception`")

    assert _failure(capsys).endswith("PanicError: boom")


def test_result_eval_propagates_panic_error() -> None:
    def fail() -> None:
        raise PanicError("boom")

    with pytest.raises(PanicError):
        result_eval(fail)


def test_resulty_propagates_panic(capsys: pytest.CaptureFixture[str]) -> None:
    @resulty()
    def fail() -> None:
        panic("boom")

    with pytest.raises(SystemExit):
        fail()

    report = "\n".join(_stderr(capsys))
    assert "test_panic.py" in report
    assert report.endswith("PanicError: boom")


def test_resulty_propagates_system_exit() -> None:
    @resulty()
    def stop() -> None:
        raise SystemExit(2)

    with pytest.raises(SystemExit) as info:
        stop()

    assert info.value.code == 2
