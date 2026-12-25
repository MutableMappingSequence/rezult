import importlib
from pathlib import Path

import rezult
import rezult.option as option_module
import rezult.result as result_module

from rezult import (
    Err,
    Nothing,
    Ok,
    Option,
    PanicError,
    Result,
    Some,
    UnwrapError,
    option_eval,
    option_flatten,
    option_transpose,
    optionally,
    panic,
    result_eval,
    result_flatten,
    result_transpose,
    resulty,
)


def test_root_exports() -> None:
    assert rezult.Ok is Ok
    assert rezult.Err is Err
    assert rezult.Result is Result
    assert rezult.Some is Some
    assert rezult.Nothing is Nothing
    assert rezult.Option is Option
    assert rezult.UnwrapError is UnwrapError
    assert rezult.result_eval is result_eval
    assert rezult.resulty is resulty
    assert rezult.option_eval is option_eval
    assert rezult.optionally is optionally
    assert rezult.panic is panic
    assert rezult.PanicError is PanicError
    assert rezult.option_flatten is option_flatten
    assert rezult.option_transpose is option_transpose
    assert rezult.result_flatten is result_flatten
    assert rezult.result_transpose is result_transpose


def test_submodules_are_not_shadowed() -> None:
    assert result_module.Result is Result
    assert option_module.Option is Option
    assert result_module.resulty is resulty
    assert option_module.optionally is optionally

    # ``rezult.panic`` is the function, not the module of the same name, so the
    # module has to be reached through the import machinery.
    panic_module = importlib.import_module("rezult.panic")
    assert panic_module.panic is panic
    assert panic_module.PanicError is PanicError


def test_py_typed_marker_exists() -> None:
    marker = Path(__file__).resolve().parents[1] / "src" / "rezult" / "py.typed"
    assert marker.is_file()
