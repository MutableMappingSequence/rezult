import doctest
import importlib
from types import ModuleType

import pytest


@pytest.mark.parametrize("name", ["rezult.result", "rezult.option", "rezult.panic"])
def test_module_doctests(name: str) -> None:
    module: ModuleType = importlib.import_module(name)
    outcome = doctest.testmod(module, verbose=False)
    assert outcome.failed == 0
    assert outcome.attempted > 0
