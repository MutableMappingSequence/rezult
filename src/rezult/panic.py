"""Rust-inspired panics: report an unrecoverable state and abort.

``Result`` and ``Option`` handle failures a caller can recover from. ``panic``
covers the opposite case: a state the program cannot continue from. It prints
the error the way an uncaught exception would be printed and then terminates
the interpreter with a non-zero exit status, so no handler up the stack can
quietly turn it into a normal return value.

Example:
    >>> from rezult import PanicError
    >>> issubclass(PanicError, BaseException)
    True
    >>> issubclass(PanicError, Exception)
    False

    >>> from rezult import panic
    >>> panic("unreachable")       # doctest: +SKIP
    Traceback (most recent call last):
      File "demo.py", line 7, in <module>
        panic("unreachable")
    rezult.panic.PanicError: unreachable
"""

from __future__ import annotations

import sys
import traceback
from types import FrameType, TracebackType
from typing import Final, Never

_DEFAULT_EXIT_CODE: Final = -1


class PanicError(BaseException):
    """The error reported by :func:`panic` when no exception type is given.

    It derives from ``BaseException`` rather than ``Exception`` so that broad
    handlers -- ``except Exception``, :func:`rezult.resulty`,
    :func:`rezult.result_eval` -- cannot swallow a panic by accident.

    Args:
        *args: Forwarded to ``BaseException``; a single message is the norm.
    """


def _error_for(msg: object, exception: type[BaseException] | None) -> BaseException:
    """Build the error that ``panic`` reports.

    Args:
        msg: The panic payload. An exception instance is reported unchanged.
        exception: Exception class used for non-exception payloads.

    Returns:
        The exception to render. Invalid ``exception`` arguments produce a
        ``TypeError`` instead of a second panic, so the exit path stays
        single-shot.
    """
    if isinstance(msg, BaseException):
        return msg

    cls = PanicError if exception is None else exception
    if not (isinstance(cls, type) and issubclass(cls, BaseException)):  # pyright: ignore[reportUnnecessaryIsInstance]
        return TypeError(f"panic() expects an exception type, got {exception!r}")
    if msg is None:
        return cls()
    return cls(msg)


def _traceback_from(frame: FrameType | None) -> TracebackType | None:
    """Rebuild a traceback whose head is ``frame``.

    Frames are chained from the innermost one outwards, mirroring how the
    interpreter links a real traceback. Starting at the caller of ``panic``
    keeps the frames inside ``panic`` itself out of the report.

    Args:
        frame: Innermost frame to report, or ``None`` to report no traceback.

    Returns:
        The head of the rebuilt traceback, or ``None`` when ``frame`` is
        ``None``.
    """
    tb: TracebackType | None = None
    while frame is not None:
        tb = TracebackType(tb, frame, frame.f_lasti, frame.f_lineno)
        frame = frame.f_back
    return tb


def panic(msg: object = "", *, exception: type[BaseException] | None = None, code: int = _DEFAULT_EXIT_CODE) -> Never:
    """Report ``msg`` as a fatal error and exit the interpreter.

    The error is printed to ``stderr`` as a traceback, ending with the error
    itself, and the process exits with ``code``.

    Args:
        msg: The panic payload. Anything that is not an exception instance is
            passed to the chosen exception class, so strings are the norm.
            ``None`` reports the error without a message.
        exception: Exception class to report. Defaults to :class:`PanicError`.
            Any ``BaseException`` subclass is accepted, including custom ones.
        code: Exit status handed to :func:`sys.exit`. Defaults to ``-1``.

    Raises:
        SystemExit: Always, with ``code`` as the status.

    Example:
        >>> from rezult import panic
        >>> panic("boom", code=2)      # doctest: +SKIP
        Traceback (most recent call last):
          File "demo.py", line 7, in <module>
            panic("boom", code=2)
        rezult.panic.PanicError: boom
    """
    frame = sys._getframe(1) if hasattr(sys, "_getframe") else None  # pyright: ignore[reportPrivateUsage]
    error = _error_for(msg, exception).with_traceback(_traceback_from(frame))
    traceback.print_exception(error, file=sys.stderr)
    sys.stderr.flush()
    sys.exit(code)
