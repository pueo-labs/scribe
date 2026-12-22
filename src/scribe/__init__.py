"""
Scribe: Local-first speech-to-text transcription system.

A transcription system with local CPU and GPU backends, explicit opt-in cloud
processing, speaker diarization, multiple output formats, and terminal progress.

Author: Nick Seal
License: Apache-2.0
"""

__version__ = "2.17.0"
__author__ = "Nick Seal"
__license__ = "Apache-2.0"

import contextlib as _contextlib
import os as _os
import sys as _sys
import warnings as _warnings

# Windows looks for programs in the current folder before PATH. Without this, an
# ffmpeg.exe downloaded beside a recording would run in place of the real one. It
# covers programs started by name, here and in child processes, and shutil.which from
# Python 3.12. scribe.paths.find_program covers 3.11.
if _sys.platform == "win32":
    _os.environ["NoDefaultCurrentDirectoryInExePath"] = "1"

# pydub (a transitive dependency) emits SyntaxWarning on first import under Python
# 3.12+ because its regex literals use invalid escape sequences, and it imports the
# deprecated audioop module. These are compile-time warnings the import system
# raises before any module-scoped filter applies, so pre-import pydub once under a
# blanket suppression to absorb them. After this its bytecode is cached and it never
# warns again, keeping the CLI's first run clean for everyone.
with _warnings.catch_warnings(), _contextlib.suppress(Exception):
    _warnings.simplefilter("ignore")
    import pydub.utils as _pydub_utils

from scribe.exceptions import (
    FileOperationError,
    ProcessError,
    ScribeError,
    TranscriptionError,
    ValidationError,
)

__all__ = [
    "FileOperationError",
    "ProcessError",
    "ScribeError",
    "TranscriptionError",
    "ValidationError",
    "__author__",
    "__license__",
    "__version__",
]
