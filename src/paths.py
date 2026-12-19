"""Where the preregistrations, fixtures, golden arrays and saved results live: the copy that the wheel ships inside the
package, or the source checkout."""

import os
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
_CHECKOUT = _PACKAGE.parent if _PACKAGE.name == "src" else _PACKAGE.parents[1]
_PACKAGED = _PACKAGE / "_data"
IS_CHECKOUT = not _PACKAGED.is_dir() and (_CHECKOUT / "preregistrations").is_dir()
ROOT = _CHECKOUT if IS_CHECKOUT else _PACKAGED
REFERENCE_DATA = Path(os.environ.get("AMETHYST_REFERENCE_DATA", ROOT / "tests" / "data")).expanduser()
