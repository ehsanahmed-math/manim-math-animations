"""Make project-local MiKTeX discoverable under restrictive Windows policies."""

from __future__ import annotations

import os
import subprocess as _subprocess
from pathlib import Path

from manim.utils import tex_file_writing


class _ProjectLatexSubprocess:
    DEVNULL = _subprocess.DEVNULL

    @staticmethod
    def run(command, *args, **kwargs):
        command = list(command)
        executable = Path(command[0]).name.lower()
        if executable in {"latex", "pdflatex", "xelatex", "dvisvgm"}:
            latex_bin = os.environ.get("MANIM_LATEX_BIN")
            if latex_bin:
                candidate = Path(latex_bin) / f"{executable}.exe"
                if candidate.is_file():
                    command[0] = str(candidate)
        return _subprocess.run(command, *args, **kwargs)


def configure_project_latex() -> None:
    """Route Manim's LaTeX subprocesses through the project-local binaries."""
    tex_file_writing.subprocess = _ProjectLatexSubprocess
