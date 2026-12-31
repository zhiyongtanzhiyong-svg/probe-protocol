#!/usr/bin/env python3
"""TRANSIENT compatibility shim (layout v2, added 2026-12-20).

The P0.1 grouped-HPO job is still running from its original command line:

    python3 scripts/grouped_hpo_clip_20261213.py --which dfn_clip ...
    python3 scripts/grouped_hpo_clip_20261213.py --which laion2b ...

After the layout-v2 reorganisation the script lives at
scripts/experiments/grouped_hpo_clip_20261213.py. This shim keeps the old
command line valid (resume-safe) and forwards every argument.

REMOVE THIS FILE once the HPO job has finished (data/grouped_hpo_clip_{dfn,laion}_20261215.json
are complete) or its command line has been re-issued from the new path.
"""
import os
import runpy

_here = os.path.dirname(os.path.abspath(__file__))
runpy.run_path(
    os.path.join(_here, "experiments", "grouped_hpo_clip_20261213.py"),
    run_name="__main__",
)
