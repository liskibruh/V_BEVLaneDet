"""Record which bevlanedet code a run uses (path, git commit, dirty state)."""
import os.path as osp
import subprocess

import bevlanedet


def _git(repo, *args):
    try:
        out = subprocess.run(['git', '-C', repo, *args], capture_output=True,
                             text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        return None, str(e)
    if out.returncode != 0:
        return None, out.stderr.strip()
    return out.stdout, None


def code_provenance():
    """Return a short multi-line string describing the imported bevlanedet."""
    pkg_file = osp.abspath(bevlanedet.__file__)
    repo = osp.dirname(osp.dirname(pkg_file))

    commit, err = _git(repo, 'rev-parse', 'HEAD')
    commit = commit.strip() if commit is not None else f'unknown ({err})'

    status, err = _git(repo, 'status', '--porcelain')
    if status is None:
        dirty = f'unknown ({err})'
    else:
        dirty = 'yes' if status.strip() else 'no'

    return ('bevlanedet code provenance:\n'
            f'  bevlanedet.__file__   : {pkg_file}\n'
            f'  git commit            : {commit}\n'
            f'  uncommitted changes   : {dirty}')
