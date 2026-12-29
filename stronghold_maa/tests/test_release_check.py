"""Release checks use local temporary Git repositories. No network or user refs."""
import json
import os
from pathlib import Path
import subprocess
import zipfile

import pytest

from agent.build_identity import stamp_build
from scripts import release_check as check


def git(path, *args):
    return subprocess.check_output(
        ["git", *args], cwd=path, stderr=subprocess.PIPE, env=os.environ.copy(),
    ).decode().strip()


def commit(repo, name, body):
    target = repo / name
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(body, encoding="utf8")
    git(repo, "add", "--", name)
    git(repo, "commit", "-qm", "fixture")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "作战台"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "Fixture")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "commit.gpgsign", "false")
    commit(root, "stronghold_maa/agent/main.py", "original")
    remote = tmp_path / "upstream.git"
    git(root, "init", "--bare", str(remote))
    git(root, "remote", "add", "origin", str(remote))
    git(root, "push", "-q", "origin", "main")
    return root


def test_stamp_after_environment_restores_empty_git_setting(repo, monkeypatch, tmp_path):
    # Windows may drop an empty setting from the native environment when a
    # test restores os.environ. Keep the key/value pair intact for Git.
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "user.name")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "")
    head = git(repo, "rev-parse", "--short=10", "HEAD")
    stage = tmp_path / "stage"
    stage.mkdir()
    stamp_build(stage, repo)
    assert json.loads((stage / "BUILD.json").read_bytes())["revision"] == head


def test_missing_fix_even_when_clean_and_conflicted_branch(tmp_path, repo):
    head = check.require_sources(repo)
    git(repo, "switch", "-qc", "fix/shop")
    tip = commit(repo, "stronghold_maa/agent/main.py", "changed")
    git(repo, "switch", "-q", "main")
    report = tmp_path / "report.json"
    with pytest.raises(RuntimeError, match="fix/shop"):
        check.require_sources(repo, report=report)
    data = json.loads(report.read_bytes())
    row = next(r for r in data["entries"] if r["commit"] == tip)
    assert row["merge"] == "clean" and row["status"] == "blocked"
    anchor = commit(repo, "stronghold_maa/agent/main.py", "ported")
    changes = check.inspect_sources(repo)["entries"]
    row = next(r for r in changes if r["commit"] == tip)
    assert row["merge"] == "conflict" and row["conflicts"] == 1
    assert not git(repo, "status", "--porcelain")
    check.ledger_path(repo).write_text(json.dumps({tip: {"included_by": anchor, "reason": "ported"}}))
    assert check.require_sources(repo) == anchor
    with pytest.raises(RuntimeError, match="构建期间"):
        check.require_sources(repo, expected=head)
    git(repo, "switch", "-q", "fix/shop")
    commit(repo, "stronghold_maa/agent/ui.py", "one more fix")
    git(repo, "switch", "-q", "main")
    with pytest.raises(RuntimeError, match="fix/shop"):
        check.require_sources(repo)


def test_other_worktree_fingerprint_and_untracked_files(repo, tmp_path):
    other = tmp_path / "带 空格"
    git(repo, "worktree", "add", "-q", "--detach", str(other))
    f = other / "新功能.py"
    f.write_text("first")
    with pytest.raises(RuntimeError, match="worktree"):
        check.require_sources(repo)
    data = check.inspect_sources(repo)
    row = next(r for r in data["entries"] if "fingerprint" in r)
    check.ledger_path(repo).write_text(json.dumps({
        row["fingerprint"]: {"included_by": data["head"], "reason": "local experiments"},
    }))
    assert check.require_sources(repo) == data["head"]
    f.write_text("second")
    with pytest.raises(RuntimeError, match="worktree"):
        check.require_sources(repo)
    f.unlink()
    (repo / "新功能.py").write_text("first")
    with pytest.raises(RuntimeError, match="worktree"):
        check.require_sources(repo)


def test_live_remote_and_separate_checks(repo):
    git(repo, "switch", "-qc", "dependabot/pip/example")
    commit(repo, "stronghold_maa/requirements.txt", "package")
    git(repo, "switch", "-qc", "preview/plugin", "main")
    commit(repo, "stronghold_maa/agent/plugin.py", "preview")
    git(repo, "switch", "-q", "main")
    check.require_sources(repo)
    separate = [r for r in check.inspect_sources(repo)["entries"] if r["status"] == "separate"]
    assert len(separate) == 2 and all(r["merge"] == "clean" for r in separate)
    git(repo, "switch", "-qc", "dependabot/unexpected")
    commit(repo, "stronghold_maa/run_live.py", "functional change")
    git(repo, "push", "-q", "origin", "HEAD:refs/heads/dependabot/unexpected")
    git(repo, "switch", "-q", "main")
    git(repo, "branch", "-D", "dependabot/unexpected")
    with pytest.raises(RuntimeError, match="origin/dependabot/unexpected"):
        check.require_sources(repo)
    git(repo, "push", "-q", "origin", "refs/remotes/origin/dependabot/unexpected:refs/heads/main")
    with pytest.raises(RuntimeError, match="origin/main"):
        check.require_sources(repo)


def test_freshly_stamped_program_cannot_hide_missing_module_or_old_code(repo, tmp_path):
    app = repo / "stronghold_maa"
    for name in ("ui/index.html", "ui/options.js", "VERSION", "run_live.py", "web_ui.py",
                 "resource/base/pipeline/stronghold.json"):
        file = app / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "workbench")
    head = git(repo, "rev-parse", "HEAD")
    import shutil
    stage = tmp_path / "stage"
    shutil.copytree(app, stage)
    archive = tmp_path / "dev.zip"

    def pack(stamp=True, *, staged=None):
        if stamp:
            stamp_build(stage, app)
        with zipfile.ZipFile(archive, "w") as z:
            for path in stage.rglob("*"):
                if path.is_file():
                    z.write(path, "Demo/stronghold_maa/" + path.relative_to(stage).as_posix())
        return check.verify_archive(archive, head, repo, staged=staged)

    assert head.startswith(pack()["revision"])
    (stage / "ui/options.js").write_text("wrong")
    with pytest.raises(ValueError, match="指纹"):
        pack(stamp=False)
    with pytest.raises(ValueError, match="旧版"):
        pack()
    with pytest.raises(ValueError, match="旧版"):
        pack(staged=stage)
    shutil.copyfile(app / "ui/options.js", stage / "ui/options.js")
    for name in ("ui/index.html", "agent/main.py", "web_ui.py", "run_live.py"):
        (stage / name).write_text("stale", encoding="utf8")
        with pytest.raises(ValueError, match="旧版"):
            pack()
        shutil.copyfile(app / name, stage / name)
    (stage / "ui/options.js").unlink()
    with pytest.raises(ValueError, match="缺少"):
        pack()
    head = commit(repo, "stronghold_maa/agent/main.py", "new build")
    with pytest.raises(ValueError, match="提交不同"):
        pack(stamp=False)
