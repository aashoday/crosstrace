from pathlib import Path

import pytest

from crosstrace.baselines.frame_rule import DEFAULT_PACKAGE_REPOS
from crosstrace.package_map import load_package_repos


def write(tmp_path, text):
    path = tmp_path / "projects.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_mapping_from_file(tmp_path):
    path = write(
        tmp_path,
        '[[project]]\nrepo = "pydata/xarray"\nrole = "downstream"\n\n'
        '[[project]]\nrepo = "scikit-learn/scikit-learn"\nrole = "downstream"\n',
    )
    assert load_package_repos(path) == {
        "xarray": "pydata/xarray",
        "scikit-learn": "scikit-learn/scikit-learn",
    }


def test_bad_repository_name(tmp_path):
    path = write(tmp_path, '[[project]]\nrepo = "numpy"\nrole = "upstream"\n')
    with pytest.raises(ValueError):
        load_package_repos(path)


def test_two_repositories_with_one_package(tmp_path):
    path = write(
        tmp_path,
        '[[project]]\nrepo = "a/lib"\nrole = "upstream"\n\n'
        '[[project]]\nrepo = "b/lib"\nrole = "upstream"\n',
    )
    with pytest.raises(ValueError):
        load_package_repos(path)


def test_no_projects(tmp_path):
    with pytest.raises(ValueError):
        load_package_repos(write(tmp_path, "x = 1\n"))


def test_real_file_matches_the_default_mapping():
    root = Path(__file__).resolve().parent.parent
    assert load_package_repos(root / "projects.toml") == DEFAULT_PACKAGE_REPOS