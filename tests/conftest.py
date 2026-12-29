import pytest
import yaml

from coldstitch import synthetic


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    c = yaml.safe_load(open("config.yaml")) | {"index_groups": None}
    synthetic.make_dataset(root / "raw")
    c |= {
        "raw_dir": str(root / "raw"),
        "work_dir": str(root / "work"),
        "report_dir": str(root / "rep"),
        "cutoffs": ["2020-03-02"],
    }
    c["embedding"] = {"backend": "tfidf", "dim": 24}
    c["model"] |= {"n_estimators": 400, "max_depth": 5}
    return c
