import pytest

from app import config, evals, stats


@pytest.fixture(autouse=True)
def clean():
    config.OVERRIDES.clear()
    yield
    config.OVERRIDES.clear()


def test_override_changes_one_setting_for_this_process():
    before = config.load_config().recall
    config.override("recall.hybrid=true")
    config.override("recall.fusion_pool=7")
    after = config.load_config().recall
    assert after.hybrid is True and after.fusion_pool == 7
    assert after.meaning_entries == before.meaning_entries


def test_override_values_read_as_toml_or_text():
    config.override('evals.sim_user_model="google/gemma-4-26b-a4b-qat"')
    config.override("evals.label_word=plain")
    assert config.OVERRIDES["evals"] == {"sim_user_model": "google/gemma-4-26b-a4b-qat", "label_word": "plain"}


@pytest.mark.parametrize("bad", ["hybrid=true", "recall.hybrid", ".x=1"])
def test_override_needs_section_key_value(bad):
    with pytest.raises(ValueError):
        config.override(bad)


def test_unknown_section_fails_before_a_run():
    config.override("recal.hybrid=true")
    with pytest.raises(KeyError):
        config.load_config()


def test_evals_refuses_an_unknown_scenario(capsys):
    assert evals.main(["--only", "scenarios", "--scenario", "no such scenario"]) == 1
    assert "no such scenario" in capsys.readouterr().out


def test_paired_warns_only_when_settings_differ():
    base = dict(model="m", scenarios=dict(by_name={"a": [1, 1]}))
    assert not stats.paired(base, dict(base, settings=[]))["warnings"]
    assert any("--set" in w for w in stats.paired(base, dict(base, settings=["recall.hybrid=true"]))["warnings"])
