from concurrent.futures import ThreadPoolExecutor

import pytest

from lucid2.search.manifest import generation_settings


def tokenizer(template):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models

    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"?": 0}, unk_token="?")),
        chat_template=template,
    )


def render(tok):
    return tok.apply_chat_template([{"role": "user", "content": "test"}], tokenize=False)


def test_clock_is_scoped_and_replayed():
    from lucid2.search.template_clock import freeze

    template = """{% set current_date = current_date | default(strftime_now('%Y-%m-%d')) %}{{ current_date }} {{ strftime_now('%H:%M:%S') }}"""
    tok = tokenizer(template)
    before = render(tok)
    stamp = "2001-12-31T23:59:59"
    with freeze(tok, stamp):
        assert render(tok) == "2001-12-31 23:59:59"
        assert tok.chat_template == template
        assert render(tokenizer(template)) != render(tok)
    assert render(tok)[:10] == before[:10]
    record = generation_settings({"template_clock": stamp})
    with freeze(tokenizer2 := tokenizer(template), record["template_clock"]):
        assert render(tokenizer2) == "2001-12-31 23:59:59"


def test_independent_study_clocks():
    from lucid2.search.template_clock import freeze

    def study(year):
        tok = tokenizer({"default": "{{ strftime_now('%Y') }}"})
        with freeze(tok, f"{year}-01-01T00:00:00"):
            assert {render(tok) for _ in range(10)} == {str(year)}

    with ThreadPoolExecutor(2) as executor:
        list(executor.map(study, [2001, 2002]))


def test_clock_selection(tmp_path):
    from lucid2.search.template_clock import study_clock, freeze

    static = tokenizer("constant")
    assert study_clock(static, {}, tmp_path) is None
    tok = tokenizer("{{ strftime_now('%Y-%m-%d') }}")
    stamp = study_clock(tok, {}, tmp_path)
    for key in ("metadata", "architecture"):
        saved = {"study": "existing", key: {"template_clock": stamp}}
        assert study_clock(tok, saved, tmp_path) == stamp
    old = {"study": "existing"}
    with pytest.raises(ValueError, match="original study journal"):
        study_clock(tok, old, tmp_path)
    (tmp_path / "s3.journal").write_text(
        '{}\n{"datetime_start":"2026-12-26T20:00:00-08:00"}\n'
        '{"datetime_start":"2026-12-28T01:00:00+00:00"}\n'
    )
    inferred = study_clock(tok, old, tmp_path)
    with freeze(tok, inferred):
        assert render(tok) == "2026-12-27"
    timed = tokenizer("{{ strftime_now('%H:%M') }}")
    with freeze(timed, inferred), pytest.raises(ValueError, match="time of day"):
        render(timed)
