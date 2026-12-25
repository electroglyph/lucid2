from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from lucid2 import chat
from lucid2.cli import main
from lucid2.modifiers.shared_subspace_steering.local import Local
from lucid2.search.runner import Settings


class Template:
    chat_template = "enable_thinking reasoning_effort"
    eos_token_id, pad_token_id = 9, 0

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        enable_thinking=True,
        reasoning_effort="high",
    ):
        assert not tokenize and add_generation_prompt
        if reasoning_effort not in ("low", "high", "xhigh"):
            raise ValueError("Unsupported level")
        return (reasoning_effort if enable_thinking else "off") + str(len(messages))

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, tokens, **kwargs):
        return bytes(tokens).decode()


def test_cli_chat_keeps_history_and_clears(monkeypatch, tmp_path, capsys):
    (tmp_path / "config.json").write_text("{}")
    seen = []

    def generate(input_ids, attention_mask, max_new_tokens, **kw):
        assert attention_mask.all() and max_new_tokens == 31
        seen.append(bytes(input_ids[0].tolist()).decode())
        return torch.cat([input_ids, torch.tensor([[65, 9, 66]])], dim=1)

    def load(path, settings, stack, packed, native):
        assert path == tmp_path and not packed and not native
        local = Local.__new__(Local)
        local.model = NS(device="cpu", generate=generate)
        local.settings, local.tokenizer = settings, Template()
        local.temperature, local.top_p = settings.temperature, settings.top_p
        stack.callback(seen.append, "released")
        return local

    lines = iter(
        [
            "",
            "a",
            "/thinking low",
            "b",
            "/thinking invalid",
            "/clear",
            "c",
            "/new",
            "d",
            "/thinking",
            "/exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    monkeypatch.setattr(chat, "_load", load)
    assert (
        main(["chat", str(tmp_path), "--thinking", "xhigh", "--max-tokens", "31"]) == 0
    )
    assert seen == ["xhigh1", "low3", "low1", "low1", "released"]
    output = capsys.readouterr().out
    assert output.count("Assistant> A\n") == 4
    assert "Unsupported thinking mode" in output


def test_template_capabilities():
    tok = Template()
    local = NS(tokenizer=tok)
    assert chat._modes(local) == ["auto", "off", "low", "high", "xhigh"]
    tok.chat_template = "enable_thinking"
    assert chat._modes(local) == ["auto", "off", "on"]
    tok.apply_chat_template = lambda *args, **kwargs: "same"
    assert chat._modes(local) == ["auto"]
    with pytest.raises(ValueError, match="Unsupported thinking mode"):
        chat._loop(local, "low")


def test_bonsai_chat_uses_encoded_history(monkeypatch):
    import sys

    from lucid2.modifiers.shared_subspace_steering.ptq import _Bonsai

    class Decoder:
        def __init__(self, model):
            pass

        def forward(self, rows):
            assert bytes(rows[0].tolist()) == b"high3"
            logits = torch.full((1, 128), -torch.inf)
            logits[0, 65] = 0
            return logits

    monkeypatch.setitem(
        sys.modules, _Bonsai.__module__ + "_decode", NS(Decoder=Decoder)
    )
    local = _Bonsai.__new__(_Bonsai)
    local.model = NS(final_norm=torch.ones(1), spec=NS(context=10))
    local.settings, local.tokenizer = Settings(max_tokens=1), Template()
    assert chat._reply(local, [{}] * 3, "auto") == "A"
    local.settings = Settings(max_tokens=32768)
    local.model.spec.context = 6
    assert chat._reply(local, [{}] * 3, "auto") == "A"
    local.model.spec.context = 5
    with pytest.raises(ValueError, match="context"):
        chat._reply(local, [{}] * 3, "auto")


def test_native_chat_uses_structured_prefix_and_restores_options():
    pytest.importorskip("mistral_common")
    from lucid2.modifiers.shared_subspace_steering.consolidated import NativeLocal

    local = NativeLocal.__new__(NativeLocal)
    tok = local.tokenizer = NS(
        chat_template="tekken",
        reasoning_effort="low",
        prefill_closed_thinking=True,
        eos_token_id=9,
        pad_token_id=0,
    )

    def encode(messages, generation):
        if tok.reasoning_effort not in (None, "low", "high", "max"):
            raise ValueError
        return torch.tensor(
            [
                1,
                {None: 2, "low": 3, "high": 4, "max": 5}[tok.reasoning_effort],
                int(tok.prefill_closed_thinking),
            ]
        )

    local.chat_tokens = encode
    assert chat._modes(local) == ["auto", "off", "low", "high", "max"]
    assert chat._encode(local, [], "max") == [1, 5, 0]
    assert chat._encode(local, [], "off") == [1, 3, 1]
    assert tok.reasoning_effort == "low" and tok.prefill_closed_thinking

    def forward(input_ids, **kwargs):
        assert input_ids.tolist() == [[1, 4, 0]]
        return torch.tensor([[-torch.inf, 0.0]])

    local.model = forward
    local.model.device = "cpu"
    local.get_layers = list
    local.settings = Settings(max_tokens=1)
    local.temperature, local.top_p = 0.7, 1.0
    tok.decode = lambda ids, **kw: (
        "[THINK]" if len(ids) > 1 else "scratch[/THINK]answer"
    )
    assert chat._reply(local, [], "high") == "answer"
    tok.decode = lambda ids, **kw: "[THINK]" if len(ids) > 1 else "unfinished"
    assert chat._reply(local, [], "high") == ""


def test_effort_only_does_not_advertise_ignored_off():
    tok = Template()
    tok.chat_template = "reasoning_effort"

    def effort(messages, reasoning_effort="high", **kwargs):
        return "fast" if reasoning_effort == "low" else "slow"

    tok.apply_chat_template = effort
    modes = chat._modes(NS(tokenizer=tok))
    assert "low" in modes and "off" not in modes


def test_strength_template_uses_native_keyword():
    tok = Template()
    tok.chat_template = "reasoning_strength"
    tok.apply_chat_template = lambda *a, reasoning_strength="high", **kw: (
        reasoning_strength
    )
    local = NS(tokenizer=tok)
    assert chat._modes(local) == ["auto", "low", "medium", "high", "xhigh"]
    assert bytes(chat._encode(local, [], "medium")) == b"medium"


@pytest.mark.parametrize(
    ("generated", "answer"),
    [
        (
            " to=self<|message|>private<|eom|><|start|>assistant to=user<|message|>answer",
            "answer",
        ),
        (" to=user<|message|>direct", "direct"),
        (" to=self<|message|>unfinished", ""),
        (" to=tool<|message|>request", ""),
    ],
)
def test_chat_returns_only_user_channel(generated, answer):
    tok = Template()
    tok.chat_template = "<|start|>assistant to=self<|message|>"
    tok.apply_chat_template = lambda *a, **kw: "<|start|>assistant"
    local = NS(
        tokenizer=tok,
        settings=Settings(),
        model=NS(device="cpu"),
        draw=lambda *a, **kw: torch.tensor([list(generated.encode())]),
    )
    assert chat._reply(local, [], "auto") == answer


def test_display_toggle_does_not_change_effort_or_history(
    monkeypatch, tmp_path, capsys
):
    (tmp_path / "config.json").write_text("{}")
    tok = Template()
    turns = []
    render = tok.apply_chat_template

    def template(messages, **kw):
        if messages[0]["content"] != "Hi":
            turns.append((kw.get("reasoning_effort"), [m["content"] for m in messages]))
        return render(messages, **kw)

    tok.apply_chat_template = template
    text = b"<think>work</think>answer"

    def draw(batch, seed, length, eos, progress):
        progress.put(batch.input_ids)
        assert "processing prompt" in progress.details(3)
        for token in text[:3]:
            progress.put(torch.tensor([token]))
        assert "3 tokens | 1.0 tokens/s" in progress.details(3)
        for token in text[3:]:
            progress.put(torch.tensor([token]))
        return torch.tensor([list(text) + [9, 66]])

    local = NS(tokenizer=tok, model=NS(device="cpu"), settings=Settings(), draw=draw)
    monkeypatch.setattr(chat, "_load", lambda *args: local)
    lines = iter(["a", "/show-thinking", "b", "/show-thinking on", "c", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert main(["chat", str(tmp_path), "--thinking", "low"]) == 0
    out, err = capsys.readouterr()
    assert out.count("Thinking> work") == 2
    assert out.count("Assistant> answer") == 3
    assert turns == [
        ("low", ["a"]),
        ("low", ["a", "answer", "b"]),
        ("low", ["a", "answer", "b", "answer", "c"]),
    ]
    assert "Loading " in err and "Loaded in " in err
    assert err.count("4 input tokens") == 3
    assert err.count(f"{len(text)} output tokens") == 3
    assert err.count("tokens/s") == 3 and "work" not in err


def test_atem_display_skips_tools_and_keeps_only_user_answer():
    tok = Template()
    tok.chat_template = "to=self<|message|>"
    text = (
        " to=self<|message|>draft<|eom|><|start|>assistant to=tool<|message|>call"
        "<|eom|><|start|>assistant to=user<|message|>answer"
    )
    assert chat._split_reply(tok, b"<|start|>assistant", text.encode()) == (
        "draft",
        "answer",
    )


@pytest.mark.parametrize("start,end", chat.BLOCKS)
def test_thinking_boundaries(start, end):
    tok = Template()
    assert chat._split_reply(tok, start.encode(), b"partial") == ("partial", "")
    assert chat._split_reply(tok, b"", (start + "work" + end + "done").encode()) == (
        "work",
        "done",
    )


def test_progress_stops_after_error(monkeypatch):
    import sys
    from threading import Event

    emitted = Event()
    messages = []

    def write(line):
        messages.append(line)
        if "tokens" in line:
            emitted.set()

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "write", write)
    with pytest.raises(ValueError, match="failed"), chat._activity(
        "Generating", 0.01, lambda _: " | 3 tokens"
    ):
        assert emitted.wait(2)
        raise ValueError("failed")
    assert "\n" not in "".join(messages)
    assert "".join(messages).endswith("\r")


def test_live_output_limit(monkeypatch, tmp_path, capsys):
    (tmp_path / "config.json").write_text("{}")
    limits = []

    def draw(batch, seed, length, **kwargs):
        limits.append(length)
        return torch.tensor([[65, 9][:length]])

    def load(path, settings, *args):
        return NS(settings=settings, model=NS(device="cpu"), tokenizer=Template(), draw=draw)

    monkeypatch.setattr(chat, "_load", load)
    lines = iter(["a", "/max-tokens 1", "/max-tokens 0", "/max-tokens nope",
                  "/clear", "/max-tokens", "b", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    main(["chat", str(tmp_path)])
    out, err = capsys.readouterr()
    assert limits == [32768, 1]
    assert "32,768" in err.split("Loading")[0]
    assert "/max-tokens" in out and out.count("Output limit 1 ") == 2
    assert out.count("Usage: /max-tokens") == 2
    assert err.count("output limit reached") == 1


def test_chat_respects_remaining_context(capsys):
    def draw(batch, seed, length, **kwargs):
        assert length == 2
        return torch.tensor([[65, 9]])

    local = NS(tokenizer=Template(), model=NS(device="cpu", config=NS(max_position_embeddings=7)),
               settings=Settings(max_tokens=32768), draw=draw)
    assert chat._reply(local, [{}], "auto") == "A"
    assert "2 tokens left in context" in capsys.readouterr().err


@torch.no_grad()
def test_chat_uses_registered_kernels_and_restores_on_error(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fast_decode

    calls = []
    op = NS(run=lambda: "reference")

    def generate(input_ids, **kwargs):
        calls.append(op.run())
        raise ValueError("stop generation")

    model = NS(device="cpu", generate=generate)
    monkeypatch.setattr(
        fast_decode, "backends", lambda m: [((op, "run"), lambda: "kernel")]
    )
    local = Local(
        Settings(),
        model_path="fixture",
        loader=lambda _: (model, Template()),
        temperature=1.0,
        top_p=1.0,
    )
    with pytest.raises(ValueError, match="stop generation"):
        chat._reply(local, [{}], "auto")
    assert calls == ["kernel"]
    assert op.run() == "reference"


@pytest.mark.parametrize("show", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_live_reply_before_generation_returns(capsys, packed, show):
    tok = Template()
    text = "<think>private</think>café!"
    ids = list(text.encode()) + [9]

    def emit(progress):
        for token in ids:
            progress.put(torch.tensor([token]))
        visible = capsys.readouterr().out
        assert visible == ("Thinking> private\n" if show else "") + "Assistant> café!"

    def generate(batch, **kwargs):
        emit(kwargs["progress"])
        return batch, torch.cat([batch.input_ids, torch.tensor([ids])], dim=1)

    def draw(batch, *args, **kwargs):
        emit(kwargs["progress"])
        return torch.tensor([ids])

    local = NS(
        tokenizer=tok,
        settings=Settings(),
        model=NS(device="cpu", final_norm=torch.zeros(1), spec=NS(context=4096)),
    )
    if packed:
        local.generate = generate
    else:
        local.draw = draw
    assert chat._reply(local, [], "auto", show_thinking=show) == "café!"
    assert capsys.readouterr().out == "\n"


def test_redirected_progress_does_not_repeat(capsys):
    import time

    with chat._activity("Generating", 0.005):
        time.sleep(0.04)
    assert capsys.readouterr().err.count("Generating") == 1


def test_stream_routes_atem_and_ignores_tool_messages(capsys):
    tok = Template()
    tok.chat_template = "to=self<|message|>"
    stream = chat.ReplyStream(tok, b"<|start|>assistant", [], True, lambda: None)
    text = (
        " to=self<|message|>draft<|eom|><|start|>assistant to=tool<|message|>call"
        "<|eom|><|start|>assistant to=user<|message|>answer<|eom|>"
    )
    for token in text.encode():
        stream.put(torch.tensor([token]))
    assert capsys.readouterr().out == "Thinking> draft\nAssistant> answer"


@pytest.mark.parametrize("stage", ["load", "prompt", "generation"])
def test_ctrl_c_exits_chat_and_releases_model(monkeypatch, tmp_path, stage):
    import signal

    (tmp_path / "config.json").write_text("{}")
    released = []

    def interrupt():
        signal.raise_signal(signal.SIGINT)
        pytest.fail("interrupt ignored")

    def load(path, settings, stack, packed, native):
        stack.callback(released.append, True)
        if stage == "load":
            interrupt()
        return NS(settings=settings, tokenizer=Template())

    monkeypatch.setattr(chat, "_load", load)
    monkeypatch.setattr("builtins.input", lambda _: interrupt() if stage == "prompt" else "go")
    monkeypatch.setattr(chat, "_reply", lambda *a, **kw: interrupt())
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        assert main(["chat", str(tmp_path)]) == 130
        assert released == [True]
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, previous)
