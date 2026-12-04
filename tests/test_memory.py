from harnessviz.memory import history_window


def test_window_keeps_last_messages_and_counts_dropped():
    messages = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
    ]
    window = history_window(messages, 4)
    assert [message["content"] for message in window.messages] == ["u2", "a2", "u3", "a3"]
    assert window.included == 4
    assert window.dropped == 2


def test_window_starts_with_user_message():
    messages = [
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]
    window = history_window(messages, 3)
    assert [message["role"] for message in window.messages] == ["user", "assistant"]
    assert window.dropped == 1


def test_empty_history_returns_empty_window():
    window = history_window([], 4)
    assert window.messages == ()
    assert window.included == 0
    assert window.dropped == 0


def test_invalid_roles_are_ignored():
    messages = [
        {"role": "system", "content": "ignore me"},
        {"role": "user", "content": "u1"},
        {"role": "tool", "content": "ignore me too"},
        {"role": "assistant", "content": "a1"},
    ]
    window = history_window(messages, 4)
    assert [message["role"] for message in window.messages] == ["user", "assistant"]
