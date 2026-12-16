from types import SimpleNamespace

from app.segments import attach_text, split_sentences


def _items(*words):
    return [SimpleNamespace(text=text, start_time=start, end_time=end) for text, start, end in words]


SPANISH_TEXT = (
    "Qué te parece el clima de estos tiempos comparando como cuando éramos pequeños? "
    "Bueno, ha cambiado pero una verdadera barbaridad, no?"
)
SPANISH_ITEMS = _items(
    ("Qué", 13.8, 13.8),
    ("te", 13.8, 14.0),
    ("parece", 14.0, 14.5),
    ("el", 14.5, 14.5),
    ("clima", 14.5, 14.9),
    ("de", 14.9, 15.0),
    ("estos", 15.0, 15.5),
    ("tiempos", 15.5, 16.3),
    ("comparando", 16.3, 16.9),
    ("como", 16.9, 17.0),
    ("cuando", 17.0, 17.3),
    ("éramos", 17.3, 17.5),
    ("pequeños", 17.5, 18.1),
    ("Bueno", 18.5, 18.7),
    ("ha", 18.7, 18.7),
    ("cambiado", 18.7, 19.6),
    ("pero", 19.6, 19.6),
    ("una", 19.6, 20.2),
    ("verdadera", 20.2, 20.7),
    ("barbaridad", 20.7, 21.4),
    ("no", 21.4, 21.6),
)


def _texts(text, items):
    return [(segment.start, segment.end, segment.text) for segment in split_sentences(attach_text(text, items))]


def test_words_get_their_punctuation():
    """Test each aligned word takes the space before it and the punctuation after it from the text."""
    words = attach_text(SPANISH_TEXT, SPANISH_ITEMS)

    assert [word.text for word in words][11:15] == [" éramos", " pequeños?", " Bueno,", " ha"]
    assert words[-1].text == " no?"


def test_sentences_take_the_times_of_their_words():
    """Test a segment is closed at every sentence end, from its first word's start to its last word's end."""
    assert _texts(SPANISH_TEXT, SPANISH_ITEMS) == [
        (13.8, 18.1, "Qué te parece el clima de estos tiempos comparando como cuando éramos pequeños?"),
        (18.5, 21.6, "Bueno, ha cambiado pero una verdadera barbaridad, no?"),
    ]


def test_chinese_keeps_its_text_without_spaces():
    """Test characters aligned one by one rebuild the Chinese text as it was, with its own punctuation."""
    text = "好，嗯，咱们开会。你也谈一下吧。"
    items = _items(*[(char, i * 0.2, i * 0.2 + 0.2) for i, char in enumerate("好嗯咱们开会你也谈一下吧")])

    assert [segment for _, _, segment in _texts(text, items)] == ["好，嗯，咱们开会。", "你也谈一下吧。"]


def test_sentence_starts_where_chunks_were_joined_without_space():
    """Test a sentence end is found where the package glued two stretches of text together."""
    items = _items(("tenemos", 0.0, 0.5), ("hoy", 0.5, 0.8), ("antiguamente", 1.5, 2.2), ("teléfono", 2.2, 2.8))

    assert [segment for _, _, segment in _texts("tenemos hoy.antiguamente teléfono", items)] == [
        "tenemos hoy.",
        "antiguamente teléfono",
    ]


def test_opening_marks_and_decimals_stay_in_their_sentence():
    """Test an opening question mark starts its sentence and a decimal point does not end one."""
    items = _items(("Hola", 0.0, 0.4), ("Qué", 0.6, 0.8), ("cuesta", 0.8, 1.1), ("35", 1.1, 1.5), ("euros", 1.5, 2.0))

    assert [segment for _, _, segment in _texts("Hola. ¿Qué cuesta 3.5 euros?", items)] == [
        "Hola.",
        "¿Qué cuesta 3.5 euros?",
    ]
