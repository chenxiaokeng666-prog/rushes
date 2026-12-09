from rushes.stages.captions import STOP, bare, chunk_words, cue_end, output_words


def mk(text, start=0.0, step=0.3):
    return [[round(start + i * step, 2), round(start + i * step + 0.25, 2), w] for i, w in enumerate(text.split())]


def test_chunks_respect_max_chars_and_never_end_on_function_word():
    ws = mk(
        "So this is a fairly long sentence that has to be split into several readable caption chunks for the viewer and the end."
    )
    chunks = chunk_words(ws, max_chars=32, lines=1)
    for c in chunks[:-1]:
        assert len(" ".join(x[2] for x in c)) <= 36
        assert bare(c[-1][2]) not in STOP or c[-1][2].endswith((".", "?", "!"))


def test_pause_breaks_chunk():
    ws = mk("First part here") + mk("second part here.", start=3.0)
    chunks = chunk_words(ws, 40, 1)
    assert len(chunks) == 2


def test_cues_never_overlap():
    ws = mk("one two three four five six seven eight nine ten eleven twelve thirteen.", step=0.2)
    chunks = chunk_words(ws, 12, 1)
    for i in range(len(chunks) - 1):
        assert cue_end(chunks, i) <= chunks[i + 1][0][0]


def test_output_words_map_and_capitalise():
    words = [
        {"i": 0, "w": "hello", "t0": 1.0, "t1": 1.3},
        {"i": 1, "w": "cut", "t0": 2.0, "t1": 2.2},
        {"i": 2, "w": "world", "t0": 4.0, "t1": 4.4},
    ]
    pieces = [{"src0": 0.8, "src1": 1.6, "out0": 0.0, "out1": 0.8}, {"src0": 3.8, "src1": 4.7, "out0": 0.8, "out1": 1.7}]
    ow = output_words(words, pieces)
    assert [w[2] for w in ow] == ["Hello", "world."]
    assert abs(ow[0][0] - 0.2) < 1e-6 and abs(ow[1][0] - 1.0) < 1e-6
