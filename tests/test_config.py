import config


def test_chunk_size():
    assert config.CHUNK_SIZE > 0


def test_chunk_overlap():
    assert 0 <= config.CHUNK_OVERLAP < config.CHUNK_SIZE


def test_retriever_top_k():
    assert config.RETRIEVER_TOP_K > 0


def test_system_prompt():
    assert "{context}" in config.SYSTEM_PROMPT
