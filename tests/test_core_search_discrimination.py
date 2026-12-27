# -*- coding: utf-8 -*-
"""search_content 相关度区分度回归。

评分分母必须是并集（Jaccard 相似度），而不是查询的 bigram 数（覆盖率）：后者只要文档含
查询的每个 bigram 就恒为 1.0，与文档长度 / 其余内容无关。断言只比序关系，不锁定分数值。

**适用路径：非 FTS（LIKE 预筛 / 全表回退）路径。** 本文件的判据（含「零匹配文档得 0」）
只对候选生成走 legacy LIKE 预筛 / 回退时成立；FTS5 路径（``LINGSHU_FTS=1``）的候选集
与打分契约不同（零匹配文档根本不进结果集），其契约由 ``tests/test_fts_retrieval.py`` /
``tests/test_fts_context.py`` 覆盖。在 FTS 全局开启下跑本文件属「换了被测路径」，
故用例前置断言当前未启用 FTS（见 ``test_document_without_query_scores_zero``）。

运行: python -X utf8 -m pytest tests/test_core_search_discrimination.py -v
"""
import os as _os, sys as _sys, tempfile

import pytest

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from lingshu.core.core import SpacetimeMemoryEngine  # noqa: E402
from lingshu.core.retrieval import enabled as _fts_enabled  # noqa: E402

_Q = "超时"
# 互不相同的汉字填充：bigram 不重复 => 文档变长必然稀释与查询的重叠率
_FILL = "".join(chr(0x4E00 + i) for i in range(1, 400))


def _search(tag, docs):
    """隔离库中写入 (内容, importance) 列表，按查询词检索一次。

    返回 {内容: 分数}；按名次顺序插入，故首个键即榜首。
    """
    e = SpacetimeMemoryEngine(
        _os.path.join(tempfile.mkdtemp(prefix="lingshu_search_disc_"), tag + ".db"))
    for content, importance in docs:
        e.add_perception(content, importance=importance, skip_dedup=True)
    return {n.content: s for n, s in e.search_content(_Q, limit=50)}


def test_long_document_does_not_tie_with_short():
    """同含查询词、长度递增的文档：分数须随长度下降，不得并列同分。"""
    docs = [_Q + _FILL[:n] for n in (20, 80, 200, 380)]
    s = _search("spread", [(d, 0.5) for d in docs])
    scores = [s[d] for d in docs]
    assert len(set(scores)) > 1, "分数饱和，取值集合仅 %r" % (set(scores),)
    assert scores == sorted(scores, reverse=True), "更长文档分数未下降"


def test_irrelevant_content_lowers_score_and_ranking():
    """查询词 + 大量无关内容：分数低于纯查询词文档，且不得排在它前面。"""
    pure, diluted = _Q, _Q + _FILL * 3
    s = _search("dilute", [(pure, 0.5), (diluted, 0.5)])
    assert s[diluted] < s[pure], "无关内容未稀释相关度"
    assert next(iter(s)) == pure, "纯查询词文档未列首位，排序未体现相关度"


def test_document_without_query_scores_zero():
    """不含查询词的文档得 0，不因预筛 / 回退路径白拿分。"""
    # 前置：本文件的判据针对非 FTS（LIKE 预筛 / 回退）路径。FTS5 路径下零匹配文档
    # 不进候选集（契约见 tests/test_fts_retrieval.py），本判据不适用。
    assert not _fts_enabled(), (
        "test_core_search_discrimination 的断言只对非 FTS（LIKE 预筛/回退）路径成立；"
        "检测到 LINGSHU_FTS=1：被测路径已切到 FTS5，请勿在全局开启 FTS 时跑本文件"
        "（FTS 路径契约见 tests/test_fts_retrieval.py、tests/test_fts_context.py）。")
    # 两条都不含查询词字面 => LIKE 预筛落空走全表回退；
    # 其中一条折叠空白后与查询共享 bigram，另一条与查询零重叠。
    related, unrelated = "网络超 时间 指标", "天气与食物记录"
    s = _search("zero", [(related, 0.5), (unrelated, 0.5)])
    assert s[related] > 0.0
    assert s[unrelated] == 0.0, "无关文档拿到非零分"


@pytest.mark.parametrize("size", [6, 305])
def test_literal_hits_need_one_scan_and_one_query_split(monkeypatch, size):
    monkeypatch.setenv("LINGSHU_FTS", "0")
    engine = SpacetimeMemoryEngine(":memory:")
    store = engine.store
    try:
        for i in range(size):
            engine.add_perception("北港码头" + chr(0x4E00 + i), skip_dedup=True)
        statements, splits = [], []
        bigrams = store._bigrams

        def counted(text):
            splits.append(text)
            return bigrams(text)

        monkeypatch.setattr(store, "_bigrams", counted)
        store.conn.set_trace_callback(statements.append)
        hits = store.search_content("北港", limit=None, touch=False)
        assert len(hits) == min(size, 300)
        assert all(score == 0.25 for _, score in hits)
        assert sum("FROM nodes WHERE" in sql and "LIKE" in sql for sql in statements) == 1
        assert splits.count("北港") == 1
    finally:
        engine.close()
