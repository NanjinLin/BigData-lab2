from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from service.graph_algorithms import pagerank, topic_pagerank
from service.graph_intent import parse
from service.movie_graph import GraphError, PROJECTION, projection


class GraphRegressionTests(unittest.TestCase):
    def setUp(self):
        self.graph = SimpleNamespace(topics=["Drama", "Horror", "Sci-Fi"],
                                     titles={1: "Toy Story (1995)", 2: "Horror Story (1997)"})

    def test_recommendation_quantity_and_filters_survive_followup(self):
        request = parse(self.graph, "为用户2216推荐8部电影，排除恐怖片和 MovieID 2")
        followup = parse(self.graph, "再给我5部", request)
        self.assertEqual((request["top_k"], followup["top_k"]), (8, 5))
        self.assertEqual(followup["user_id"], 2216)
        self.assertEqual(followup["excluded_genres"], ["Horror"])
        self.assertEqual(followup["excluded_movies"], [2])

    def test_topic_pagerank_is_independent_from_page_rank(self):
        one = parse(self.graph, "用主题敏感 PageRank 分析科幻主题，返回前8名")
        both = parse(self.graph, "两种算法对照", one)
        self.assertEqual(one["algorithms"], ["topic_pagerank"])
        self.assertEqual(both["algorithms"], [])
        self.assertEqual(both["topic"], "Sci-Fi")

    def test_recognized_title_is_not_a_genre_scope(self):
        request = parse(self.graph, "《Horror Story》在哪个社区？")
        self.assertEqual(request["movie_id"], 2)
        self.assertIsNone(request["topic"])

    def test_unsupported_algorithm_returns_explicit_state(self):
        with self.assertRaises(GraphError) as failure:
            parse(self.graph, "对电影执行凝聚层次聚类")
        self.assertEqual(failure.exception.state, "unsupported")

    def test_projection_counts_training_co_likes_and_excludes_self_loops(self):
        common = PROJECTION["min_common_users"]
        edge, = projection(csr_matrix([[1., 1., 0.]] * common + [[1., 0., 1.]]))
        self.assertEqual((edge[0], edge[1], edge[3]), (0, 1, common))
        self.assertGreater(edge[2], 0)

    def test_pagerank_keeps_probability_mass_and_topic_changes_result(self):
        self.graph.ids = (1, 2, 3, 4)
        self.graph.indices = {i: i - 1 for i in self.graph.ids}
        self.graph.matrix = csr_matrix([[0., 1., 0., 0.], [1., 0., 1., 0.], [0., 1., 0., 0.], [0., 0., 0., 0.]])
        self.graph.degrees = np.asarray(self.graph.matrix.sum(axis=1)).ravel()
        params = {"alpha": 0.85, "max_iter": 400, "tolerance": 1e-9}
        baseline, stats = pagerank(self.graph, params)
        themed, _ = topic_pagerank(self.graph, params, [1])
        self.assertAlmostEqual(stats["score_sum"], 1)
        self.assertEqual(baseline[3], 0)
        self.assertGreater(themed[0], baseline[0])
        self.assertLess(themed[2], baseline[2])
