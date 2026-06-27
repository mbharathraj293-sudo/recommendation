import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class CollaborativeFiltering:
    def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame):
        self.ratings = ratings
        self.movies = movies
        self.user_item_matrix = self._build_user_item_matrix()
        self.user_similarity = self._compute_user_similarity()
        self.item_similarity = self._compute_item_similarity()

    def _build_user_item_matrix(self):
        matrix = self.ratings.pivot_table(index='user_id', columns='movie_id', values='rating').fillna(0)
        return matrix

    def _compute_user_similarity(self):
        similarity = cosine_similarity(self.user_item_matrix)
        return pd.DataFrame(similarity, index=self.user_item_matrix.index, columns=self.user_item_matrix.index)

    def _compute_item_similarity(self):
        matrix = self.user_item_matrix.T
        similarity = cosine_similarity(matrix)
        return pd.DataFrame(similarity, index=matrix.index, columns=matrix.index)

    def _format_recommendations(self, scores):
        recs = [{'movie_id': int(movie_id), 'score': float(score)} for movie_id, score in scores if score > 0]
        return recs

    def user_based_recommendations(self, user_id, top_n=10):
        if user_id not in self.user_item_matrix.index:
            return []
        similarities = self.user_similarity.loc[user_id]
        user_ratings = self.user_item_matrix.loc[user_id]
        weighted_sum = np.dot(similarities.values, self.user_item_matrix.values)
        similarity_sum = np.sum(np.abs(similarities.values))
        predicted = weighted_sum / (similarity_sum + 1e-9)
        scores = []
        for movie_id, rating in zip(self.user_item_matrix.columns, predicted):
            if user_ratings.loc[movie_id] == 0:
                scores.append((movie_id, rating))
        scores.sort(key=lambda x: x[1], reverse=True)
        return self._format_recommendations(scores[:top_n])

    def item_based_recommendations(self, user_id, top_n=10):
        if user_id not in self.user_item_matrix.index:
            return []
        user_ratings = self.user_item_matrix.loc[user_id]
        scores = {}
        for movie_id, user_rating in user_ratings[user_ratings > 0].items():
            similar_items = self.item_similarity.loc[movie_id]
            for other_id, similarity in similar_items.items():
                if user_ratings.loc[other_id] == 0 and other_id != movie_id:
                    scores[other_id] = scores.get(other_id, 0) + similarity * user_rating
        scored = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return self._format_recommendations(scored[:top_n])
