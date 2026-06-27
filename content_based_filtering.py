import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentBasedFiltering:
    def __init__(self, movies: pd.DataFrame):
        self.movies = movies.copy()
        self.movies['content'] = self.movies['genres'] + ' ' + self.movies['description']
        self.tfidf_matrix = self._build_tfidf_matrix()
        self.similarity_matrix = self._compute_similarity()

    def _build_tfidf_matrix(self):
        vectorizer = TfidfVectorizer(stop_words='english')
        return vectorizer.fit_transform(self.movies['content'])

    def _compute_similarity(self):
        return cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

    def _format_recommendations(self, recs):
        return [{'movie_id': int(movie_id), 'score': float(score)} for movie_id, score in recs if score > 0]

    def recommend_for_movie(self, movie_id, top_n=10):
        if movie_id not in self.movies['movie_id'].values:
            return []
        idx = self.movies.index[self.movies['movie_id'] == movie_id][0]
        similarity_scores = list(enumerate(self.similarity_matrix[idx]))
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
        return self._format_recommendations([(self.movies.iloc[i]['movie_id'], score) for i, score in similarity_scores])

    def recommend_for_user(self, user_id, ratings, top_n=10):
        user_ratings = ratings[ratings['user_id'] == user_id]
        if user_ratings.empty:
            return []
        weighted_scores = {}
        for _, row in user_ratings.iterrows():
            movie_similarities = self.recommend_for_movie(row['movie_id'], top_n=len(self.movies))
            for rec in movie_similarities:
                if rec['movie_id'] != row['movie_id']:
                    weighted_scores[rec['movie_id']] = weighted_scores.get(rec['movie_id'], 0) + rec['score'] * row['rating']
        scored = sorted(weighted_scores.items(), key=lambda x: x[1], reverse=True)
        return self._format_recommendations(scored[:top_n])
