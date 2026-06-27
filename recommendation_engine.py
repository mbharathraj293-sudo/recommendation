import pandas as pd
from collaborative_filtering import CollaborativeFiltering
from content_based_filtering import ContentBasedFiltering

class RecommendationEngine:
    def __init__(self):
        self.movies = self._load_movie_metadata()
        self.ratings = self._load_ratings()
        self.user_profiles = self._build_user_profiles()
        self.cf = CollaborativeFiltering(self.ratings, self.movies)
        self.cb = ContentBasedFiltering(self.movies)

    def _load_movie_metadata(self):
        data = [
            {'movie_id': 1, 'title': 'Soorarai Pottru', 'genres': 'Drama|Biography|Inspiration', 'description': 'An underdog entrepreneur battles the airline industry to make flying affordable.'},
            {'movie_id': 2, 'title': 'Jai Bhim', 'genres': 'Crime|Drama|Legal', 'description': 'A lawyer fights to expose injustice against marginalized communities.'},
            {'movie_id': 3, 'title': 'Ponniyin Selvan', 'genres': 'Historical|Drama|Action', 'description': 'A royal conspiracy unfolds in the Chola empire.'},
            {'movie_id': 4, 'title': 'Kaala', 'genres': 'Action|Drama|Social', 'description': 'A local leader clashes with land developers to protect his community.'},
            {'movie_id': 5, 'title': 'Vikram', 'genres': 'Action|Thriller|Drama', 'description': 'A covert operation uncovers a dangerous crime network.'},
            {'movie_id': 6, 'title': '96', 'genres': 'Romance|Drama', 'description': 'High school sweethearts reunite after many years at a reunion.'},
            {'movie_id': 7, 'title': 'Mersal', 'genres': 'Action|Drama|Thriller', 'description': 'A doctor fights corruption while protecting his family and patients.'},
            {'movie_id': 8, 'title': 'Aruvi', 'genres': 'Drama|Satire', 'description': 'A young woman challenges social norms after being rejected by society.'},
            {'movie_id': 9, 'title': 'Kaithi', 'genres': 'Action|Thriller|Drama', 'description': 'A released prisoner races against time to save hostages and protect the police.'},
            {'movie_id': 10, 'title': 'Thalapathi', 'genres': 'Drama|Crime|Friendship', 'description': 'A complex friendship is tested by loyalty, honor, and rivalry.'},
        ]
        return pd.DataFrame(data)

    def _load_ratings(self):
        data = [
            {'user_id': 101, 'movie_id': 1, 'rating': 5},
            {'user_id': 101, 'movie_id': 2, 'rating': 5},
            {'user_id': 101, 'movie_id': 4, 'rating': 4},
            {'user_id': 101, 'movie_id': 8, 'rating': 3},
            {'user_id': 102, 'movie_id': 1, 'rating': 4},
            {'user_id': 102, 'movie_id': 3, 'rating': 5},
            {'user_id': 102, 'movie_id': 5, 'rating': 5},
            {'user_id': 102, 'movie_id': 10, 'rating': 4},
            {'user_id': 103, 'movie_id': 6, 'rating': 5},
            {'user_id': 103, 'movie_id': 2, 'rating': 4},
            {'user_id': 103, 'movie_id': 8, 'rating': 4},
            {'user_id': 104, 'movie_id': 4, 'rating': 5},
            {'user_id': 104, 'movie_id': 7, 'rating': 5},
            {'user_id': 104, 'movie_id': 9, 'rating': 4},
        ]
        return pd.DataFrame(data)

    def _build_user_profiles(self):
        profiles = {
            101: {'likes': ['Inspiration', 'Drama', 'Biography'], 'favorite_actor': 'Suriya', 'preferred_genre': 'Social Drama'},
            102: {'likes': ['Crime', 'Action', 'Thriller'], 'favorite_actor': 'Vijay', 'preferred_genre': 'Action Thriller'},
            103: {'likes': ['Romance', 'Drama', 'Social'], 'favorite_actor': 'Kamal Haasan', 'preferred_genre': 'Emotional Drama'},
            104: {'likes': ['Historical', 'Action', 'Drama'], 'favorite_actor': 'Rajinikanth', 'preferred_genre': 'Epic Drama'},
        }
        return profiles

    def get_user_ids(self):
        return sorted(self.ratings['user_id'].unique().tolist())

    def get_user_profile(self, user_id):
        return self.user_profiles.get(user_id, {})

    def get_user_history(self, user_id):
        watched = self.ratings[self.ratings['user_id'] == user_id]
        return pd.merge(watched, self.movies, on='movie_id')[['movie_id', 'title', 'rating']].to_dict('records')

    def get_recommendations(self, user_id, model_type='hybrid', top_n=10):
        cf_scores = self.cf.user_based_recommendations(user_id, top_n=top_n)
        item_cf_scores = self.cf.item_based_recommendations(user_id, top_n=top_n)
        cb_scores = self.cb.recommend_for_user(user_id, self.ratings, top_n=top_n)

        if model_type == 'user_cf':
            return self._format_recommendations(cf_scores)
        elif model_type == 'item_cf':
            return self._format_recommendations(item_cf_scores)
        elif model_type == 'content':
            return self._format_recommendations(cb_scores)
        else:
            return self._hybrid_scores(cf_scores, cb_scores, top_n)

    def _hybrid_scores(self, cf_scores, cb_scores, top_n):
        merged = {}
        for r in cf_scores + cb_scores:
            movie_id = r['movie_id']
            merged[movie_id] = merged.get(movie_id, 0) + r['score']
        hybrid = [{'movie_id': movie_id, 'score': score / 2} for movie_id, score in merged.items()]
        hybrid = sorted(hybrid, key=lambda x: x['score'], reverse=True)
        return self._format_recommendations(hybrid[:top_n])

    def _format_recommendations(self, recs):
        recs_df = pd.DataFrame(recs)
        if recs_df.empty:
            return []
        recs_df = pd.merge(recs_df, self.movies, on='movie_id')
        return recs_df[['movie_id', 'title', 'genres', 'score']].to_dict('records')
