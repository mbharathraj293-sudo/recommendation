from flask import Flask, render_template, request, redirect, url_for
from recommendation_engine import RecommendationEngine

app = Flask(__name__)
engine = RecommendationEngine()

@app.route('/')
def home():
    user_ids = engine.get_user_ids()
    return render_template('index.html', user_ids=user_ids)

@app.route('/recommend', methods=['POST'])
def recommend():
    user_id = int(request.form.get('user_id', 101))
    model_type = request.form.get('model_type', 'hybrid')
    recommendations = engine.get_recommendations(user_id, model_type=model_type, top_n=10)
    profile = engine.get_user_profile(user_id)
    history = engine.get_user_history(user_id)
    return render_template(
        'recommendations.html',
        user_id=user_id,
        profile=profile,
        history=history,
        recommendations=recommendations,
        model_type=model_type,
    )

@app.route('/profile/<int:user_id>')
def profile(user_id):
    profile = engine.get_user_profile(user_id)
    history = engine.get_user_history(user_id)
    return render_template('profile.html', user_id=user_id, profile=profile, history=history)

if __name__ == '__main__':
    app.run(debug=True)
