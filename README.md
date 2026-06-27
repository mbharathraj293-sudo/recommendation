# AI-Powered Recommendation System

This project is a recommendation engine built with Python and Flask. It includes collaborative filtering, content-based filtering, evaluation metrics, and an interactive web dashboard.

## Features

- User profile management
- Content-based recommendations
- User-based collaborative filtering
- Item-based collaborative filtering
- Hybrid recommendation scoring
- Top-N recommendation generation
- Evaluation metrics and visualizations

## Setup

1. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the application

```bash
python app.py
```

3. Open http://127.0.0.1:5000 in your browser.

## Project Structure

- `app.py` - Flask web app
- `recommendation_engine.py` - Main recommendation logic
- `collaborative_filtering.py` - Collaborative filtering methods
- `content_based_filtering.py` - Content-based recommendation methods
- `dataset/` - Sample dataset files
- `models/` - Saved models or precomputed data
- `templates/` - HTML templates
- `static/` - CSS and images

## Dataset

Add a dataset CSV in `dataset/` or use built-in sample data for a quick demo.

## Notes

This project is designed to be extended with real MovieLens or book datasets for production use.
