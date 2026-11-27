
# Movie Recommendation System
# Unsupervised Machine Learning | NLP | Content-Based Filtering

import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from nltk.stem.porter import PorterStemmer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import time
from concurrent.futures import ThreadPoolExecutor # for s..
import os
from dotenv import load_dotenv

load_dotenv()                   # reads the .env file (on your PC)
API_KEY = os.environ.get("TMDB_API_KEY") # gets the key from the environment

poster_cache = {}
def fetch_poster(movie_id):
    if movie_id in poster_cache:
        return poster_cache[movie_id]
    url = f"https://api.themoviedb.org/3/movie/{movie_id}"
    for attempt in range(3):
        try:
            r = requests.get(url, params={"api_key": API_KEY}, timeout=10)
            if r.status_code == 200:
                path = r.json().get("poster_path")
                poster = "https://image.tmdb.org/t/p/w500" + path if path else None
                poster_cache[movie_id] = poster
                return poster
            print("TMDB status", r.status_code, "for id",movie_id)
            if r.status_code in (401, 404):
                return None
        except requests.RequestException as e:
            print("TMDB error:", e)
        time.sleep(1)
    return None

# Load and merge datasets
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

movies = movies.merge(credits, on='title')

movies = movies[['id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

movies.dropna(inplace=True)
movies.reset_index(drop=True, inplace=True)


# Data Preprocessing
def convert(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L


movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)


# Extract top 3 cast members
def convert_3(obj):
    L = []
    counter = 0
    for i in ast.literal_eval(obj):
        if counter != 3:
            L.append(i['name'])
            counter += 1
        else:
            break
    return L

movies['cast'] = movies['cast'].apply(convert_3)

# Extract movie director
def fetch_director(obj):
    L = []
    for i in ast.literal_eval(obj):
        if i['job'] == 'Director':
            L.append(i['name'])
            break
    return L


movies['crew'] = movies['crew'].apply(fetch_director)

movies['overview'] = movies['overview'].apply(lambda x: x.split())

# Keep multi-word names as single tokens
movies['genres'] = movies['genres'].apply(lambda x: [i.replace(' ', '') for i in x])
movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(' ', '') for i in x])
movies['cast'] = movies['cast'].apply(lambda x: [i.replace(' ', '') for i in x])
movies['crew'] = movies['crew'].apply(lambda x: [i.replace(' ', '') for i in x])


# Feature Engineering: Combine movie information into tags
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

new_df = movies[['id', 'title', 'tags']].copy()

new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))
new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())


# NLP: Stemming using NLTK
ps = PorterStemmer()

def stem(obj):
    y = []
    for i in obj.split():
        y.append(ps.stem(i))
    return ' '.join(y)


new_df['tags'] = new_df['tags'].apply(stem)


# Text Vectorization: Convert text into numerical features
cv = CountVectorizer(max_features=500, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()


# Unsupervised ML: Calculate similarity using Cosine Similarity
similarity = cosine_similarity(vectors)


# Content-Based Movie Recommendation
def recommend(movie):
    # movies_index = new_df[new_df['title'] == movie].index[0]
    matches = new_df[new_df['title'].str.strip().str.lower() == movie.strip().lower()]
    if matches.empty:
        return None
    movies_index = matches.index[0]

    distances = similarity[movies_index]

    # Sort by similarity score and select the top 5 movies
    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]
    top = [i[0] for i in movies_list]
    names = [new_df.iloc[i].title for i in top]
    ids = [int(new_df.iloc[i].id) for i in top]

    with ThreadPoolExecutor(max_workers=5) as pool:
        posters = list(pool.map(fetch_poster, ids))

    return names, posters



