import requests
import os
import time
import argparse
import chromadb
from chromadb.utils import embedding_functions
from letterboxdpy.watchlist import Watchlist
from dotenv import load_dotenv
import google.generativeai as genai
load_dotenv()

def getWatchList(username):
    watchlist = Watchlist(username)
    data = watchlist.get_movies()

    movies = [(v['name'], v['year']) for v in data.values()]
    all_documents = []
    for name, year in movies:
        headers = {
            "accept": "application/json",
            "Authorization": f"Bearer {os.getenv('TMDB_READ_ACCESS_TOKEN')}"
        }
        url = f"https://api.themoviedb.org/3/search/movie?query={name}&include_adult=true&language=en-US&page=1"
        response = requests.get(url, headers=headers)
        results = response.json().get('results', [])
        if not results:
            print(f"No TMDB match for: {name}")
            continue
        movie_id = results[0]['id']

        detail_url = f"https://api.themoviedb.org/3/movie/{movie_id}?language=en-US"
        tmdb_data = requests.get(detail_url, headers=headers).json()

        doc = build_document(tmdb_data)
        all_documents.append({"id": str(movie_id), "text": doc, "metadata": {"title": tmdb_data["title"], "year": tmdb_data.get("release_date", "")[:4]}})


        time.sleep(0.25)

    return all_documents

def build_document(tmdb_data):
    genres = ", ".join([g["name"] for g in tmdb_data.get("genres", [])])
    
    return f"""
    Title: {tmdb_data["title"]} ({tmdb_data.get("release_date", "")[:4]})
    Genres: {genres}
    Runtime: {tmdb_data.get("runtime", "N/A")} minutes
    Tagline: {tmdb_data.get("tagline", "")}
    Overview: {tmdb_data.get("overview", "")}
    TMDB Rating: {tmdb_data.get("vote_average", "N/A")}
    """.strip()

def store_in_chroma(documents):
    client = chromadb.PersistentClient(path="./watchlist_db")

    gemini_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
        api_key=os.getenv("GEMINI_API_KEY"),
        model_name="models/gemini-embedding-001"
    )

    collection = client.get_or_create_collection(
        name="watchlist",
        embedding_function=gemini_ef
    )

    collection.add(
        ids=[d["id"] for d in documents],
        documents=[d["text"] for d in documents],
        metadatas=[d["metadata"] for d in documents]
    )

    print(f"Stored {len(documents)} movies")
    return collection


def recommend(mood: str, collection, n=5):
    results = collection.query(
        query_texts=[mood],
        n_results=n
    )
    return results["documents"][0], results["metadatas"][0]

def parse_args():
    parser = argparse.ArgumentParser(description="Movie recommendation bot")
    parser.add_argument("username", type=str, help="Letterboxd username")
    parser.add_argument("mood", type=str, help="Your current mood or vibe")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    documents = getWatchList(args.username)
    collection = store_in_chroma(documents)
    
    docs, metas = recommend(args.mood, collection)
    
    for doc, meta in zip(docs, metas):
        print(f"→ {meta['title']} ({meta['year']})\n")