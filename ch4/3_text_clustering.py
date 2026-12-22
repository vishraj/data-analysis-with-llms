import argparse
import openai
import pandas as pd
import time
import os

from dotenv import load_dotenv
from sklearn.cluster import KMeans

load_dotenv()
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_embedding(text):
    for nr_retries in range(1, 4):
        try:
            response = client.embeddings.create(
                model="text-embedding-ada-002",
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(e)
            time.sleep(nr_retries * 2)
    raise Exception("Cannot query OpenAI model!")

def get_kmeans(embeddings, k):
    kmeans = KMeans(n_clusters=k, init="k-means++")
    kmeans.fit(embeddings)
    return kmeans.labels_


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file_path", type=str, help='Path to input file')
    parser.add_argument("nr_clusters", type=int, help='Number of clusters')
    args = parser.parse_args()

    df = pd.read_csv(args.file_path)
    embeddings = df['text'].apply(get_embedding)
    labels = get_kmeans(list(embeddings), args.nr_clusters)
    df['cluster_id'] = labels

    df.to_csv('clustering_results.csv', index=False)
    

