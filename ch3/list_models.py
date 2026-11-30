import os
import openai
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    client = openai.OpenAI()
    models = client.models.list()

    for model in models.data:
        print(model)

