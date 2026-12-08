import argparse
import openai
import pandas as pd
import time
import os
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def create_prompt(text):
    """ Generates prompt for sentiment classification.

    Args:
        text: classify this text

    Returns:
        input for LLM
    """
    task = "Is the sentiment positive or negative?"
    answer_format = "Answer ('Positive'/'Negative')"
    
    return f"{text}\n{task}\n{answer_format}"

def call_llm(prompt):
    """ Query large language model and return answer.
    
    Args:
        prompt: input prompt for the language model.
    
    Returns:
        Answer by the LLM
    """
    for num_retries in range(1, 4):
        try:
            response = client.chat.completions.create(
                model="gpt-6-luna",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            return response.choices[0].message.content
        except:
            time.sleep(num_retries * 2)
    
    raise Exception("Cannot query OpenAI model.")

def classify(text):
    """ Classify the input text.

    Args:
        text: the text to classify
    
    Returns:
        name of the class
    """

    prompt = create_prompt(text)
    label = call_llm(prompt)

    return label

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('file_path', type=str, help='Path to the input file')
    args = parser.parse_args()

    df = pd.read_csv(args.file_path)
    df['class'] = df['text'].apply(classify)
    statistics = df['class'].value_counts()
    print(statistics)
    df.to_csv("results.csv")

