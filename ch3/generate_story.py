import openai, os
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    messages = [
        {
            "role": "system",
            "content": "You are a creative writing assistant.",
        },
        {
            "role": "user",
            "content": "Write a short story about a robot who discovers music in 5 sentences.",
        },
    ]

    result = client.chat.completions.create(
        model="gpt-6-luna",
        messages=messages
    )

    print(result)
    print(f"Content: \n {result.choices[0].message.content}")