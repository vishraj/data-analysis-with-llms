import argparse
import openai
import pandas as pd
import time
import os
import re
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def create_prompt(text, attributes):
    """ 
        Generates prompt for information extraction.

        Args:
            text: extract information from this text
            attributes: the list of attributes
        
        Returns:
            the input for the LLM.
    """
    parts = []

    parts += ["Extract the following properties into a table:"]
    parts += [",".join(attributes)]

    parts += [f"Text Source: {text}"]

    parts += [
        ("Mark the beginning of the table with <BeginTable> "
         " and the end of the table with <EndTable>.")
    ]

    parts += [
        "Separate rows by newline symbols and separate fields by pipe symbols (|)"
    ]

    parts += [
        ("Omit the table header and insert values "
         "in attribute order from above.")
    ]

    parts += [
        "Use the placeholder <NA> if the value for an attribute is not available"
    ]

    return "\n".join(parts)

def call_llm(prompt):
    """
    Call the LLM and return the answer.

    Args:
        prompt: the prompt to the LLM
    
    Returns:
        answer by the LLM.
    """
    for nr_retries in range(1, 4):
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
        except Exception as e:
            print(e)
            time.sleep(nr_retries * 2)
    
    raise Exception("Cannot query the OpenAI model.")
    
def post_process(raw_answer):
    """
        Extract the fields from the answer text.

        Args:
            raw_answer: the response from the LLM.
        
        Returns:
            list of result rows.
    """
    table_text = re.findall('<BeginTable>(.*)<EndTable>', raw_answer, re.DOTALL)[0]

    results = []
    for raw_row in table_text.split("\n"):
        if raw_row:
            row = raw_row.split("|")
            row = [field.strip() for field in row]
            row =[field for field in row if field]
            results.append(row)
    
    return results
    
def extract_rows(text, attributes):
    """ 
        Extract values for the attributes from text

        Args:
            text: extract information from this text.
            attributes: list of attributes to extract
        
        Returns:
            list of rows with attribute values
    """
    prompt = create_prompt(text, attributes)
    raw_result = call_llm(prompt)
    processed_result = post_process(raw_result)
    return processed_result
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file_path", type=str, help="Path to the input file")
    parser.add_argument("attributes", type=str, help="Attribute List")
    args = parser.parse_args()

    input_df = pd.read_csv(args.file_path)
    attributes = args.attributes.split("|")

    extractions = []
    for text in input_df['text'].values:
        extractions += extract_rows(text, attributes)
    
    result_df = pd.DataFrame(extractions)
    result_df.columns = attributes
    result_df.to_csv("extracted_text.csv", index=False)