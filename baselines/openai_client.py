from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')

client = OpenAI()
client_vllm = OpenAI(
    base_url="http://localhost:3000/v1"
)

def call_chatgpt(system_prompt, user_prompt):
    """
    Calls OpenAI ChatGPT API with the given prompt.
    Returns the model's response.
    """
    print("Calling gpt-4o-mini")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "developer", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content

def call_mistral(system_prompt, user_prompt):
    """
    Calls locally deployed Mistral model
    """
    print("Calling Mistral-7b")
    response = client_vllm.chat.completions.create(
        model="mistralai/Mistral-7B-Instruct-v0.2",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content

def call_llama(system_prompt, user_prompt):
    """
    Calls locally deployed Llama model
    """
    print("Calling Llama-7b")
    response = client_vllm.chat.completions.create(
        model="meta-llama/Llama-3.1-8B-Instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content