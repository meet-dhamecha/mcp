from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

# # Standard non-streaming response
# def standard_response():
#     print("=== Standard Response ===")
#     response = client.chat.completions.create(
#         messages=[
#             {"role": "system", "content": "You are a helpful AI assistant"},
#             {"role": "user", "content": "Explain the importance of fast language models"}
#         ],
#         model="mixtral-8x7b-32768",
#         max_tokens=200,
#         temperature=0.7
#     )
#     print(response.choices[0].message.content)

# Streaming response
def streaming_response():
    print("\n=== Streaming Response ===")
    
    stream = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant"},
            {"role": "user", "content": "Give me the answer of 2 + 2 * 9 = ? and also give me the full form of (PEMDAS)."}
        ],
        model="openai/gpt-oss-120b",
        max_tokens=200,
        temperature=1.0,
        stream=True  # Enable streaming
    )
    
    # Print each chunk as it arrives
    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    
    print()  # newline at the end


if __name__ == "__main__":
    # standard_response()
    streaming_response()