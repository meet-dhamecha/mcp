from huggingface_hub import InferenceClient
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("HUGGINGFACE_API_KEY")

client = InferenceClient(
    model="deepseek-ai/DeepSeek-V3.2",
    token=api_key
)
# Standard non-streaming response
def standard_response():
    print("=== Standard Response ===")
    response = client.chat_completion(
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant"},
            {"role": "user", "content": "What is Model Context Protocol (MCP)?"}
        ],
        max_tokens=200,
        temperature=0.6
    )
    
    print(response.choices[0].message.content)


# Streaming response
def streaming_response():
    print("\n=== Streaming Response ===")
    
    stream = client.chat_completion(
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant"},
            {"role": "user", "content": "Explain the benefits of MCP in 3 bullet points"}
        ],
        max_tokens=200,
        temperature=0.6,
        stream=True  # Enable streaming
    )
    
    for chunk in stream:
        # Check if chunk has choices before accessing
        if chunk.choices and len(chunk.choices) > 0:
            delta_content = chunk.choices[0].delta.content
            if delta_content:  # Only print if there's actual content
                print(delta_content, end="", flush=True)
    
    print()  # newline at the end


if __name__ == "__main__":
    # Run both methods
    standard_response()
    streaming_response()

