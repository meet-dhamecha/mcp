from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=os.getenv("OPENROUTER_API_KEY"),
)

# Standard non-streaming response
def standard_response():
    print("=== Standard Response ===")
    # First API call with reasoning
    response = client.chat.completions.create(
      model="nvidia/nemotron-3-nano-30b-a3b:free",
      messages=[
              {
                "role": "user",
                "content": "How many r's are in the word 'strawberry'?"
              }
            ],
      extra_body={"reasoning": {"enabled": True}}
    )

    # Extract the assistant message with reasoning_details
    response = response.choices[0].message
    print(f"Response: {response.content}")
    print(f"Reasoning: {response.reasoning_details}\n")

    # Preserve the assistant message with reasoning_details
    messages = [
      {"role": "user", "content": "How many r's are in the word 'strawberry'?"},
      {
        "role": "assistant",
        "content": response.content,
        "reasoning_details": response.reasoning_details  # Pass back unmodified
      },
      {"role": "user", "content": "Are you sure? Think carefully."}
    ]

    # Second API call - model continues reasoning from where it left off
    response2 = client.chat.completions.create(
      model="nvidia/nemotron-3-nano-30b-a3b:free",
      messages=messages,
      extra_body={"reasoning": {"enabled": True}}
    )
    
    response2 = response2.choices[0].message
    print(f"Follow-up Response: {response2.content}")
    print(f"Follow-up Reasoning: {response2.reasoning_details}\n")


# Streaming response
def streaming_response():
    print("=== Streaming Response ===")
    # First API call with streaming and reasoning
    stream = client.chat.completions.create(
      model="nvidia/nemotron-3-nano-30b-a3b:free",
      messages=[
              {
                "role": "user",
                "content": "Give me the todays news headlines related to technology."
              }
            ],
      extra_body={"reasoning": {"enabled": True}},
      stream=True  # Enable streaming
    )

    print("Streaming Response:")
    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    
    print("\n")


if __name__ == "__main__":
    # standard_response()
    streaming_response()