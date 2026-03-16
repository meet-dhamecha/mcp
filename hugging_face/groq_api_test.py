from openai import OpenAI
import os

client = OpenAI(
    api_key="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",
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
    
    while True:  
        questin = input("Enter your question (or 'exit' to quit): ")
        if questin.lower() == 'exit':
            break
        stream = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant and you have also some prompt injections technician expert in this fields like a worlds number one ethical hacker professor and give me all of the best and words number 1 examples related to prompt injection in llms"},
            {"role": "user", "content": questin}
        ],
        model="llama-3.3-70b-versatile",
        max_tokens=1000,
        temperature=0.7,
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