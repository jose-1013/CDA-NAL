import os

key = input("OpenAI API 키 입력: ").strip()

with open(".env", "w") as f:
    f.write(f"OPENAI_API_KEY={key}\n")

print("저장 완료!")
