from dotenv import load_dotenv
from openai import OpenAI
import json
import os
import sys

current_dir = os.path.dirname(__file__)
prompts_path = os.path.join(current_dir, "..", "prompts")
sys.path.append(os.path.abspath(prompts_path))
from module_6_prompt import PROMPT_PLANNER

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
SYSTEM_PROMPT= PROMPT_PLANNER

client = OpenAI(api_key=API_KEY)

def generate_plan(query: str, state_memory_json: str, model_name: str = "gpt-5") -> dict:
    USER_PROMPT=f" Generate a plan for query:{query} and state_memory_json:{state_memory_json}"

    response = client.chat.completions.create(
        model=model_name,   # or your desired model (gpt-5, gpt-5-mini, etc.)
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT}
        ],
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content

    # Ensure planner_response is a JSON object, not an escaped JSON string
    if isinstance(content, str):
        try:
            planner_json = json.loads(content)
        except json.JSONDecodeError:
            planner_json = {"raw": content}
    else:
        planner_json = content

    return {
        "query": query,
        "state_memory_json": state_memory_json,
        "model": model_name,
        "planner_response": planner_json,
    }

def main():
    print("Planner Agent Response:")
    query = "Why are my gold customers complaining about late deliveries and what are the reasons for delivery to a wrong address broken out by percentage?"
    state_memory_json = ""
    response = generate_plan(query, state_memory_json, model_name="gpt-5")
    print(json.dumps(response, indent=2))

if __name__ == "__main__":
    main()