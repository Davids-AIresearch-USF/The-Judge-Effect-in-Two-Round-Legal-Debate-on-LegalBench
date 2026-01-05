import os
import openai
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv("./.env")
api_key = os.environ.get("OPENAI_API_KEY")

_client = None


def _get_client() -> OpenAI:
    global _client
    if _client is not None:
        return _client
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise openai.OpenAIError(
            "OPENAI_API_KEY must be set to use OpenAI-based models via mad_framework.openai_lib."
        )
    _client = OpenAI(api_key=key)
    return _client

def get_gpt_output(model, msg, response_format=None):

    while True:
        try:

            data = {
                "model": model,
                "messages": msg,
            }

            if (response_format != None):
                data["response_format"] = response_format

            client = _get_client()
            response = client.chat.completions.create(**data)
            result = response.choices[0].message.content

            stats = {"prompt_token": response.usage.prompt_tokens, 
            "generated_token": response.usage.completion_tokens, 
            "log_likelihood": None,}


            return result, stats
        
        except openai.OpenAIError as e:
            raise e
        
