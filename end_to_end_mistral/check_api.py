import os
from pathlib import Path
import dotenv
from mistralai import Mistral

dotenv.load_dotenv(Path(__file__).with_name(".env.save"))

key = os.environ.get("MISTRAL_API_KEY")
print("Key loaded:", bool(key))

client = Mistral(api_key=key)
models = client.models.list()
print("✅ Key works.")
print("First few models:", [m.id for m in models.data[:5]])