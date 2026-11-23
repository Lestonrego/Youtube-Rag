from groq import Groq

GROQ_API_KEY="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"

client = Groq(api_key=GROQ_API_KEY)

models = client.models.list()

for model in models.data:
    print(model.id)