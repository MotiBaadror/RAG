
from langchain_groq import ChatGroq

from chatmodel import get_chat_model


async def get_response(msg: str):
    chat_model:ChatGroq = get_chat_model()
    response =  chat_model.invoke(msg)
    print(response.content)
    return response.content