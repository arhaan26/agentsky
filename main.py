import os

from fast_flights import (
    get_flights,
    FlightQuery,
    Passengers,
    create_query
)
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
import pyfiglet
import streamlit as st

with st.sidebar:
    st.header("Flight Details")
    origin_airport = st.text_input("Origin Airport (IATA)", value="PNQ", max_chars=3).upper().strip()
    destination_airport = st.text_input("Destination Airport (IATA)", value="DEL", max_chars=3).upper().strip()
    travel_date = st.date_input("Enter the date", format="YYYY-MM-DD")
    adults = st.number_input("How many adults?", min_value=1, value=1, step=1)
    children = st.number_input("How many children?", min_value=0, value=0, step=1)
    currency = st.text_input("Currency?", value="USD", max_chars=3).upper().strip()

OPENROUTER_API_KEY=os.environ["OPENROUTER_API_KEY"]
model = ChatOpenAI(
    model="nvidia/nemotron-3.5-super-vl:free", 
    api_key=OPENROUTER_API_KEY, 
    base_url="https://openrouter.ai/api/v1"
)

def fetch_flights(origin, dest, grown_ups, kids, currency, date):
    query = create_query(
        flights=[
            FlightQuery(
                date=str(date),
                from_airport=origin,
                to_airport=dest
            ),
        ],
        seat="economy",
        trip="one-way",
        passengers=Passengers(adults=int(grown_ups), children=int(kids)),
        language="en-US",
        currency=currency
    )
    res = get_flights(query)
    return "\n".join(str(flight) for flight in res) if res else "No flights found."

if len(origin_airport) == 3 and len(destination_airport) == 3:
    try:
        st.spinner("Fetching your flights...")
        flights = fetch_flights(origin_airport, destination_airport, adults, children, currency, travel_date)
    except Exception as err:
        st.error(f"Cannot fetch flights. {err}")
        st.stop()
else:
    st.info("Please enter valid IATA code airports.")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant with access to flights. Answer the user's question using this piece of information. You may use also pre-existing knowledge you have been trained on?:"),
    ("human", "Question: {question}\n\nFlight Information:\n{flight_info}")
])

chain = {
    "question": RunnablePassthrough(),
    "flight_info": RunnableLambda(lambda _: flights)
}| prompt | model | StrOutputParser()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_prompt := st.chat_input("What do you want to ask about these flights?"):
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        full_response = st.write_stream(chain.stream(user_prompt))
    st.session_state.messages.append({"role": "assistant", "content": full_response})
