import streamlit as st

from src.agent import HealthAgent


def initialize_session() -> None:
    if "agent" not in st.session_state:
        st.session_state.agent = HealthAgent()

    if "messages" not in st.session_state:
        st.session_state.messages = []


def reset_conversation() -> None:
    st.session_state.agent.reset()
    st.session_state.messages = []


def display_agent_response(response: dict) -> None:
    status = response["status"]

    if status == "ask_followup":
        st.chat_message("assistant").write(
            response["message"]
        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response["message"],
            }
        )

    elif status == "red_flag":
        message = (
            "A potentially critical warning sign was detected. "
            "Immediate medical assessment may be required."
        )

        st.chat_message("assistant").error(message)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": message,
            }
        )

    elif status == "completed":
        prediction = response["prediction"]

        label = prediction["label"]
        probability = prediction[
            "predicted_emergency_probability"
        ]

        message = (
            f"Assessment result: **{label}**\n\n"
            f"Predicted Emergency probability: "
            f"**{probability:.2%}**"
        )

        st.chat_message("assistant").write(message)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": message,
            }
        )


def run_app() -> None:
    st.set_page_config(
        page_title="Intelligent Health Agent",
        page_icon="🩺",
        layout="centered",
    )

    initialize_session()

    st.title("Intelligent Health Agent")

    st.write(
        "Describe your current symptoms and provide any "
        "health information available to you."
    )

    if st.button("Start new chat"):
        reset_conversation()
        st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    user_message = st.chat_input(
        "Describe your symptoms..."
    )

    if user_message:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_message,
            }
        )

        with st.chat_message("user"):
            st.write(user_message)

        response = st.session_state.agent.process_message(
            user_message
        )

        display_agent_response(response)

    with st.expander("My current symptoms"):
        st.json(
            st.session_state.agent.get_state()
        )