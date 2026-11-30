from src.agent import HealthAgent


agent = HealthAgent()

response = agent.process_message(
    "I meet a guy, and he 25 years old "
    "he have a sore throat. "
    "HIS temperature is 37.7 C."
)
print(response)

# Continue the conversation by answering the field requested by the agent.
while response["status"] == "ask_followup":
    field = response["requested_field"]
    print("Agent:", response["message"])

    # Replace these demo answers with input() in an interactive app.
    demo_answers = {
        "Injury": "No",
        "Mental": "Alert",
        "Pain": "No",
        "NRS_pain": "2",
    }

    answer = demo_answers.get(field, "I don't know")
    print("User:", answer)
    response = agent.process_message(answer)

print("Final response:", response)
print("Current state:", agent.get_state())
