import json
import os
import sys

import tiktoken
from groq import BadRequestError, Groq
from pydantic import ValidationError

import prompts
from schemas import ChatReply, TicketAnalysis

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
TOKEN_LIMIT = 150

encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text):
    tokens = encoding.encode(text)
    return len(tokens)


def count_message_tokens(messages):
    total = 0
    for message in messages:
        total = total + count_tokens(message["content"]) + 4
    return total


def ask_llm(messages, json_mode=False):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("GROQ_API_KEY is not set. Run this first:  $env:GROQ_API_KEY = \"gsk_...\"")
        sys.exit()

    client = Groq(api_key=api_key)

    if json_mode:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
    else:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.3,
        )

    print("   tokens -> estimated:", count_message_tokens(messages),
          "| actual prompt:", response.usage.prompt_tokens,
          "| reply:", response.usage.completion_tokens)

    return response.choices[0].message.content


def ask_structured(messages, model_class):
    messages = messages.copy()

    for attempt in range(1, 4):
        try:
            raw = ask_llm(messages, json_mode=True)
            result = model_class.model_validate_json(raw)
            return result
        except BadRequestError:
            print("   attempt", attempt, "-> API could not create valid JSON, trying again")
        except ValidationError as error:
            print("   attempt", attempt, "-> pydantic found", error.error_count(), "error(s), asking the model to fix it")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "Your JSON failed validation:\n" + str(error) + "\nReturn the corrected JSON object only."})

    print("   could not get valid JSON after 3 attempts")
    return None


def demo_prompt_engineering():
    print("\n========== DEMO 1: Prompt Engineering ==========")

    techniques = prompts.get_prompt_techniques()
    for name, messages in techniques.items():
        print("\n---", name, "---")
        answer = ask_llm(messages)
        print(answer)

    print("\nSame question, different prompts -> different format, length and token cost.")


def demo_pydantic():
    print("\n========== DEMO 2: Pydantic Validation ==========")

    good_json = """{
        "category": "technical",
        "priority": "high",
        "sentiment": "angry",
        "summary": "Laptop does not power on",
        "order_id": " ord-55123 ",
        "products": ["UltraBook 14"],
        "confidence": 0.92,
        "suggested_reply": "Sorry about this! Please hold the power button for 30 seconds, if it still fails we will replace it."
    }"""

    ticket = TicketAnalysis.model_validate_json(good_json)
    print("\nValid JSON -> Python object")
    print("   priority :", ticket.priority)
    print("   order_id :", ticket.order_id, "(cleaned by the validator)")
    print("   escalate :", should_escalate(ticket))

    bad_data = {
        "category": "hardware",
        "priority": "super-high",
        "sentiment": "angry",
        "summary": "Broken",
        "order_id": "12345",
        "confidence": 1.7,
        "suggested_reply": "ok",
    }

    print("\nInvalid data -> pydantic shows every mistake")
    try:
        TicketAnalysis.model_validate(bad_data)
    except ValidationError as error:
        print(error)

    schema = json.dumps(TicketAnalysis.model_json_schema())
    print("\nJSON schema created from the model (this goes into the prompt):")
    print("  ", schema[:300], "...")
    print("   schema size:", count_tokens(schema), "tokens")


def should_escalate(ticket):
    if ticket.priority == "high" or ticket.priority == "urgent":
        return True
    if ticket.sentiment == "angry":
        return True
    return False


def demo_structured_output():
    print("\n========== DEMO 3: Structured Output - Ticket Triage ==========")

    system_prompt = prompts.get_triage_prompt()
    print("System prompt size:", count_tokens(system_prompt), "tokens")

    for ticket_text in prompts.SAMPLE_TICKETS:
        print("\nTICKET:", ticket_text)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "<ticket>" + ticket_text + "</ticket>"},
        ]
        ticket = ask_structured(messages, TicketAnalysis)
        if ticket is None:
            continue

        print("   category  :", ticket.category)
        print("   priority  :", ticket.priority)
        print("   sentiment :", ticket.sentiment)
        print("   confidence:", ticket.confidence)
        print("   summary   :", ticket.summary)
        print("   order_id  :", ticket.order_id)
        print("   products  :", ticket.products)
        print("   reply     :", ticket.suggested_reply)

        if should_escalate(ticket):
            print("   ACTION -> escalate to a senior agent")
        elif ticket.confidence < 0.6:
            print("   ACTION -> send to human review")
        else:
            print("   ACTION -> send the suggested reply")


def trim_history(history):
    while len(history) > 2 and count_message_tokens(history) > TOKEN_LIMIT:
        history.pop(0)
        history.pop(0)
        print("   history is over", TOKEN_LIMIT, "tokens -> removed the oldest question and answer")


def chat_with_pixi(question, system_message, history):
    history.append({"role": "user", "content": question})
    trim_history(history)

    print("   context -> system:", count_message_tokens([system_message]), "tokens | history:",
          count_message_tokens(history), "tokens |", len(history), "messages")

    reply = ask_structured([system_message] + history, ChatReply)
    if reply is None:
        history.pop()
        return

    history.append({"role": "assistant", "content": reply.answer})

    print("Pixi:", reply.answer)
    if reply.follow_up_question:
        print("     ", reply.follow_up_question)
    print("   grounded:", reply.answered_from_context, "| sources:", reply.sources)

    for source in reply.sources:
        if source not in prompts.STORE_INFO:
            print("   WARNING -> model used a source that does not exist:", source)

    if not reply.answered_from_context:
        print("   ACTION -> answer not in store info, hand over to a human agent")


def demo_context_chat():
    print("\n========== DEMO 4: Context - Shop Assistant with Memory ==========")

    system_message = {"role": "system", "content": prompts.get_chat_prompt()}
    history = []

    print("Sample conversation:")
    for question in prompts.SAMPLE_QUESTIONS:
        print("\nYou :", question)
        chat_with_pixi(question, system_message, history)

    print("\nNow your turn. Press Enter on an empty line to quit.")
    while True:
        question = input("\nYou : ").strip()
        if question == "":
            break
        chat_with_pixi(question, system_message, history)


def main():
    print("LLM Concepts Demo - model:", MODEL)
    print("1. Prompt engineering")
    print("2. Pydantic validation (no API key needed)")
    print("3. Structured output - ticket triage")
    print("4. Context - shop assistant with memory")
    print("5. Run all")

    choice = input("Choose a demo (1-5): ").strip()

    if choice == "1":
        demo_prompt_engineering()
    elif choice == "2":
        demo_pydantic()
    elif choice == "3":
        demo_structured_output()
    elif choice == "4":
        demo_context_chat()
    elif choice == "5":
        demo_prompt_engineering()
        demo_pydantic()
        demo_structured_output()
        demo_context_chat()
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
