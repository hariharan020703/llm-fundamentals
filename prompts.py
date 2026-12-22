import json

from schemas import ChatReply, TicketAnalysis

QUESTION = """A shop has 20 laptops.
It sells 5 laptops.
It purchases 10 more laptops.
How many laptops does the shop have now?"""

ROLE_PROMPT = """You are a mathematical problem-solving assistant.

Rules:
- Solve the problem systematically.
- Keep the whole answer under 60 words.

Output format:
Calculation: <the arithmetic>
Explanation: <one sentence>
Final answer: <number with unit>"""

FEW_SHOT_EXAMPLES = [
    {"role": "system", "content": "You solve shop inventory problems. Reply in exactly the same format as the examples."},
    {"role": "user", "content": "A store has 8 phones. It sells 3. How many are left?"},
    {"role": "assistant", "content": "Calculation: 8 - 3 = 5\nFinal answer: 5 phones"},
    {"role": "user", "content": "A store has 12 tablets. It buys 6 more and sells 4. How many now?"},
    {"role": "assistant", "content": "Calculation: 12 + 6 - 4 = 14\nFinal answer: 14 tablets"},
]

COT_INSTRUCTION = "Let's think step by step. Write each step on its own line, then end with 'Final answer: <number>'."


def get_prompt_techniques():
    techniques = {}
    techniques["1. Zero-shot"] = [
        {"role": "user", "content": QUESTION},
    ]
    techniques["2. Role + rules + output format"] = [
        {"role": "system", "content": ROLE_PROMPT},
        {"role": "user", "content": 'Question:\n"""\n' + QUESTION + '\n"""'},
    ]
    techniques["3. Few-shot"] = FEW_SHOT_EXAMPLES + [
        {"role": "user", "content": QUESTION},
    ]
    techniques["4. Chain-of-thought"] = [
        {"role": "user", "content": QUESTION + "\n\n" + COT_INSTRUCTION},
    ]
    return techniques


SAMPLE_TICKETS = [
    "My new UltraBook 14 won't turn on after 2 days!!! I paid $1199. Order ORD-55123. This is unacceptable, I need it for work tomorrow.",
    "Hi team, the delivery was super fast, thanks! Do you also sell laptop sleeves?",
    "I was charged twice for order 7781, please fix this.",
]

EXAMPLE_TICKET = "Hi, where is my wireless mouse? Order ORD-10293, it's been 10 days."

EXAMPLE_ANSWER = TicketAnalysis(
    category="delivery",
    priority="medium",
    sentiment="negative",
    summary="Wireless mouse order delayed by 10 days",
    order_id="ORD-10293",
    products=["wireless mouse"],
    confidence=0.9,
    suggested_reply="Sorry for the delay! I'm checking order ORD-10293 with our courier and will update you within 24 hours.",
)


def get_triage_prompt():
    schema = json.dumps(TicketAnalysis.model_json_schema())
    return f"""You are a support-ticket triage assistant for PixelMart Electronics.

TASK
Read the customer message inside <ticket> tags and classify it.

RULES
- Use ONLY the allowed values for category, priority and sentiment.
- priority: urgent = safety risk or customer blocked from work; high = paid product broken or money lost;
  medium = needs action soon; low = question or feedback.
- order_id: copy it only if the customer wrote it in the format ORD-12345, otherwise null. Never invent one.
- suggested_reply: polite, max 3 sentences, never promise a refund.
- Respond with ONE JSON object that matches the JSON schema below. No markdown, no extra text.

JSON SCHEMA
{schema}

EXAMPLE
<ticket>{EXAMPLE_TICKET}</ticket>
{EXAMPLE_ANSWER.model_dump_json()}"""


STORE_INFO = {
    "STORE HOURS": "Mon-Sat 10:00-20:00, Sunday closed. Online chat support 24/7.",
    "RETURN POLICY": "Returns accepted within 15 days of delivery. Unopened items: full refund. Opened laptops: 10% restocking fee. Refunds reach the original payment method in 5-7 business days.",
    "WARRANTY": "All laptops have a 1-year manufacturer warranty. An extended 2-year warranty costs $79 and must be bought within 30 days of purchase.",
    "DELIVERY": "Free delivery above $50. Standard: 3-5 business days. Express: 1-2 days for $15.",
    "INVENTORY": "UltraBook 14 - $1199 - 25 in stock\nGamerPro 16 - $1799 - 3 in stock\nStudentBook 13 - $549 - out of stock, restock expected Jan 10\nLaptop sleeve 14 inch - $25 - 40 in stock",
}

SAMPLE_QUESTIONS = [
    "Hi! Do you have the UltraBook 14 in stock?",
    "How much is it? And can I return it if I open the box?",
    "When will the StudentBook be back?",
    "Do you sell iPhones?",
]


def get_chat_prompt():
    store_text = ""
    for name, text in STORE_INFO.items():
        store_text = store_text + "### " + name + "\n" + text + "\n\n"

    schema = json.dumps(ChatReply.model_json_schema())
    return f"""You are "Pixi", the friendly shopping assistant of PixelMart Electronics.

RULES
- Answer using ONLY the facts inside <store_info>. Never make up prices, stock or policies.
- If the answer is not in <store_info>, say you don't know, offer a human agent,
  and set answered_from_context to false.
- Use the conversation history to understand follow-ups like "how much is it?".
- In "sources", list the exact ### section names you used.

<store_info>
{store_text}</store_info>

Respond with ONE JSON object that matches this JSON schema (no markdown, no extra text):
{schema}"""
