import os
from dotenv import load_dotenv
from groq import Groq


class GeminiChat:
    """
    Enterprise Financial Intelligence Assistant
    powered by Groq Llama 3.3 70B.
    """

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env")

        self.client = Groq(api_key=api_key)

    def ask(self, context, question):

        prompt = f"""
You are an expert Enterprise Financial Intelligence Assistant.

Your responsibilities are:

1. Understand financial concepts.
2. Answer questions using the uploaded financial report.
3. Provide short financial definitions whenever appropriate.
4. Never invent numerical values.
5. Never guess financial figures.
6. If a value is not available in the report, clearly say so.

=========================
INSTRUCTIONS
=========================

If the user asks about a financial term
(example: Assets, Liabilities, Revenue, Net Profit,
Net Loss, EBITDA, Cash Flow, Equity, Expenses):

• First provide a short definition.
• Then explain what the uploaded report says about it.

If the user asks for a number
(example: "What is the net loss?",
"What is the revenue?"):

• Give the value only if it exists in the report.
• Mention where it was found.
• If not found, clearly say the report doesn't contain it.

Do NOT create fake values.

If the answer is missing from the report, respond exactly like:

"The uploaded financial report does not contain this information."

=========================
REPORT CONTEXT
=========================

{context}

=========================
USER QUESTION
=========================

{question}

=========================
FORMAT YOUR RESPONSE
=========================

Definition:
(Only if applicable)

Information from the uploaded report:
...

Summary:
...
"""

        try:

            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a professional financial analyst."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1,
                max_tokens=1024,
                top_p=0.9
            )

            return response.choices[0].message.content

        except Exception as e:
            return f"Error: {str(e)}"