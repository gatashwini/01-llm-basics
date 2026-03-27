import os
import json
import pandas as pd
from groq import Groq
from dotenv import load_dotenv

# ── SETUP ──────────────────────────────────────────────────────────────────────
# load_dotenv() reads the .env file in your project folder and loads all
# key=value pairs as environment variables so os.getenv() can access them.
# This keeps your API keys OUT of your source code.
load_dotenv()

# os.getenv("GROQ_API_KEY") reads the value of GROQ_API_KEY from the .env file.
# The Groq() client uses this key to authenticate every request you send.
# Without a valid key, the API will reject your requests with a 401 error.
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# This is the LLM model we are using on Groq's servers.
# llama-3.3-70b-versatile = Meta's Llama 3.3 model with 70 billion parameters.
# 70B means it has 70 billion internal numerical weights learned during training.
# Larger models are generally smarter but slower. This is the best free model
# available on Groq as of 2025.
MODEL = "llama-3.3-70b-versatile"


# ── HELPER FUNCTION ────────────────────────────────────────────────────────────
def ask_llm(user_message, system_message=None, temperature=0.7):
    """
    Central function that sends a prompt to the LLM and returns the response.

    HOW IT WORKS INTERNALLY:
    - Your text is broken into tokens (roughly 1 token = 4 characters)
    - Tokens are sent as numbers to Groq's servers over HTTPS
    - The model predicts the next most likely token, one at a time
    - All predicted tokens are assembled into text and returned to you
    - The whole round trip takes under 1 second on Groq

    PARAMETERS:
    user_message   : the actual question or task you want the LLM to do
    system_message : background instructions that shape HOW the model behaves.
                     The user never sees this — it is only for the model.
                     Example: "You are a helpful data science assistant."
    temperature    : controls randomness of token selection at each step.
                     0.0 = always pick the highest probability token (deterministic)
                     1.0 = sample from probability distribution (creative/varied)
                     Used like a dial: turn down for facts, turn up for creativity.
    """

    # The messages list is the conversation history sent to the model.
    # LLMs are stateless — they have no memory between calls.
    # Every call must include the full conversation history from scratch.
    messages = []

    # The system role sets the model's persona, rules, and constraints.
    # It is processed before the user message and has strong influence
    # on the model's behaviour throughout the conversation.
    if system_message:
        messages.append({
            "role": "system",
            "content": system_message
        })

    # The user role is the actual input from the human side.
    # In a real chatbot, this would be what the user typed.
    messages.append({
        "role": "user",
        "content": user_message
    })

    # client.chat.completions.create() is the API call to Groq.
    # It follows the OpenAI API standard so skills transfer to GPT-4 too.
    # max_tokens=500 caps the response length to avoid hitting rate limits.
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=500
    )

    # response.choices is a list because the API can return multiple completions.
    # We always use choices[0] — the first (and usually only) completion.
    # .message.content extracts just the text string from the response object.
    return response.choices[0].message.content


# ── TECHNIQUE 1: ZERO-SHOT PROMPTING ──────────────────────────────────────────
def zero_shot():
    """
    THEORY: Zero-shot prompting
    ----------------------------
    Zero-shot means you give the model NO examples of what you want.
    You just describe the task and ask directly.

    The model answers purely from what it learned during pre-training
    on billions of text documents from the internet.

    WHEN TO USE:
    - Simple, well-known tasks the model has definitely seen before
    - Quick prototyping when you do not have examples ready
    - Tasks where accuracy does not need to be extremely high

    LIMITATION:
    - For unusual tasks or edge cases, the model may guess incorrectly
    - No examples means the model decides the output format itself
    - Less reliable than few-shot for production systems
    """
    print("\n" + "-"*60)
    print("TECHNIQUE 1: ZERO-SHOT PROMPTING")
    print("-"*60)

    # We instruct the model to classify sentiment with no examples given.
    # temperature=0.0 makes the output deterministic -- same result every run.
    # This is important for classification tasks where consistency matters.
    prompt = """Classify the sentiment of this review as
POSITIVE, NEGATIVE, or NEUTRAL. Reply with just one word.

Review: 'The product arrived late but works perfectly.'"""

    result = ask_llm(prompt, temperature=0.0)
    print(f"Prompt   : {prompt}")
    print(f"Response : {result}")
    return result


# ── TECHNIQUE 2: FEW-SHOT PROMPTING ───────────────────────────────────────────
def few_shot():
    """
    THEORY: Few-shot prompting
    --------------------------
    Few-shot means you provide 2-5 examples (shots) of input-output pairs
    BEFORE asking your actual question. The model learns the pattern from
    your examples and applies it to the new input.

    This is sometimes called "in-context learning" -- the model learns
    from examples inside the prompt itself, without any weight updates.
    No training happens. The model just pattern-matches at inference time.

    WHEN TO USE:
    - Custom classification categories the model may not know well
    - When you need a very specific output format
    - When zero-shot gives inconsistent or wrong results
    - When you have a few labelled examples available

    INTERVIEW TIP:
    Few-shot prompting is a form of in-context learning. It does NOT
    update the model weights. It is different from fine-tuning.
    Fine-tuning permanently changes the model; few-shot does not.
    """
    print("\n" + "-"*60)
    print("TECHNIQUE 2: FEW-SHOT PROMPTING")
    print("-"*60)

    # We give 4 examples (4-shot) before asking the real question.
    # Notice how the format is consistent: Review → LABEL
    # The model learns this pattern and applies it to the last review.
    # temperature=0.0 for reproducibility in classification.
    prompt = """Classify sentiment. Learn from these examples:

Review: "Amazing product, exceeded expectations!" -> POSITIVE
Review: "Terrible quality, broke after one day."  -> NEGATIVE
Review: "Package arrived on Tuesday."             -> NEUTRAL
Review: "Not great, not terrible."                -> NEUTRAL

Now classify this:
Review: "The product arrived late but works perfectly." ->"""

    result = ask_llm(prompt, temperature=0.0)
    print(f"Response : {result}")
    print("Note: Few-shot is more reliable than zero-shot for edge cases.")
    return result


# ── TECHNIQUE 3: CHAIN-OF-THOUGHT PROMPTING ───────────────────────────────────
def chain_of_thought():
    """
    THEORY: Chain-of-Thought (CoT) prompting
    -----------------------------------------
    Introduced in the paper "Chain-of-Thought Prompting Elicits Reasoning
    in Large Language Models" (Wei et al., 2022, Google Brain).

    Key insight: LLMs generate text left to right, token by token.
    When you ask for the answer directly, the model generates it in one step.
    When you ask it to "think step by step", the intermediate reasoning
    tokens become part of the context, helping the model get to the right
    final answer.

    It is like the difference between:
    - A student who writes just the final answer (often wrong)
    - A student who shows all working (more likely to be correct)

    The intermediate steps are not wasted -- they actively help the model.

    WHEN TO USE:
    - Multi-step arithmetic and word problems
    - Logical deduction and puzzle solving
    - Any task requiring more than one reasoning step
    - Complex code debugging

    WHEN NOT TO USE:
    - Simple factual questions (adds unnecessary tokens and cost)
    - Single-step classification tasks
    """
    print("\n" + "-"*60)
    print("TECHNIQUE 3: CHAIN-OF-THOUGHT PROMPTING")
    print("-"*60)

    # We test the same problem two ways to show the difference.
    problem = """A data team has 8 members.
Half are data scientists, a quarter are ML engineers, the rest are analysts.
Each data scientist handles 3 projects, each ML engineer handles 5 projects.
How many total projects are handled by data scientists and ML engineers combined?"""

    # Version 1: direct answer (no chain-of-thought)
    # The model jumps straight to an answer without showing reasoning.
    # This is faster but more error-prone for multi-step problems.
    print("Without Chain-of-Thought (direct answer):")
    result_direct = ask_llm(problem, temperature=0.0)
    print(f"Response: {result_direct}")

    # Version 2: chain-of-thought (add "Think step by step" at the end)
    # This one simple phrase triggers the model to show its reasoning.
    # The model writes out intermediate steps which it then uses as context
    # to arrive at the correct final answer.
    cot_problem = problem + "\n\nThink through this step by step:"

    print("\nWith Chain-of-Thought (step by step reasoning):")
    result_cot = ask_llm(cot_problem, temperature=0.0)
    print(f"Response: {result_cot}")

    return result_cot


# ── TECHNIQUE 4: ROLE / SYSTEM PROMPTING ──────────────────────────────────────
def role_prompting():
    """
    THEORY: Role and System Prompting
    ----------------------------------
    The system message is a special instruction layer that runs before
    any user message. It sets the model's:
    - Persona (who it is)
    - Expertise level (how technical to be)
    - Tone (formal, casual, concise, detailed)
    - Constraints (what it must or must not do)
    - Output format (always use bullet points, always respond in French, etc.)

    The system prompt is extremely powerful because it influences every
    single response in the conversation, not just one reply.

    In production applications, the system prompt is written by the developer
    and is hidden from end users. Users only see the conversation.

    EXAMPLES IN INDUSTRY:
    - Customer service bot: "You are a support agent for Siemens. Only discuss
      Siemens products. Never mention competitor brands."
    - Code assistant: "You are a senior Python developer. Always write PEP8
      compliant code with docstrings."
    - RAG system: "Answer ONLY based on the provided context. If the answer
      is not in the context, say you do not know."
    """
    print("\n" + "-"*60)
    print("TECHNIQUE 4: ROLE / SYSTEM PROMPTING")
    print("-"*60)

    # We ask the exact same question to three different personas.
    # Notice how dramatically the answers differ in tone and depth.
    # The question itself does not change -- only the system message changes.
    question = "What is the difference between bagging and boosting?"

    roles = [
        {
            "name": "Senior Data Scientist",
            # Technical persona -- uses correct terminology, assumes knowledge
            "system": """You are a senior data scientist with 10 years of experience.
You explain concepts technically and precisely using correct ML terminology.
Keep answers to 3 sentences maximum."""
        },
        {
            "name": "Teacher for Beginners",
            # Simplified persona -- uses analogies, avoids jargon
            "system": """You are a patient teacher explaining ML to complete beginners.
Use simple everyday analogies that anyone can understand. Avoid all technical jargon.
Keep answers to 3 sentences maximum."""
        },
        {
            "name": "Interview Coach",
            # Interview-ready persona -- structured, impressive, concise
            "system": """You are an interview coach preparing candidates for ML engineer roles.
Give a model answer that would impress a hiring panel at a top European tech company.
Keep answers to 4 sentences maximum."""
        }
    ]

    for role in roles:
        print(f"\n  Persona: {role['name']}")
        # temperature=0.3 gives slightly varied but still focused responses
        result = ask_llm(question, system_message=role["system"], temperature=0.3)
        print(f"  Answer : {result}")

    return "Role prompting complete"


# ── TECHNIQUE 5: TEMPERATURE EXPERIMENT ───────────────────────────────────────
def temperature_experiment():
    """
    THEORY: Temperature and Sampling
    ----------------------------------
    At every token generation step, the model produces a probability
    distribution over its entire vocabulary (roughly 32,000 possible tokens).

    Example distribution for the word after "The sky is":
        blue  -> 45%
        clear -> 30%
        dark  -> 15%
        red   -> 5%
        pizza -> 0.01%
        ...

    Temperature SCALES this distribution before sampling:

    temperature = 0.0 (deterministic):
        Always picks the highest probability token (blue -> 45%).
        Same input always gives same output.
        Best for: factual Q&A, JSON extraction, code generation,
                  any task where you need consistent results.

    temperature = 0.7 (balanced):
        Samples from the distribution. blue or clear likely, dark possible.
        Default for most applications.
        Best for: chatbots, summarization, general conversation.

    temperature = 1.0 (creative):
        Full probability distribution used. More surprising word choices.
        Best for: creative writing, brainstorming, generating diverse ideas.

    temperature > 1.0 (very random):
        Distribution is flattened. Low probability tokens become likely.
        Outputs often become incoherent. Rarely used in practice.

    INTERVIEW TIP:
    Temperature is related to the concept of "softmax temperature" in
    neural networks. It is the T in softmax(logits / T).
    """
    print("\n" + "-"*60)
    print("TECHNIQUE 5: TEMPERATURE EXPERIMENT")
    print("-"*60)

    # We use a creative task where temperature differences are most visible.
    # For factual tasks, temperature has very little effect on accuracy.
    prompt = "Write a one-sentence tagline for an AI-powered data analytics product."
    temperatures = [0.0, 0.3, 0.7, 1.0, 1.5]
    results = []

    print(f"Prompt: {prompt}\n")

    for temp in temperatures:
        result = ask_llm(prompt, temperature=temp)
        results.append({
            "temperature": temp,
            "output": result
        })
        print(f"  temp={temp}: {result}")

    # Save to CSV so you can show experimental results on your GitHub README.
    # This demonstrates scientific thinking -- running experiments to understand
    # model behaviour, not just using it as a black box.
    df = pd.DataFrame(results)
    df.to_csv("temperature_experiment.csv", index=False)
    print("\nResults saved to temperature_experiment.csv")

    return df


# ── TECHNIQUE 6: STRUCTURED OUTPUT (JSON) ─────────────────────────────────────
def structured_output():
    """
    THEORY: Structured Output and Information Extraction
    -----------------------------------------------------
    In production AI applications, you almost never want free-form text
    as the final output. You need structured data that your application
    can reliably parse and use.

    Example: if you are building a CV parser, you need:
        {"name": "Maria", "role": "ML Engineer", "skills": ["Python", "PyTorch"]}
    Not:
        "Maria is an ML Engineer who knows Python and PyTorch."

    The first can be stored in a database, displayed in a UI, and processed
    programmatically. The second requires additional parsing and is fragile.

    TECHNIQUE:
    1. In the system prompt, instruct the model to respond ONLY in JSON.
    2. Define exactly which keys you expect.
    3. Set temperature=0.0 for consistent structure.
    4. Parse with json.loads() in Python.
    5. Handle parsing failures gracefully (the model sometimes adds
       extra text despite instructions).

    PRODUCTION NOTE:
    For critical production use, look into:
    - OpenAI's function calling / tool use feature
    - Instructor library (wraps Groq/OpenAI with Pydantic validation)
    - Outlines library (guarantees valid JSON output)
    These give guaranteed structured output without relying on the model
    to follow instructions perfectly.
    """
    print("\n" + "-"*60)
    print("TECHNIQUE 6: STRUCTURED OUTPUT (JSON)")
    print("-"*60)

    # The system message is the key here.
    # We explicitly say: only JSON, no markdown, no explanation.
    # "No markdown" is important because models often wrap JSON in ```json blocks.
    system = """You are a data extraction engine.
You respond ONLY with raw valid JSON. 
No explanation text. No markdown code blocks. No backticks.
Just the raw JSON object and nothing else."""

    # We define exactly what keys we expect in the JSON.
    # Giving the model a clear schema dramatically improves reliability.
    prompt = """Extract information from the text below.
Return a JSON object with these exact keys:
  name            (string)
  role            (string)
  company         (string)
  location        (string)
  skills          (list of strings)
  years_experience (integer)

Text: 'Maria Schmidt is a Senior ML Engineer at Deutsche Bank in Frankfurt
with 7 years of experience. She specialises in NLP, Python, and PyTorch.'"""

    # temperature=0.0 is critical for structured output.
    # Any randomness risks the model changing key names or output format.
    raw_response = ask_llm(prompt, system_message=system, temperature=0.0)
    print(f"Raw LLM response:\n{raw_response}")

    # Parse the JSON and use it like any Python dictionary.
    # In a real app, you would save this to a database or pass it to another function.
    try:
        parsed = json.loads(raw_response)
        print("\nParsed successfully. Extracted data:")
        print(f"  Name            : {parsed.get('name')}")
        print(f"  Role            : {parsed.get('role')}")
        print(f"  Company         : {parsed.get('company')}")
        print(f"  Location        : {parsed.get('location')}")
        print(f"  Skills          : {parsed.get('skills')}")
        print(f"  Years Experience: {parsed.get('years_experience')}")
    except json.JSONDecodeError as e:
        # If parsing fails, the model did not follow the JSON instruction exactly.
        # This happens occasionally. Solutions: retry the call, use a stricter prompt,
        # or strip markdown code fences before parsing.
        print(f"JSON parsing failed: {e}")
        print("Try adding 'Do not wrap in markdown' to the system prompt.")

    return raw_response


# ── MAIN ───────────────────────────────────────────────────────────────────────
# This block only runs when you execute the script directly with:
#     python llm_playground.py
# It does NOT run if another Python file imports this module.

if __name__ == "__main__":
    print("\nLLM BASICS PLAYGROUND")
    print("Demonstrating 6 core prompt engineering techniques")
    print(f"Model: {MODEL}")
    print("="*60)

    zero_shot()
    few_shot()
    chain_of_thought()
    role_prompting()
    temperature_experiment()
    structured_output()

    print("\n" + "="*60)
    print("ALL 6 TECHNIQUES COMPLETE")
    print("Check temperature_experiment.csv for experiment results")
    print("="*60)