# LLM Basics & Prompt Engineering Playground

Demonstrates 6 core prompt engineering techniques using 
Llama3 (via Groq API) with detailed theoretical explanations.

## Techniques Covered

1. Zero-shot prompting
2. Few-shot prompting  
3. Chain-of-thought prompting
4. Role and system prompting
5. Temperature experiment with CSV output
6. Structured JSON output extraction

## Tech Stack

- LLM : Llama 3.3 70B via Groq API (free, fastest inference)
- Language : Python 3.11
- Libraries : groq, langchain, python-dotenv, pandas

## How to Run

1. Clone this repository
   git clone https://github.com/yourusername/01-llm-basics

2. Create virtual environment
   conda create -n genai python=3.11 -y
   conda activate genai

3. Install dependencies
   pip install -r requirements.txt

4. Add your API key
   Copy .env.example to .env and add your Groq API key
   Get a free key at console.groq.com

5. Run the playground
   python llm_playground.py

## What You Will See

Each technique runs in sequence and prints results to the terminal.
temperature_experiment.csv is generated showing how temperature
affects output creativity and consistency.

## Key Learnings

- temperature=0.0 gives deterministic outputs, best for classification
- Few-shot prompting significantly improves accuracy on edge cases
- Chain-of-thought improves reasoning accuracy on multi-step problems
- System prompts control model persona and output format

## License
MIT
```

---

## Step 6 — Create .env.example File

This shows other developers what keys they need WITHOUT exposing your real keys:
```
GROQ_API_KEY=your-groq-api-key-here
```

Save it as `.env.example` — note the word example in the name.

---

## Step 7 — Your Folder Should Now Look Like This
```
01-llm-basics/
├── .env                      (your real keys - never uploaded)
├── .env.example              (template - safe to upload)
├── .gitignore                (tells git what to ignore)
├── requirements.txt          (list of libraries)
├── README.md                 (project description)
├── llm_playground.py         (your main code)
└── temperature_experiment.csv (generated when you run the code)
